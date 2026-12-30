"""Blackhole-DSL BF16 trainer for the BHGRAPH8 cycle-simulator GNN (`CycleModel`).

Runs the entire GNN training step natively on Blackhole (forward, readout, physics engine
aggregation, SmoothL1 loss, full backward pass, and FP32-master-weight AdamW) in a single
replayable `Queue`, data-parallel across all 140 P150 cores (e.g. B=140 -> 1 graph/core).

Message passing uses precomputed per-relation normalized dense padded adjacency triples
(A0, A1, A2) of shape (N_PAD, N_PAD) so `A_rel @ msg` and `A_rel^T @ d_agg` run as pure
FPU MVMUL (BF16 inputs -> FP32 Dst accumulation), while `edge_w`, `RMSNorm`, `SiLU`,
readout physics, loss, and AdamW run in full FP32 on the SFPU.

Offline emit + sim check:    python3 -m examples.train_bhgraph --offline
Numerical parity vs PyTorch: flock /tmp/tt-device.lock env TT_DEVICES=0 python3 -m examples.train_bhgraph --check
Overfit real BHGRAPH8 batch: flock /tmp/tt-device.lock env TT_DEVICES=0 python3 -m examples.train_bhgraph --overfit
Train on BHGRAPH8 dataset:   flock /tmp/tt-device.lock env TT_DEVICES=0 python3 -m examples.train_bhgraph --train --steps 60
Self-predict vs silicon:     flock /tmp/tt-device.lock env TT_DEVICES=0 python3 -m examples.train_bhgraph --self-sim
"""
from __future__ import annotations

import argparse
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

import tinybh as bh
from tinybh import Buffer, dtypes
from tinybh.runtime import P150, Queue, get_card
from tinybh.sim.graph import EDGE_DIM, GLOBAL_DIM, NODE_DIM, NUM_COMM_KINDS, NUM_RELS
from tinybh.sim.predict import DEFAULT_WEIGHTS, MAGIC

DIR_RELS = 2 * NUM_RELS
NUM_ENG = 9
LN2 = 0.6931471805599453


# =============================================================================
# Configuration
# =============================================================================


@dataclass(frozen=True)
class BHGraphConfig:
  hidden: int = 64
  depth: int = 4
  rel_dim: int = 16
  n_pad: int = 64
  rms_eps: float = 1e-5
  smooth_l1_beta: float = 0.04
  gamma_weight: float = 0.05
  pair_weight: float = 0.0
  pair_beta: float = 0.025

  def __post_init__(self):
    assert self.hidden >= 32 and self.hidden % 32 == 0, f"hidden must be multiple of 32, got {self.hidden}"
    assert self.rel_dim >= 16 and self.rel_dim % 16 == 0, f"rel_dim must be multiple of 16, got {self.rel_dim}"
    assert self.n_pad >= 16 and self.n_pad % 16 == 0, f"n_pad must be multiple of 16, got {self.n_pad}"

  @property
  def ht(self) -> int: return self.hidden // 16

  @property
  def rt(self) -> int: return self.rel_dim // 16

  @property
  def dmt(self) -> int: return DIR_RELS * self.rt

  @property
  def nt(self) -> int: return self.n_pad // 16

  @property
  def in_dim(self) -> int: return NODE_DIM + GLOBAL_DIM  # 178

  @property
  def in_pad(self) -> int: return ((self.in_dim + 15) // 16) * 16  # 192

  @property
  def it(self) -> int: return self.in_pad // 16  # 12

  @property
  def nh1t(self) -> int: return (self.hidden // 2) // 16  # 2

  @property
  def glob_tiles(self) -> int: return (GLOBAL_DIM + 15) // 16  # 2

  @property
  def gt(self) -> int: return 2 * self.ht + self.glob_tiles + 1  # 11 (h_mean, h_max, glob[2], ratios[1])


# =============================================================================
# Tiling & Batch Packing Helpers
# =============================================================================


def tile_mat(a: np.ndarray) -> np.ndarray:
  """[K, N] -> [KT, NT, 16, 16] contiguous faces."""
  k, n = a.shape
  assert k % 16 == 0 and n % 16 == 0
  return np.ascontiguousarray(a.reshape(k // 16, 16, n // 16, 16).transpose(0, 2, 1, 3), dtype=np.float32)


def untile_mat(a: np.ndarray, k: int, n: int) -> np.ndarray:
  """[KT, NT, 16, 16] -> [K, N]."""
  return a.reshape(k // 16, n // 16, 16, 16).transpose(0, 2, 1, 3).reshape(k, n)


def pad_mat(a: np.ndarray, k_pad: int, n_pad: int) -> np.ndarray:
  out = np.zeros((k_pad, n_pad), dtype=np.float32)
  out[:a.shape[0], :a.shape[1]] = a
  return out


def pad_vec(v: np.ndarray, n_pad: int) -> np.ndarray:
  out = np.zeros(n_pad, dtype=np.float32)
  out[:v.shape[0]] = v
  return out


def tile_vec(v: np.ndarray) -> np.ndarray:
  """[N] -> [N//16, 1, 16]."""
  assert v.ndim == 1 and v.shape[0] % 16 == 0
  return np.ascontiguousarray(v.reshape(v.shape[0] // 16, 1, 16), dtype=np.float32)


def untile_vec(a: np.ndarray, n: int) -> np.ndarray:
  return a.reshape(-1)[:n]


def pack_glob_h1_weight(w_kn: np.ndarray, cfg: BHGraphConfig) -> np.ndarray:
  """Map CycleModel.glob_h1 weight [2*H + GLOBAL_DIM + 9, H] into tile-aligned [GT*16, H]."""
  h = cfg.hidden
  out = np.zeros((cfg.gt * 16, h), dtype=np.float32)
  out[:2 * h] = w_kn[:2 * h]
  out[2 * h:2 * h + GLOBAL_DIM] = w_kn[2 * h:2 * h + GLOBAL_DIM]
  r_off = (2 * cfg.ht + cfg.glob_tiles) * 16
  out[r_off:r_off + NUM_ENG] = w_kn[2 * h + GLOBAL_DIM:2 * h + GLOBAL_DIM + NUM_ENG]
  return out


def unpack_glob_h1_weight(w_pad: np.ndarray, cfg: BHGraphConfig) -> np.ndarray:
  """Inverse of pack_glob_h1_weight: [GT*16, H] -> [2*H + GLOBAL_DIM + 9, H]."""
  h = cfg.hidden
  r_off = (2 * cfg.ht + cfg.glob_tiles) * 16
  return np.concatenate([w_pad[:2 * h], w_pad[2 * h:2 * h + GLOBAL_DIM], w_pad[r_off:r_off + NUM_ENG]], axis=0)


def pick_divisor(n: int, cap: int) -> int:
  for d in range(min(n, cap), 0, -1):
    if n % d == 0:
      return d
  return 1


def slice_buf(x: Buffer, start_row: int, count_rows: int) -> Buffer:
  """Zero-copy slice along axis 0 (works both offline and on device)."""
  total = x.shape[0]
  assert 0 <= start_row and start_row + count_rows <= total
  row_bytes = x.nbytes // total
  out = Buffer((count_rows, *x.shape[1:]), x.dtype)
  return out if x.mem is None else out.replace(mem=x.mem.view(start_row * row_bytes, count_rows * row_bytes))


def _buf_f32(arr: np.ndarray, shape, device=0) -> Buffer:
  return Buffer.from_numpy(np.ascontiguousarray(arr, np.float32), dtypes.f32, device=device, shape=shape)


def _buf_bf16(arr: np.ndarray, shape, device=0) -> Buffer:
  return Buffer.from_numpy(np.ascontiguousarray(arr, np.float32), dtypes.bf16, device=device, shape=shape)


def _empty_buf(shape, dtype=dtypes.f32, device=0, *, offline: bool = False) -> Buffer:
  return Buffer(shape, dtype) if offline else Buffer.empty(shape, dtype, device=device)


def _zeros_buf(shape, dtype=dtypes.f32, device=0, *, offline: bool = False) -> Buffer:
  return Buffer(shape, dtype) if offline else Buffer.zeros(shape, dtype, device=device)


def pack_dense_batch(
  graphs: list[tuple],
  targets_log2: np.ndarray,
  batch_size: int,
  cfg: BHGraphConfig,
  pair_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
  """Pack up to `batch_size` encoded BHGRAPH8 graphs into dense padded tiled numpy arrays."""
  n_real = len(graphs)
  assert 1 <= n_real <= batch_size
  nt, it, n_pad = cfg.nt, cfg.it, cfg.n_pad

  x_in = np.zeros((batch_size, n_pad, cfg.in_pad), dtype=np.float32)
  adj = np.zeros((batch_size, DIR_RELS, 3, n_pad, n_pad), dtype=np.float32)
  node_w = np.zeros((batch_size, n_pad, 16), dtype=np.float32)
  role_oh = np.zeros((batch_size, n_pad, 16), dtype=np.float32)
  glob_in = np.zeros((batch_size, cfg.glob_tiles, 1, 16), dtype=np.float32)
  target = np.zeros((batch_size, 1, 16), dtype=np.float32)

  for bi, (nodes, roles, weights, edges, efeats, glob) in enumerate(graphs):
    nv = len(nodes)
    assert 1 <= nv <= n_pad, f"graph has {nv} nodes > n_pad={n_pad}"
    x_in[bi, :nv, :NODE_DIM] = nodes
    x_in[bi, :nv, NODE_DIM:NODE_DIM + GLOBAL_DIM] = glob[None, :]

    is_comm = (nodes[:, :NUM_COMM_KINDS].sum(axis=1) > 0.5).astype(np.float32)
    is_dram = (nodes[:, :3].sum(axis=1) > 0.5).astype(np.float32)
    valid_role = (roles >= 0) & (roles < 5)
    node_w[bi, :nv, 0] = np.where(valid_role, weights[:, 1], 0.0)
    node_w[bi, :nv, 1] = weights[:, 2]
    node_w[bi, :nv, 2] = weights[:, 3]
    node_w[bi, :nv, 3] = weights[:, 0]

    for i in range(nv):
      if 0 <= roles[i] < 5:
        role_oh[bi, i, int(roles[i])] = 1.0
    role_oh[bi, :nv, 5] = is_comm
    role_oh[bi, :nv, 6] = is_dram
    role_oh[bi, :nv, 7] = 1.0
    role_oh[bi, :nv, 8] = 1.0 / float(nv)

    g_flat = np.zeros(cfg.glob_tiles * 16, dtype=np.float32)
    g_flat[:GLOBAL_DIM] = glob
    glob_in[bi] = g_flat.reshape(cfg.glob_tiles, 1, 16)
    target[bi, 0, 0] = float(targets_log2[bi])
    target[bi, 0, 1] = 1.0 / float(n_real)
    if pair_weights is not None:
      target[bi, 0, 2] = float(pair_weights[bi])

    if len(edges) > 0:
      e_dst = edges[:, 0]
      e_rel = edges[:, 1]
      e_src = edges[:, 2]
      for d, (u, v) in enumerate(((e_src, e_dst), (e_dst, e_src))):
        r = e_rel + d * NUM_RELS
        deg = np.zeros((DIR_RELS, nv), dtype=np.float32)
        np.add.at(deg, (r, v), 1.0)
        inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
        a0 = np.zeros((DIR_RELS, nv, nv), dtype=np.float32)
        a1 = np.zeros((DIR_RELS, nv, nv), dtype=np.float32)
        a2 = np.zeros((DIR_RELS, nv, nv), dtype=np.float32)
        np.add.at(a0, (r, v, u), 1.0)
        np.add.at(a1, (r, v, u), efeats[:, 0])
        np.add.at(a2, (r, v, u), efeats[:, 1])
        adj[bi, :, 0, :nv, :nv] += a0 * inv_sqrt[:, :, None]
        adj[bi, :, 1, :nv, :nv] += a1 * inv_sqrt[:, :, None]
        adj[bi, :, 2, :nv, :nv] += a2 * inv_sqrt[:, :, None]

  x_tiled = np.ascontiguousarray(x_in.reshape(batch_size, nt, 16, it, 16).transpose(0, 1, 3, 2, 4))
  adj_tiled = np.ascontiguousarray(adj.reshape(batch_size, DIR_RELS, 3, nt, 16, nt, 16).transpose(0, 1, 2, 3, 5, 4, 6))
  nw_tiled = np.ascontiguousarray(node_w.reshape(batch_size, nt, 16, 16))
  ro_tiled = np.ascontiguousarray(role_oh.reshape(batch_size, nt, 16, 16))
  return dict(x_in=x_tiled, adj=adj_tiled, node_w=nw_tiled, role_oh=ro_tiled, glob_in=glob_in, target=target)


# =============================================================================
# Blackhole DSL Kernels
# =============================================================================


def _softplus(x):
  return x.maximum(0.0) + (1.0 + (-abs(x)).exp()).log()


def _silu_bwd(dy, x):
  s = x.sigmoid()
  return dy * s * (1.0 + x * (1.0 - s))


def _col_bcast(x, k: int):
  """Broadcast column k of a 16x16 tile across all 16 columns (exact FP32)."""
  return x.bcast(col=0) if k == 0 else (bh.lane_col() == k).where(x, 0.0).sum(over=bh.cols)


def in_proj_fwd(g, x_in, w_in, b_in, gamma, *, eps, phases):
  """Fused in_proj (BF16->FP32 4-wide MVMUL) + bias + RMSNorm + SiLU, sharded across graphs."""
  B, NT, IT = x_in.shape[:3]
  HT = w_in.shape[1]
  HB = pick_divisor(HT, 4)
  HG = HT // HB
  H = HT * 16
  h_f32 = g.dram((B, NT, HT, 16, 16), dtypes.f32)
  h_bf16 = g.dram((B, NT, HT, 16, 16), dtypes.bf16)
  pre_norm = g.dram((B, NT, HT, 16, 16), dtypes.f32)
  rstd = g.dram((B, NT, 16, 16), dtypes.f32)

  w = w_in.mcast().view(IT, HG, HB, 16, 16)
  bias = b_in.mcast().view(HG, HB, 1, 16)
  gam = gamma.mcast()
  for b in g.shard(B):
    for t in g.loop(NT):
      xt = x_in[b, t].read(depth=2)
      pre_l1 = g.l1((HG, HB, 16, 16), dtypes.f32)
      for hg in g.loop(HG):
        for k, s in g.loop(IT, carry=dict(acc=bh.zeros((HB, 16, 16)))):
          s.next(acc=s.acc + xt[k].matmul(w[k, hg], fidelity=phases))
        pre_l1[hg] = s.acc + bias[hg].bcast(row=0)
      pre_flat = pre_l1.view(HT, 16, 16)
      pre_norm[b, t] = pre_flat

      for j, s in g.loop(HT, carry=dict(ss=bh.zeros((16, 16)))):
        s.next(ss=s.ss + pre_flat[j] * pre_flat[j])
      rs = (s.ss.sum(over=bh.cols) * (1.0 / H) + eps).rsqrt().pack(dtypes.f32)
      rstd[b, t] = rs

      hf = g.l1((HT, 16, 16), dtypes.f32)
      hb = g.l1((HT, 16, 16), dtypes.bf16)
      for j in g.loop(HT):
        y = (pre_flat[j] * rs * gam[j].bcast(row=0)).silu()
        hf[j] = y
        hb[j] = y
      h_f32[b, t] = hf
      h_bf16[b, t] = hb
  return h_f32, h_bf16, pre_norm, rstd


def mpnn_layer_fwd(g, h_f32, h_bf16, adj, w_msg, b_msg, edge_w, w_upd, b_upd, gamma, *, eps, phases):
  """Fused BiMPNNLayer: 4-wide msg + A_rel @ msg (3-term BF16 MVMUL) + 4-wide upd + RMSNorm + SiLU + residual."""
  B, NT, HT = h_f32.shape[:3]
  DMT = w_msg.shape[1]
  RT = DMT // DIR_RELS
  H = HT * 16
  MB = pick_divisor(DMT, 4)
  MG = DMT // MB
  HB = pick_divisor(HT, 4)
  HG = HT // HB

  h_out_f32 = g.dram((B, NT, HT, 16, 16), dtypes.f32)
  h_out_bf16 = g.dram((B, NT, HT, 16, 16), dtypes.bf16)
  m_save = g.dram((B, DIR_RELS, NT, RT, 16, 16), dtypes.bf16)
  agg_save = g.dram((B, NT, DMT, 16, 16), dtypes.bf16)
  pre_norm = g.dram((B, NT, HT, 16, 16), dtypes.f32)
  rstd = g.dram((B, NT, 16, 16), dtypes.f32)

  wm = w_msg.mcast().view(HT, MG, MB, 16, 16)
  bm = b_msg.mcast().view(MG, MB, 1, 16)
  ew = edge_w.mcast()
  wu = w_upd.mcast().view(HT + DMT, HG, HB, 16, 16)
  bu = b_upd.mcast().view(HG, HB, 1, 16)
  gam = gamma.mcast()

  for b in g.shard(B):
    hb = h_bf16[b].read()
    m_nt = g.l1((NT, MG, MB, 16, 16), dtypes.bf16)
    for t in g.loop(NT):
      for mg in g.loop(MG):
        for k, s in g.loop(HT, carry=dict(acc=bh.zeros((MB, 16, 16)))):
          s.next(acc=s.acc + hb[t, k].matmul(wm[k, mg], fidelity=phases))
        m_nt[t, mg] = s.acc + bm[mg].bcast(row=0)
    m_by_nt = m_nt.view(NT, DIR_RELS, RT, 16, 16)
    m_l1 = g.l1((DIR_RELS, NT, RT, 16, 16), dtypes.bf16)
    for r in g.loop(DIR_RELS):
      for t in g.loop(NT):
        m_l1[r, t] = m_by_nt[t, r]
    m_save[b] = m_l1

    agg_l1 = g.l1((NT, DIR_RELS, RT, 16, 16), dtypes.bf16)
    for r in g.loop(DIR_RELS):
      ar = adj[b, r].read(depth=2)
      w0 = ew[r, 0].bcast(row=0, col=0)
      w1 = ew[r, 1].bcast(row=0, col=0)
      for i in g.loop(NT):
        for ri in g.loop(RT):
          z = bh.zeros((16, 16))
          for j, s in g.loop(NT, carry=dict(a0=z, a1=z, a2=z)):
            mj = m_l1[r, j, ri]
            s.next(
              a0=s.a0 + ar[0, i, j].matmul(mj, fidelity=phases),
              a1=s.a1 + ar[1, i, j].matmul(mj, fidelity=phases),
              a2=s.a2 + ar[2, i, j].matmul(mj, fidelity=phases),
            )
          agg_l1[i, r, ri] = s.a0 + w0 * s.a1 + w1 * s.a2
    agg_flat = agg_l1.view(NT, DMT, 16, 16)
    agg_save[b] = agg_flat

    hf_in = h_f32[b].read()
    for t in g.loop(NT):
      pre_l1 = g.l1((HG, HB, 16, 16), dtypes.f32)
      for hg in g.loop(HG):
        for k, s1 in g.loop(HT, carry=dict(acc=bh.zeros((HB, 16, 16)))):
          s1.next(acc=s1.acc + hb[t, k].matmul(wu[k, hg], fidelity=phases))
        for k, s2 in g.loop(DMT, carry=dict(acc=s1.acc)):
          s2.next(acc=s2.acc + agg_flat[t, k].matmul(wu[HT + k, hg], fidelity=phases))
        pre_l1[hg] = s2.acc + bu[hg].bcast(row=0)
      pre_flat = pre_l1.view(HT, 16, 16)
      pre_norm[b, t] = pre_flat

      for j, s in g.loop(HT, carry=dict(ss=bh.zeros((16, 16)))):
        s.next(ss=s.ss + pre_flat[j] * pre_flat[j])
      rs = (s.ss.sum(over=bh.cols) * (1.0 / H) + eps).rsqrt().pack(dtypes.f32)
      rstd[b, t] = rs

      out_f = g.l1((HT, 16, 16), dtypes.f32)
      out_b = g.l1((HT, 16, 16), dtypes.bf16)
      for j in g.loop(HT):
        y = hf_in[t, j] + (pre_flat[j] * rs * gam[j].bcast(row=0)).silu()
        out_f[j] = y
        out_b[j] = y
      h_out_f32[b, t] = out_f
      h_out_bf16[b, t] = out_b
  return h_out_f32, h_out_bf16, m_save, agg_save, pre_norm, rstd


def readout_fwd(
  g, h_f32, h_bf16, node_w, role_oh, glob_in, target,
  w_nh1, b_nh1, w_nh2, b_nh2, w_gh1, b_gh1, w_gh2, b_gh2,
  *, beta, gamma_weight, phases,
):
  """Node MLP -> FP32 physics engine -> mean/max pool -> Global MLP -> SmoothL1 (+ optional gamma) loss."""
  B, NT, HT = h_f32.shape[:3]
  NH1T = w_nh1.shape[1]
  GT = w_gh1.shape[0]
  G_TILES = glob_in.shape[1]

  # pred_meta[b, 0] cols: 0=log2_c, 1=launch, 2=body, 3=m_base, 4=eng_sum, 5=eng_max06, 6=delta, 7=l_raw
  pred_meta = g.dram((B, 1, 16), dtypes.f32)
  loss_part = g.dram((B, 1, 16), dtypes.f32)
  u1_save = g.dram((B, NT, NH1T, 16, 16), dtypes.f32)
  a1_save = g.dram((B, NT, NH1T, 16, 16), dtypes.bf16)
  z_save = g.dram((B, NT, 16, 16), dtypes.f32)
  eng_save = g.dram((B, 1, 16), dtypes.f32)
  h_max_save = g.dram((B, HT, 1, 16), dtypes.f32)
  g_in_save = g.dram((B, GT, 1, 16), dtypes.f32)
  gh_pre_save = g.dram((B, HT, 1, 16), dtypes.f32)
  gh_act_save = g.dram((B, HT, 1, 16), dtypes.f32)

  wn1, bn1 = w_nh1.mcast(), b_nh1.mcast()
  wn2, bn2 = w_nh2.mcast(), b_nh2.mcast()
  wg1, bg1 = w_gh1.mcast(), b_gh1.mcast()
  wg2, bg2 = w_gh2.mcast(), b_gh2.mcast()

  col = bh.lane_col()
  for b in g.shard(B):
    hb = h_bf16[b].read()
    hf = h_f32[b].read()
    nw = node_w[b].read()
    ro = role_oh[b].read()
    gl = glob_in[b].read()
    tg = target[b].read()

    # 1. Node head (node_h1 -> silu -> node_h2) + engine accumulation
    eng_acc = g.l1((16, 16), dtypes.f32)
    eng_acc[...] = bh.zeros((16, 16))
    for t in g.loop(NT):
      u1_l1 = g.l1((NH1T, 16, 16), dtypes.f32)
      a1_l1 = g.l1((NH1T, 16, 16), dtypes.bf16)
      for j in g.loop(NH1T):
        for k, s in g.loop(HT, carry=dict(acc=bh.zeros((16, 16)))):
          s.next(acc=s.acc + hb[t, k].matmul(wn1[k, j], fidelity=phases))
        u = s.acc + bn1[j].bcast(row=0)
        u1_l1[j] = u
        a1_l1[j] = u.silu()
      u1_save[b, t] = u1_l1
      a1_save[b, t] = a1_l1

      for k, s in g.loop(NH1T, carry=dict(acc=bh.zeros((16, 16)))):
        s.next(acc=s.acc + a1_l1[k].matmul(wn2[k, 0], fidelity=phases))
      z_t = (s.acc + bn2[0].bcast(row=0)).pack(dtypes.f32)
      z_save[b, t] = z_t

      exp_v = ((z_t * 0.35).tanh() * 3.5).exp()
      sp_v = _softplus(z_t)
      c_tile = ((col == 3).where(sp_v, exp_v) * nw[t]).pack(dtypes.f32)
      c0, c1 = _col_bcast(c_tile, 0), _col_bcast(c_tile, 1)
      c2, c3 = _col_bcast(c_tile, 2), _col_bcast(c_tile, 3)
      ic = _col_bcast(ro[t], 5)
      idram = _col_bcast(ro[t], 6)
      e_t = (col < 5).where(
        c0 * ro[t],
        (col == 5).where(
          c1 * ic,
          (col == 6).where(
            c2 * ic,
            (col == 7).where((c1 + c2) * idram, (col == 8).where(c3, 0.0)),
          ),
        ),
      )
      eng_acc[...] = eng_acc + e_t

    eng = eng_acc.sum(over=bh.rows).pack(dtypes.f32)
    eng_save[b] = eng
    eng_max07 = (col < 8).where(eng, -1e30).max(over=bh.cols).pack(dtypes.f32)
    eng_sum = ((col < 9).where(eng, 0.0).sum(over=bh.cols) + 1e-3).pack(dtypes.f32)
    m_base = (eng_max07 + eng.bcast(col=8) + 1e-3).pack(dtypes.f32)
    ratios = (col < 9).where(eng / eng_sum, 0.0).pack(dtypes.f32)

    # 2. Graph pooling: h_mean and h_max over valid nodes
    g_in_f32 = g.l1((GT, 1, 16), dtypes.f32)
    hmax_l1 = g.l1((HT, 1, 16), dtypes.f32)
    for j in g.loop(HT):
      for t, s in g.loop(NT, carry=dict(sm=bh.zeros((16, 16)), mx=bh.full((16, 16), -1e9))):
        inv_n = _col_bcast(ro[t], 8)
        m_valid = _col_bcast(ro[t], 7) > 0.5
        s.next(sm=s.sm + hf[t, j] * inv_n, mx=s.mx.maximum(m_valid.where(hf[t, j], -1e9)))
      hm = s.sm.sum(over=bh.rows)
      hx = s.mx.max(over=bh.rows)
      g_in_f32[j] = hm
      g_in_f32[HT + j] = hx
      hmax_l1[j] = hx
    for j in g.loop(G_TILES):
      g_in_f32[2 * HT + j] = gl[j]
    g_in_f32[2 * HT + G_TILES] = ratios
    h_max_save[b] = hmax_l1
    g_in_save[b] = g_in_f32

    # 3. Global head: glob_h1 -> silu -> glob_h2
    gh_pre = g.l1((HT, 1, 16), dtypes.f32)
    gh_act_f32 = g.l1((HT, 1, 16), dtypes.f32)
    for j in g.loop(HT):
      for k, s in g.loop(GT, carry=dict(acc=bh.zeros((1, 16)))):
        s.next(acc=s.acc + g_in_f32[k].pack(dtypes.bf16).matmul(wg1[k, j], fidelity=phases))
      u = s.acc + bg1[j]
      a = u.silu()
      gh_pre[j] = u
      gh_act_f32[j] = a
    gh_pre_save[b] = gh_pre
    gh_act_save[b] = gh_act_f32

    for k, s in g.loop(HT, carry=dict(acc=bh.zeros((1, 16)))):
      s.next(acc=s.acc + gh_act_f32[k].pack(dtypes.bf16).matmul(wg2[k, 0], fidelity=phases))
    out = (s.acc + bg2[0]).pack(dtypes.f32)

    delta = out.bcast(col=0)
    l_raw = out.bcast(col=1)
    launch = (2000.0 * _softplus(l_raw)).pack(dtypes.f32)
    th_d = delta.tanh()
    body = (m_base * (1.5 * th_d).exp()).pack(dtypes.f32)
    log2_c = (launch + body).maximum(1.0).log2().pack(dtypes.f32)

    meta = (col == 0).where(
      log2_c,
      (col == 1).where(
        launch,
        (col == 2).where(
          body,
          (col == 3).where(
            m_base,
            (col == 4).where(
              eng_sum,
              (col == 5).where(eng_max07, (col == 6).where(delta, (col == 7).where(l_raw, 0.0))),
            ),
          ),
        ),
      ),
    )
    pred_meta[b] = meta

    # 4. SmoothL1 loss (+ optional gamma regularization)
    diff = log2_c - tg.bcast(col=0)
    ad = abs(diff)
    sl1 = (ad < beta).where(0.5 * diff * diff * (1.0 / beta), ad - 0.5 * beta)
    if gamma_weight > 0.0:
      lg = 1.5 * th_d
      sl1 = sl1 + gamma_weight * lg * lg
    loss_part[b] = (col == 0).where(sl1 * tg.bcast(col=1), 0.0)
  return (
    pred_meta, loss_part, u1_save, a1_save, z_save, eng_save,
    h_max_save, g_in_save, gh_pre_save, gh_act_save,
  )


def pairwise_grad(g, pred_meta, target, *, pair_beta):
  """Compute pairwise SmoothL1 ranking gradient for adjacent (2k, 2k+1) schedule pairs on core 0."""
  B = pred_meta.shape[0]
  P = B // 2
  d_pair = g.dram((B, 1, 16), dtypes.f32)
  pm = pred_meta.read()
  tg = target.read()
  col = bh.lane_col()
  for k in g.loop(P):
    i0 = k * 2
    i1 = i0 + 1
    dp = pm[i0].bcast(col=0) - pm[i1].bcast(col=0)
    dy = tg[i0].bcast(col=0) - tg[i1].bcast(col=0)
    pw = tg[i0].bcast(col=2)
    err = dp - dy
    ae = abs(err)
    gp = pw * (ae < pair_beta).where(err * (1.0 / pair_beta), (err >= 0.0).where(1.0, -1.0))
    d_pair[i0] = (col == 0).where(gp, 0.0)
    d_pair[i1] = (col == 0).where(-gp, 0.0)
  return d_pair


def readout_bwd(
  g, pred_meta, target, eng_save, u1_save, z_save, h_f32, h_max_save, gh_pre_save,
  node_w, role_oh, w_gh2, w_gh1, w_nh2, w_nh1, d_pair=None,
  *, beta, gamma_weight, phases,
):
  """Exact FP32 backward through SmoothL1 -> global head -> physics engine / pooling -> node head."""
  B, NT, HT = h_f32.shape[:3]
  NH1T = w_nh1.shape[1]
  GT = w_gh1.shape[0]
  G_TILES = GT - 2 * HT - 1

  dh_out = g.dram((B, NT, HT, 16, 16), dtypes.f32)
  d_out_save = g.dram((B, 1, 1, 16), dtypes.f32)
  d_gh_pre_save = g.dram((B, HT, 1, 16), dtypes.f32)
  dz_save = g.dram((B, NT, 16, 16), dtypes.bf16)
  d_u1_save = g.dram((B, NT, NH1T, 16, 16), dtypes.bf16)
  db_nh1_part = g.dram((B, NH1T, 1, 16), dtypes.f32)
  db_nh2_part = g.dram((B, 1, 1, 16), dtypes.f32)

  wg2, wg1 = w_gh2.mcast(), w_gh1.mcast()
  wn2, wn1 = w_nh2.mcast(), w_nh1.mcast()
  col = bh.lane_col()

  for b in g.shard(B):
    meta = pred_meta[b].read()
    tg = target[b].read()
    eng = eng_save[b].read()
    gh_pre = gh_pre_save[b].read()
    hmax = h_max_save[b].read()
    hf = h_f32[b].read()
    nw = node_w[b].read()
    ro = role_oh[b].read()

    log2_c = meta.bcast(col=0)
    launch = meta.bcast(col=1)
    body = meta.bcast(col=2)
    eng_sum = meta.bcast(col=4)
    eng_max07 = meta.bcast(col=5)
    delta = meta.bcast(col=6)
    l_raw = meta.bcast(col=7)

    # 1. Loss -> (delta, l_raw, m_base)
    w_b = tg.bcast(col=1)
    diff = log2_c - tg.bcast(col=0)
    ad = abs(diff)
    d_log2 = w_b * (ad < beta).where(diff * (1.0 / beta), (diff >= 0.0).where(1.0, -1.0))
    if d_pair is not None:
      d_log2 = d_log2 + d_pair[b].read().bcast(col=0)
    total = launch + body
    d_tot = ((total > 1.0).where(d_log2 / (total * LN2), 0.0)).pack(dtypes.f32)
    th_d = delta.tanh().pack(dtypes.f32)
    sech2 = 1.0 - th_d * th_d
    d_delta = d_tot * body * 1.5 * sech2
    if gamma_weight > 0.0:
      d_delta = d_delta + w_b * (gamma_weight * 4.5) * th_d * sech2
    d_lraw = d_tot * 2000.0 * l_raw.sigmoid()
    d_mbase = (d_tot * (1.5 * th_d).exp()).pack(dtypes.f32)

    d_out_f32 = ((col == 0).where(d_delta, (col == 1).where(d_lraw, 0.0))).pack(dtypes.f32)
    d_out_bf16 = d_out_f32.pack(dtypes.bf16)
    d_out_save[b, 0] = d_out_f32

    # 2. Global head backward: glob_h2 -> silu -> glob_h1
    d_gh_f32 = g.l1((HT, 1, 16), dtypes.f32)
    for j in g.loop(HT):
      d_act = d_out_bf16.matmul(wg2[j, 0], T=True, fidelity=phases)
      d_gh_f32[j] = _silu_bwd(d_act, gh_pre[j])
    d_gh_pre_save[b] = d_gh_f32

    d_gin = g.l1((GT, 1, 16), dtypes.f32)
    for k in g.loop(GT):
      for j, s in g.loop(HT, carry=dict(acc=bh.zeros((1, 16)))):
        s.next(acc=s.acc + d_gh_f32[j].pack(dtypes.bf16).matmul(wg1[k, j], T=True, fidelity=phases))
      d_gin[k] = s.acc

    # 3. Physics engine backward -> d_eng (9 buckets: 0..4 RISCs, 5 NoC0, 6 NoC1, 7 DRAM bus, 8 stall)
    d_ratios = (col < 9).where(d_gin[2 * HT + G_TILES], 0.0)
    inv_es = eng_sum.recip()
    ratios = (col < 9).where(eng * inv_es, 0.0)
    dot_re = (d_ratios * ratios).sum(over=bh.cols)
    d_eng_rat = (col < 9).where((d_ratios - dot_re) * inv_es, 0.0)
    is_em = (col < 8) & (eng == eng_max07)
    etie_inv = is_em.where(1.0, 0.0).sum(over=bh.cols).maximum(1.0).recip()
    d_eng_mb = is_em.where(d_mbase * etie_inv, (col == 8).where(d_mbase, 0.0))
    d_eng = (d_eng_rat + d_eng_mb).pack(dtypes.f32)
    d_eng_16 = d_eng.bcast(row=0).pack(dtypes.f32)

    # 4. Node head backward + h_mean + h_max gradients -> dh_out
    tie_inv = g.l1((HT, 1, 16), dtypes.f32)
    for j in g.loop(HT):
      for t, s in g.loop(NT, carry=dict(cnt=bh.zeros((16, 16)))):
        mv = _col_bcast(ro[t], 7) > 0.5
        s.next(cnt=s.cnt + (mv & (hf[t, j] == hmax[j].bcast(row=0))).where(1.0, 0.0))
      tie_inv[j] = s.cnt.sum(over=bh.rows).maximum(1.0).recip()

    dbn1 = g.l1((NH1T, 1, 16), dtypes.f32)
    for j in g.loop(NH1T): dbn1[j] = bh.zeros((1, 16))
    dbn2 = g.l1((1, 1, 16), dtypes.f32)
    dbn2[0] = bh.zeros((1, 16))

    d_e5 = d_eng.bcast(col=5).bcast(row=0).pack(dtypes.f32)
    d_e6 = d_eng.bcast(col=6).bcast(row=0).pack(dtypes.f32)
    d_e7 = d_eng.bcast(col=7).bcast(row=0).pack(dtypes.f32)
    d_e8 = d_eng.bcast(col=8).bcast(row=0).pack(dtypes.f32)
    for t in g.loop(NT):
      z_t = z_save[b, t].read(depth=2)
      u1_t = u1_save[b, t].read(depth=2)

      ic = _col_bcast(ro[t], 5)
      idram = _col_bcast(ro[t], 6)
      d_c0 = ((col < 5).where(d_eng_16 * ro[t], 0.0)).sum(over=bh.cols)
      d_c1 = d_e5 * ic + d_e7 * idram
      d_c2 = d_e6 * ic + d_e7 * idram
      d_c = (col == 0).where(d_c0, (col == 1).where(d_c1, (col == 2).where(d_c2, (col == 3).where(d_e8, 0.0))))

      th = (z_t * 0.35).tanh()
      dz_exp = d_c * nw[t] * (3.5 * th).exp() * 1.225 * (1.0 - th * th)
      dz_sp = d_c * nw[t] * z_t.sigmoid()
      dz_f32 = ((col < 3).where(dz_exp, (col == 3).where(dz_sp, 0.0))).pack(dtypes.f32)
      dz_bf16 = dz_f32.pack(dtypes.bf16)
      dz_save[b, t] = dz_bf16
      dbn2[0] = dbn2[0] + dz_f32.sum(over=bh.rows)

      du1_l1 = g.l1((NH1T, 16, 16), dtypes.bf16)
      for j in g.loop(NH1T):
        da1 = dz_bf16.matmul(wn2[j, 0], T=True, fidelity=phases)
        du = _silu_bwd(da1, u1_t[j]).pack(dtypes.f32)
        du1_l1[j] = du
        dbn1[j] = dbn1[j] + du.sum(over=bh.rows)
      d_u1_save[b, t] = du1_l1

      dh_t = g.l1((HT, 16, 16), dtypes.f32)
      inv_n = _col_bcast(ro[t], 8).pack(dtypes.f32)
      mv = (_col_bcast(ro[t], 7) > 0.5)
      for k in g.loop(HT):
        for j, s in g.loop(NH1T, carry=dict(acc=bh.zeros((16, 16)))):
          s.next(acc=s.acc + du1_l1[j].matmul(wn1[k, j], T=True, fidelity=phases))
        dh_mean = d_gin[k].bcast(row=0) * inv_n
        is_mx = mv & (hf[t, k] == hmax[k].bcast(row=0))
        dh_max = is_mx.where(d_gin[HT + k].bcast(row=0) * tie_inv[k].bcast(row=0), 0.0)
        dh_t[k] = s.acc + dh_mean + dh_max
      dh_out[b, t] = dh_t

    db_nh1_part[b] = dbn1
    db_nh2_part[b] = dbn2
  return dh_out, d_out_save, d_gh_pre_save, dz_save, d_u1_save, db_nh1_part, db_nh2_part


def mpnn_layer_bwd(g, dh_out, pre_norm, rstd, m_save, adj, gamma, w_upd, edge_w, w_msg, *, phases):
  """Fused BiMPNNLayer backward: SiLU'+RMSNorm bwd -> 4-wide upd dX -> A_rel^T @ d_agg + d_edge_w -> 4-wide msg dX."""
  B, NT, HT = dh_out.shape[:3]
  DMT = w_msg.shape[1]
  RT = DMT // DIR_RELS
  H = HT * 16
  HB = pick_divisor(HT, 4)
  HG = HT // HB
  DB = pick_divisor(DMT, 4)
  DG = DMT // DB

  dh_in = g.dram((B, NT, HT, 16, 16), dtypes.f32)
  d_upd_bf16 = g.dram((B, NT, HT, 16, 16), dtypes.bf16)
  d_m_bf16 = g.dram((B, NT, DMT, 16, 16), dtypes.bf16)
  d_gamma_part = g.dram((B, HT, 1, 16), dtypes.f32)
  d_ew_part = g.dram((B, DIR_RELS, 2, 1, 16), dtypes.f32)
  d_bupd_part = g.dram((B, HT, 1, 16), dtypes.f32)
  d_bmsg_part = g.dram((B, DMT, 1, 16), dtypes.f32)

  gam = gamma.mcast()
  wu = w_upd.mcast()
  ew = edge_w.mcast()
  wm = w_msg.mcast()

  # Pre-transpose weights once per core so all 3 backward matmuls run 4-wide on FPU.
  wuh_t = g.l1((HT, HT, 16, 16), dtypes.bf16)
  for j in g.loop(HT):
    for k in g.loop(HT):
      wuh_t[j, k] = wu[k, j].T.pack(dtypes.bf16, round=False)
  wuh_g = wuh_t.view(HT, HG, HB, 16, 16)

  wua_t = g.l1((HT, DMT, 16, 16), dtypes.bf16)
  for j in g.loop(HT):
    for k in g.loop(DMT):
      wua_t[j, k] = wu[HT + k, j].T.pack(dtypes.bf16, round=False)
  wua_g = wua_t.view(HT, DG, DB, 16, 16)

  wm_t = g.l1((DMT, HT, 16, 16), dtypes.bf16)
  for j in g.loop(DMT):
    for k in g.loop(HT):
      wm_t[j, k] = wm[k, j].T.pack(dtypes.bf16, round=False)
  wm_g = wm_t.view(DMT, HG, HB, 16, 16)

  for b in g.shard(B):
    # 1. SiLU' + RMSNorm backward
    dpre_l1 = g.l1((NT, HT, 16, 16), dtypes.bf16)
    dg_l1 = g.l1((HT, 1, 16), dtypes.f32)
    dbu_l1 = g.l1((HT, 1, 16), dtypes.f32)
    for j in g.loop(HT):
      dg_l1[j] = bh.zeros((1, 16))
      dbu_l1[j] = bh.zeros((1, 16))

    for t in g.loop(NT):
      dy = dh_out[b, t].read(depth=2)
      pn = pre_norm[b, t].read(depth=2)
      rs = rstd[b, t].read(depth=2)
      dyn_l1 = g.l1((HT, 16, 16), dtypes.f32)
      dot_l1 = g.l1((16, 16), dtypes.f32)
      dot_l1[...] = bh.zeros((16, 16))
      for j in g.loop(HT):
        gv = gam[j].bcast(row=0)
        yn = pn[j] * rs * gv
        dyn = _silu_bwd(dy[j], yn).pack(dtypes.f32)
        dyn_l1[j] = dyn
        prod = dyn * pn[j] * rs
        dg_l1[j] = dg_l1[j] + prod.sum(over=bh.rows)
        dot_l1[...] = dot_l1 + prod * gv
      mean_dot = (dot_l1.sum(over=bh.cols) * (1.0 / H)).pack(dtypes.f32)
      for j in g.loop(HT):
        dp = (rs * (dyn_l1[j] * gam[j].bcast(row=0) - pn[j] * rs * mean_dot)).pack(dtypes.f32)
        dpre_l1[t, j] = dp
        dbu_l1[j] = dbu_l1[j] + dp.sum(over=bh.rows)

    d_upd_bf16[b] = dpre_l1
    d_gamma_part[b] = dg_l1
    d_bupd_part[b] = dbu_l1

    # 2. 4-wide upd backward -> dh_acc (with residual dh_out) and d_agg
    dh_acc_g = g.l1((NT, HG, HB, 16, 16), dtypes.f32)
    dagg_g = g.l1((NT, DG, DB, 16, 16), dtypes.bf16)
    for t in g.loop(NT):
      dy_res = dh_out[b, t].read(depth=2).view(HG, HB, 16, 16)
      for hg in g.loop(HG):
        for j, s in g.loop(HT, carry=dict(acc=bh.zeros((HB, 16, 16)))):
          s.next(acc=s.acc + dpre_l1[t, j].matmul(wuh_g[j, hg], fidelity=phases))
        dh_acc_g[t, hg] = dy_res[hg] + s.acc
      for dg in g.loop(DG):
        for j, s in g.loop(HT, carry=dict(acc=bh.zeros((DB, 16, 16)))):
          s.next(acc=s.acc + dpre_l1[t, j].matmul(wua_g[j, dg], fidelity=phases))
        dagg_g[t, dg] = s.acc
    dagg_by_nt = dagg_g.view(NT, DIR_RELS, RT, 16, 16)

    # 3. Message aggregation backward: A_rel^T @ d_agg + d_edge_w + db_msg
    dm_l1 = g.l1((NT, DIR_RELS, RT, 16, 16), dtypes.bf16)
    dbm_l1 = g.l1((DIR_RELS, RT, 1, 16), dtypes.f32)
    dew_l1 = g.l1((DIR_RELS, 2, 1, 16), dtypes.f32)
    for r in g.loop(DIR_RELS):
      ar = adj[b, r].read(depth=2)
      mr = m_save[b, r].read(depth=2)
      w0 = ew[r, 0].bcast(row=0, col=0)
      w1 = ew[r, 1].bcast(row=0, col=0)
      ew0 = g.l1((16, 16), dtypes.f32)
      ew1 = g.l1((16, 16), dtypes.f32)
      ew0[...] = bh.zeros((16, 16))
      ew1[...] = bh.zeros((16, 16))
      for ri in g.loop(RT):
        db_acc = g.l1((1, 16), dtypes.f32)
        db_acc[...] = bh.zeros((1, 16))
        for u in g.loop(NT):
          z = bh.zeros((16, 16))
          for v, s in g.loop(NT, carry=dict(g0=z, g1=z, g2=z)):
            a0t = ar[0, v, u].T.pack(dtypes.bf16, round=False)
            a1t = ar[1, v, u].T.pack(dtypes.bf16, round=False)
            a2t = ar[2, v, u].T.pack(dtypes.bf16, round=False)
            dv = dagg_by_nt[v, r, ri]
            s.next(
              g0=s.g0 + a0t.matmul(dv, fidelity=phases),
              g1=s.g1 + a1t.matmul(dv, fidelity=phases),
              g2=s.g2 + a2t.matmul(dv, fidelity=phases),
            )
          dm_u = (s.g0 + w0 * s.g1 + w1 * s.g2).pack(dtypes.f32)
          dm_l1[u, r, ri] = dm_u
          db_acc[...] = db_acc + dm_u.sum(over=bh.rows)
          ew0[...] = ew0 + s.g1 * mr[u, ri]
          ew1[...] = ew1 + s.g2 * mr[u, ri]
        dbm_l1[r, ri] = db_acc
      dew_l1[r, 0] = ew0.sum(over=bh.rows).sum(over=bh.cols)
      dew_l1[r, 1] = ew1.sum(over=bh.rows).sum(over=bh.cols)

    dm_flat = dm_l1.view(NT, DMT, 16, 16)
    d_m_bf16[b] = dm_flat
    d_bmsg_part[b] = dbm_l1.view(DMT, 1, 16)
    d_ew_part[b] = dew_l1

    # 4. 4-wide msg backward: dh_in = dh_acc + d_m @ W_msg^T
    for t in g.loop(NT):
      out_t = g.l1((HG, HB, 16, 16), dtypes.f32)
      for hg in g.loop(HG):
        for j, s in g.loop(DMT, carry=dict(acc=bh.zeros((HB, 16, 16)))):
          s.next(acc=s.acc + dm_flat[t, j].matmul(wm_g[j, hg], fidelity=phases))
        out_t[hg] = dh_acc_g[t, hg] + s.acc
      dh_in[b, t] = out_t.view(HT, 16, 16)
  return dh_in, d_upd_bf16, d_m_bf16, d_gamma_part, d_ew_part, d_bupd_part, d_bmsg_part


def in_proj_bwd(g, dh, pre_norm, rstd, gamma):
  """in_norm + SiLU backward -> d_pre_in (BF16), d_gamma_part, d_bin_part."""
  B, NT, HT = dh.shape[:3]
  H = HT * 16
  d_pre = g.dram((B, NT, HT, 16, 16), dtypes.bf16)
  d_gamma_part = g.dram((B, HT, 1, 16), dtypes.f32)
  d_bin_part = g.dram((B, HT, 1, 16), dtypes.f32)

  gam = gamma.mcast()
  for b in g.shard(B):
    dg_l1 = g.l1((HT, 1, 16), dtypes.f32)
    db_l1 = g.l1((HT, 1, 16), dtypes.f32)
    for j in g.loop(HT):
      dg_l1[j] = bh.zeros((1, 16))
      db_l1[j] = bh.zeros((1, 16))
    for t in g.loop(NT):
      dy = dh[b, t].read(depth=2)
      pn = pre_norm[b, t].read(depth=2)
      rs = rstd[b, t].read(depth=2)
      dyn_l1 = g.l1((HT, 16, 16), dtypes.f32)
      dot_l1 = g.l1((16, 16), dtypes.f32)
      dot_l1[...] = bh.zeros((16, 16))
      for j in g.loop(HT):
        gv = gam[j].bcast(row=0)
        yn = pn[j] * rs * gv
        dyn = _silu_bwd(dy[j], yn).pack(dtypes.f32)
        dyn_l1[j] = dyn
        prod = dyn * pn[j] * rs
        dg_l1[j] = dg_l1[j] + prod.sum(over=bh.rows)
        dot_l1[...] = dot_l1 + prod * gv
      mean_dot = (dot_l1.sum(over=bh.cols) * (1.0 / H)).pack(dtypes.f32)
      dp_l1 = g.l1((HT, 16, 16), dtypes.bf16)
      for j in g.loop(HT):
        dp = (rs * (dyn_l1[j] * gam[j].bcast(row=0) - pn[j] * rs * mean_dot)).pack(dtypes.f32)
        dp_l1[j] = dp
        db_l1[j] = db_l1[j] + dp.sum(over=bh.rows)
      d_pre[b, t] = dp_l1
    d_gamma_part[b] = dg_l1
    d_bin_part[b] = db_l1
  return d_pre, d_gamma_part, d_bin_part


def mat_dw_split(g, x, dy, *, splits, nb, phases):
  """Split-M, N-blocked weight gradient partial: [splits, K, NG, NB, 16, 16] (140-core data-parallel)."""
  M, K = x.shape[:2]
  N = dy.shape[1]
  NG = N // nb
  chunk = M // splits
  xv = x.view(splits, chunk, K, 16, 16)
  yv = dy.view(splits, chunk, NG, nb, 16, 16)
  part = g.dram((splits, K, NG, nb, 16, 16), dtypes.f32)
  for sp, k, ng in g.shard(splits, K, NG):
    for m, s in g.loop(chunk, carry=dict(acc=bh.zeros((nb, 16, 16)))):
      xt = xv[sp, m, k].read(depth=4).T.pack(dtypes.bf16, round=False)
      yt = yv[sp, m, ng].read(depth=4)
      s.next(acc=s.acc + xt.matmul(yt, fidelity=phases))
    part[sp, k, ng] = s.acc
  return part


def mat_dw_reduce(g, part, dw):
  """Reduce split-M partial weight gradients [splits, K, N, 16, 16] -> [K, N, 16, 16]."""
  S, K, N = part.shape[:3]
  for k, n in g.shard(K, N):
    for sp, s in g.loop(S, carry=dict(acc=bh.zeros((16, 16)))):
      s.next(acc=s.acc + part[sp, k, n].read(depth=4))
    dw[k, n] = s.acc
  return dw


def vec_dw(g, x, dy, dw):
  """Per-graph outer-product weight gradient dW[k, n] = sum_b x[b, k]^T @ dy[b, n] (FP32)."""
  B, K = x.shape[:2]
  N = dy.shape[1]
  chunk = pick_divisor(B, 16)
  NB = B // chunk
  xv = x.view(NB, chunk, K, 1, 16)
  yv = dy.view(NB, chunk, N, 1, 16)
  for k, n in g.shard(K, N):
    for bi, outer in g.loop(NB, carry=dict(acc=bh.zeros((16, 16)))):
      xb = xv[bi].read(depth=2)
      yb = yv[bi].read(depth=2)
      for i, s in g.loop(chunk, carry=outer.result):
        xcol = xb[i, k].bcast(row=0).pack(dtypes.f32).T.pack(dtypes.f32)
        s.next(acc=s.acc + xcol * yb[i, n].bcast(row=0))
      outer.next(**s.result)
    dw[k, n] = outer.acc
  return dw


def reduce_part(g, part, out):
  """Sum per-graph FP32 partial vector gradients [B, C, 1, 16] -> [C, 1, 16] with contiguous chunked reads."""
  B, C = part.shape[:2]
  chunk = pick_divisor(B, 20)
  NB = B // chunk
  pv = part.view(NB, chunk, C, 1, 16)
  for c in g.shard(C):
    for bi, outer in g.loop(NB, carry=dict(acc=bh.zeros((1, 16)))):
      blk = pv[bi].read(depth=2)
      for i, s in g.loop(chunk, carry=outer.result):
        s.next(acc=s.acc + blk[i, c])
      outer.next(**s.result)
    out[c] = outer.acc
  return out


def sum_loss(g, parts):
  """Sum per-graph weighted losses [B, 1, 16] -> [1, 1, 16] in one contiguous read."""
  B = parts.shape[0]
  out = g.dram((1, 1, 16), dtypes.f32)
  src = parts.read()
  for b, s in g.loop(B, carry=dict(acc=bh.zeros((1, 16)))):
    s.next(acc=s.acc + src[b])
  out[0] = s.acc
  return out


def adam_schedule(g, opt, *, b1, b2):
  """Update AdamW beta powers and bias corrections on device. Col 2 holds learning rate."""
  x = opt[0].read()
  db1, db2, lr = x.bcast(col=0) * b1, x.bcast(col=1) * b2, x.bcast(col=2)
  bc1, bc2 = (1.0 - db1).recip(), (1.0 - db2).recip()
  i = bh.lane_col()
  state = (i == 0).where(db1, (i == 1).where(db2, lr))
  corr = (i == 3).where(bc1, (i == 4).where(bc2, lr * bc1))
  opt[0] = (i < 3).where(state, corr)
  return opt


def adamw(g, p, grad, m, v, opt, pb=None, *, b1, b2, eps, wd):
  """In-place FP32 master-weight AdamW with optional BF16 compute shadow refresh."""
  sched = opt[0].mcast()
  lr, bc2, step = sched.bcast(col=2), sched.bcast(col=4), sched.bcast(col=5)
  for j in g.shard(p.shape[0]):
    w, dg, mu, var = (t[j].read(depth=2) for t in (p, grad, m, v))
    mu = mu * b1 + dg * (1.0 - b1)
    var = var * b2 + dg * dg * (1.0 - b2)
    w_new = w * (1.0 - lr * wd) if wd else w
    w_new = w_new - mu * step / ((var * bc2).sqrt() + eps)
    p[j], m[j], v[j] = w_new, mu, var
    if pb is not None:
      pb[j] = w_new
  return (p, m, v, pb) if pb is not None else (p, m, v)


# =============================================================================
# Parameters & Trainer
# =============================================================================


class MatParam:
  """FP32 master weight matrix [KT, NT, 16, 16] with BF16 compute shadow and AdamW state."""

  def __init__(self, k_pad: int, n_pad: int, init: np.ndarray | None, device=0, *, offline: bool = False):
    self.k_pad, self.n_pad = k_pad, n_pad
    self.kt, self.nt = k_pad // 16, n_pad // 16
    self.n_tiles = self.kt * self.nt
    tshape = (self.kt, self.nt, 16, 16)
    if offline:
      self.w_f32 = Buffer(tshape, dtypes.f32)
      self.w_bf16 = Buffer(tshape, dtypes.bf16)
    else:
      assert init is not None
      wt = tile_mat(pad_mat(init, k_pad, n_pad))
      self.w_f32 = _buf_f32(wt, tshape, device=device)
      self.w_bf16 = _buf_bf16(wt, tshape, device=device)
    self.dw = _empty_buf(tshape, dtypes.f32, device=device, offline=offline)
    self.m = _zeros_buf(tshape, dtypes.f32, device=device, offline=offline)
    self.v = _zeros_buf(tshape, dtypes.f32, device=device, offline=offline)

  def numpy_w(self) -> np.ndarray:
    return untile_mat(self.w_f32.numpy(raw=True), self.k_pad, self.n_pad)

  def numpy_dw(self) -> np.ndarray:
    return untile_mat(self.dw.numpy(raw=True), self.k_pad, self.n_pad)


class VecParam:
  """FP32 vector parameter [C, 1, 16] with AdamW state."""

  def __init__(self, c_tiles: int, init: np.ndarray | None, device=0, *, offline: bool = False):
    self.c_tiles = c_tiles
    self.n_tiles = c_tiles
    tshape = (c_tiles, 1, 16)
    if offline:
      self.w = Buffer(tshape, dtypes.f32)
    else:
      if init is None:
        arr = np.zeros(tshape, dtype=np.float32)
      elif init.shape == tshape:
        arr = init.astype(np.float32, copy=False)
      else:
        arr = tile_vec(pad_vec(init, c_tiles * 16))
      self.w = _buf_f32(arr, tshape, device=device)
    self.dw = _empty_buf(tshape, dtypes.f32, device=device, offline=offline)
    self.m = _zeros_buf(tshape, dtypes.f32, device=device, offline=offline)
    self.v = _zeros_buf(tshape, dtypes.f32, device=device, offline=offline)

  def numpy_w(self, n: int | None = None) -> np.ndarray:
    arr = self.w.numpy(raw=True).reshape(-1)
    return arr if n is None else arr[:n]

  def numpy_dw(self, n: int | None = None) -> np.ndarray:
    arr = self.dw.numpy(raw=True).reshape(-1)
    return arr if n is None else arr[:n]


@dataclass
class LayerParams:
  edge_w: VecParam  # [DIR_RELS * 2, 1, 16], col 0 = edge_w[r, k]
  w_msg: MatParam
  b_msg: VecParam
  w_upd: MatParam
  b_upd: VecParam
  norm: VecParam


@dataclass
class SavedLayer:
  h_in_bf16: Buffer
  m_save: Buffer
  agg_save: Buffer
  pre_norm: Buffer
  rstd: Buffer


class BHGraphTrainer:
  """Full Blackhole-DSL BF16 trainer for BHGRAPH8 (`CycleModel`)."""

  def __init__(
    self,
    cfg: BHGraphConfig = BHGraphConfig(),
    batch_size: int = 140,
    lr: float = 3e-3,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    wd: float = 1e-4,
    phases: int = 3,
    seed: int = 11,
    device=0,
    offline: bool = False,
    grid=None,
    init_from_torch=None,
  ):
    self.cfg, self.batch_size, self.offline = cfg, batch_size, offline
    self.card = None if offline else get_card(device)
    self.grid = grid or (P150 if offline else self.card.grid)
    self.workers = self.grid.workers
    self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
    self.phases = phases
    dev = self.card if self.card is not None else 0

    if init_from_torch is not None:
      pt = init_from_torch
      w_in = pt.in_proj.weight.detach().cpu().numpy().T
      b_in = pt.in_proj.bias.detach().cpu().numpy()
      g_in = pt.in_norm.weight.detach().cpu().numpy()
      w_nh1 = pt.node_h1.weight.detach().cpu().numpy().T
      b_nh1 = pt.node_h1.bias.detach().cpu().numpy()
      w_nh2 = pt.node_h2.weight.detach().cpu().numpy().T
      b_nh2 = pt.node_h2.bias.detach().cpu().numpy()
      w_gh1 = pack_glob_h1_weight(pt.glob_h1.weight.detach().cpu().numpy().T, cfg)
      b_gh1 = pt.glob_h1.bias.detach().cpu().numpy()
      w_gh2 = pt.glob_h2.weight.detach().cpu().numpy().T
      b_gh2 = pt.glob_h2.bias.detach().cpu().numpy()
      layer_inits = []
      for pl in pt.layers:
        ew = pl.edge_w.detach().cpu().numpy()
        ew_t = np.broadcast_to(ew.reshape(DIR_RELS * EDGE_DIM, 1, 1), (DIR_RELS * EDGE_DIM, 1, 16)).copy()
        layer_inits.append((
          ew_t,
          pl.msg.weight.detach().cpu().numpy().T,
          pl.msg.bias.detach().cpu().numpy(),
          pl.upd.weight.detach().cpu().numpy().T,
          pl.upd.bias.detach().cpu().numpy(),
          pl.norm.weight.detach().cpu().numpy(),
        ))
    elif offline:
      w_in = b_in = g_in = w_nh1 = b_nh1 = w_nh2 = b_nh2 = w_gh1 = b_gh1 = w_gh2 = b_gh2 = None
      layer_inits = [(None,) * 6 for _ in range(cfg.depth)]
    else:
      rng = np.random.default_rng(seed)
      def kaiming(fan_in, fan_out):
        bound = 1.0 / math.sqrt(fan_in)
        return (
          rng.uniform(-bound, bound, (fan_in, fan_out)).astype(np.float32),
          rng.uniform(-bound, bound, (fan_out,)).astype(np.float32),
        )
      w_in, b_in = kaiming(cfg.in_dim, cfg.hidden)
      g_in = np.ones(cfg.hidden, dtype=np.float32)
      w_nh1, b_nh1 = kaiming(cfg.hidden, cfg.hidden // 2)
      w_nh2, b_nh2 = kaiming(cfg.hidden // 2, 4)
      w_gh1_raw, b_gh1 = kaiming(2 * cfg.hidden + GLOBAL_DIM + NUM_ENG, cfg.hidden)
      w_gh1 = pack_glob_h1_weight(w_gh1_raw, cfg)
      w_gh2 = np.zeros((cfg.hidden, 2), dtype=np.float32)
      b_gh2 = np.zeros(2, dtype=np.float32)
      layer_inits = []
      dm = DIR_RELS * cfg.rel_dim
      for _ in range(cfg.depth):
        wm, bm = kaiming(cfg.hidden, dm)
        wu, bu = kaiming(cfg.hidden + dm, cfg.hidden)
        ew_t = np.zeros((DIR_RELS * EDGE_DIM, 1, 16), dtype=np.float32)
        layer_inits.append((ew_t, wm, bm, wu, bu, np.ones(cfg.hidden, dtype=np.float32)))

    dm = DIR_RELS * cfg.rel_dim
    self.w_in = MatParam(cfg.in_pad, cfg.hidden, w_in, device=dev, offline=offline)
    self.b_in = VecParam(cfg.ht, b_in, device=dev, offline=offline)
    self.in_norm = VecParam(cfg.ht, g_in, device=dev, offline=offline)
    self.layers = [
      LayerParams(
        edge_w=VecParam(DIR_RELS * EDGE_DIM, ew, device=dev, offline=offline),
        w_msg=MatParam(cfg.hidden, dm, wm, device=dev, offline=offline),
        b_msg=VecParam(cfg.dmt, bm, device=dev, offline=offline),
        w_upd=MatParam(cfg.hidden + dm, cfg.hidden, wu, device=dev, offline=offline),
        b_upd=VecParam(cfg.ht, bu, device=dev, offline=offline),
        norm=VecParam(cfg.ht, nm, device=dev, offline=offline),
      )
      for ew, wm, bm, wu, bu, nm in layer_inits
    ]
    self.w_nh1 = MatParam(cfg.hidden, cfg.hidden // 2, w_nh1, device=dev, offline=offline)
    self.b_nh1 = VecParam(cfg.nh1t, b_nh1, device=dev, offline=offline)
    self.w_nh2 = MatParam(cfg.hidden // 2, 16, w_nh2, device=dev, offline=offline)
    self.b_nh2 = VecParam(1, b_nh2, device=dev, offline=offline)
    self.w_gh1 = MatParam(cfg.gt * 16, cfg.hidden, w_gh1, device=dev, offline=offline)
    self.b_gh1 = VecParam(cfg.ht, b_gh1, device=dev, offline=offline)
    self.w_gh2 = MatParam(cfg.hidden, 16, w_gh2, device=dev, offline=offline)
    self.b_gh2 = VecParam(1, b_gh2, device=dev, offline=offline)

    if offline:
      self.opt_state = Buffer((1, 1, 16), dtypes.f32)
    else:
      opt_np = np.zeros((1, 1, 16), dtype=np.float32)
      opt_np[0, 0, 0], opt_np[0, 0, 1], opt_np[0, 0, 2] = 1.0, 1.0, lr
      self.opt_state = _buf_f32(opt_np, (1, 1, 16), device=dev)

    self.graph: Queue | None = None
    self._temps: list[Buffer] = []
    self._compiled: Queue | None = None
    self._step_sig = None
    self._eval_compiled: Queue | None = None
    self._eval_sig = None

  def _call(self, fn, *args, cores=1, **opts):
    k = bh.kernel(fn, cores=cores, **opts)
    out = k.enqueue(self.graph, *args)
    if self.offline:
      return out
    ins = {id(a) for a in args if isinstance(a, Buffer)}
    outs = out if isinstance(out, tuple) else (out,)
    for b in outs:
      if id(b) not in ins:
        self._temps.append(b)
    return out

  def _mat_dw_into(self, x: Buffer, dy: Buffer, dw_dst: Buffer, kt: int, nt: int):
    m = self.batch_size * self.cfg.nt
    nb = pick_divisor(nt, 4)
    ng = nt // nb
    max_s = max(1, self.workers // max(1, kt * ng))
    splits = pick_divisor(m, max_s)
    xv, yv = x.view(m, kt, 16, 16), dy.view(m, nt, 16, 16)
    if splits == 1:
      part = self._call(mat_dw_split, xv, yv, cores=min(self.workers, kt * ng), splits=1, nb=nb, phases=self.phases)
      return self._call(mat_dw_reduce, part.view(1, kt, nt, 16, 16), dw_dst, cores=min(self.workers, kt * nt))
    part = self._call(mat_dw_split, xv, yv, cores=min(self.workers, splits * kt * ng), splits=splits, nb=nb, phases=self.phases)
    return self._call(mat_dw_reduce, part.view(splits, kt, nt, 16, 16), dw_dst, cores=min(self.workers, kt * nt))

  def _mat_dw(self, x: Buffer, dy: Buffer, p: MatParam):
    return self._mat_dw_into(x, dy, p.dw, p.kt, p.nt)

  def _mat_dw_cat(self, x1: Buffer, x2: Buffer, dy: Buffer, p: MatParam):
    k1, k2 = x1.shape[2], x2.shape[2]
    self._mat_dw_into(x1, dy, slice_buf(p.dw, 0, k1), k1, p.nt)
    self._mat_dw_into(x2, dy, slice_buf(p.dw, k1, k2), k2, p.nt)
    return p.dw

  def _vec_dw(self, x: Buffer, dy: Buffer, p: MatParam):
    nc = min(self.workers, p.kt * p.nt)
    return self._call(vec_dw, x, dy, p.dw, cores=nc)

  def _reduce(self, part: Buffer, p: VecParam):
    nc = min(self.workers, p.c_tiles)
    return self._call(reduce_part, part.view(self.batch_size, p.c_tiles, 1, 16), p.dw, cores=nc)

  def _update(self, p: MatParam | VecParam):
    is_mat = isinstance(p, MatParam)
    nc = min(self.workers, p.n_tiles)
    shape = (p.n_tiles, 16 if is_mat else 1, 16)
    state = (p.w_f32 if is_mat else p.w, p.dw, p.m, p.v)
    self._call(
      adamw,
      *(t.view(*shape) for t in state),
      self.opt_state,
      p.w_bf16.view(*shape) if is_mat else None,
      cores=nc,
      b1=self.b1,
      b2=self.b2,
      eps=self.eps,
      wd=self.wd,
    )

  def all_params(self) -> list[MatParam | VecParam]:
    ps: list[MatParam | VecParam] = [self.w_in, self.b_in, self.in_norm]
    for l in self.layers:
      ps.extend([l.edge_w, l.w_msg, l.b_msg, l.w_upd, l.b_upd, l.norm])
    ps.extend([self.w_nh1, self.b_nh1, self.w_nh2, self.b_nh2, self.w_gh1, self.b_gh1, self.w_gh2, self.b_gh2])
    return ps

  def forward(self, x_in: Buffer, adj: Buffer, node_w: Buffer, role_oh: Buffer, glob_in: Buffer, target: Buffer):
    cfg = self.cfg
    nc = min(self.workers, self.batch_size)
    h_f32, h_bf16, pre0, rstd0 = self._call(
      in_proj_fwd, x_in, self.w_in.w_bf16, self.b_in.w, self.in_norm.w,
      cores=nc, eps=cfg.rms_eps, phases=self.phases,
    )
    saved: list[SavedLayer] = []
    for l in self.layers:
      h_in_bf16 = h_bf16
      h_f32, h_bf16, m_save, agg_save, pre_n, rs = self._call(
        mpnn_layer_fwd, h_f32, h_bf16, adj,
        l.w_msg.w_bf16, l.b_msg.w, l.edge_w.w.view(DIR_RELS, EDGE_DIM, 1, 16),
        l.w_upd.w_bf16, l.b_upd.w, l.norm.w,
        cores=nc, eps=cfg.rms_eps, phases=self.phases,
      )
      saved.append(SavedLayer(h_in_bf16, m_save, agg_save, pre_n, rs))

    ro = self._call(
      readout_fwd, h_f32, h_bf16, node_w, role_oh, glob_in, target,
      self.w_nh1.w_bf16, self.b_nh1.w, self.w_nh2.w_bf16, self.b_nh2.w,
      self.w_gh1.w_bf16, self.b_gh1.w, self.w_gh2.w_bf16, self.b_gh2.w,
      cores=nc, beta=cfg.smooth_l1_beta, gamma_weight=cfg.gamma_weight, phases=self.phases,
    )
    loss = self._call(sum_loss, ro[1], cores=1)
    return loss, ro[0], (h_f32, h_bf16, pre0, rstd0, saved, ro)

  def step(self, x_in: Buffer, adj: Buffer, node_w: Buffer, role_oh: Buffer, glob_in: Buffer, target: Buffer, *, run_opt: bool = True):
    cfg = self.cfg
    nc = min(self.workers, self.batch_size)
    loss, pred_meta, ctx = self.forward(x_in, adj, node_w, role_oh, glob_in, target)
    h_last_f32, h_last_bf16, pre0, rstd0, saved, ro = ctx
    pred_m, _, u1_s, a1_s, z_s, eng_s, hmax_s, gin_s, ghpre_s, ghact_s = ro

    # Readout backward (+ optional pairwise ranking gradient on core 0)
    d_pair = (
      self._call(pairwise_grad, pred_m, target, cores=1, pair_beta=cfg.pair_beta)
      if cfg.pair_weight > 0.0 else None
    )
    dh, d_out_s, d_ghpre_s, dz_s, du1_s, dbn1_p, dbn2_p = self._call(
      readout_bwd, pred_m, target, eng_s, u1_s, z_s, h_last_f32, hmax_s, ghpre_s,
      node_w, role_oh, self.w_gh2.w_bf16, self.w_gh1.w_bf16, self.w_nh2.w_bf16, self.w_nh1.w_bf16, d_pair,
      cores=nc, beta=cfg.smooth_l1_beta, gamma_weight=cfg.gamma_weight, phases=self.phases,
    )
    self._vec_dw(ghact_s, d_out_s, self.w_gh2)
    self._reduce(d_out_s, self.b_gh2)
    self._vec_dw(gin_s, d_ghpre_s, self.w_gh1)
    self._reduce(d_ghpre_s, self.b_gh1)
    self._mat_dw(a1_s, dz_s, self.w_nh2)
    self._reduce(dbn2_p, self.b_nh2)
    self._mat_dw(h_last_bf16, du1_s, self.w_nh1)
    self._reduce(dbn1_p, self.b_nh1)

    # MPNN layers backward
    for l in reversed(self.layers):
      sv = saved.pop()
      dh, d_upd, d_m, dg_p, dew_p, dbu_p, dbm_p = self._call(
        mpnn_layer_bwd, dh, sv.pre_norm, sv.rstd, sv.m_save, adj,
        l.norm.w, l.w_upd.w_bf16, l.edge_w.w.view(DIR_RELS, EDGE_DIM, 1, 16), l.w_msg.w_bf16,
        cores=nc, phases=self.phases,
      )
      self._mat_dw_cat(sv.h_in_bf16, sv.agg_save, d_upd, l.w_upd)
      self._mat_dw(sv.h_in_bf16, d_m, l.w_msg)
      self._reduce(dg_p, l.norm)
      self._reduce(dew_p, l.edge_w)
      self._reduce(dbu_p, l.b_upd)
      self._reduce(dbm_p, l.b_msg)

    # in_proj backward
    d_pre0, dg0_p, db0_p = self._call(in_proj_bwd, dh, pre0, rstd0, self.in_norm.w, cores=nc)
    self._mat_dw(x_in, d_pre0, self.w_in)
    self._reduce(dg0_p, self.in_norm)
    self._reduce(db0_p, self.b_in)

    # AdamW update
    if run_opt:
      self._call(adam_schedule, self.opt_state, cores=1, b1=self.b1, b2=self.b2)
      for p in self.all_params():
        self._update(p)
    return loss, pred_meta, eng_s

  def make_batch_buffers(self, packed: dict[str, np.ndarray]) -> tuple[Buffer, ...]:
    dev = self.card if self.card is not None else 0
    return (
      _buf_bf16(packed["x_in"], packed["x_in"].shape, device=dev),
      _buf_bf16(packed["adj"], packed["adj"].shape, device=dev),
      _buf_f32(packed["node_w"], packed["node_w"].shape, device=dev),
      _buf_f32(packed["role_oh"], packed["role_oh"].shape, device=dev),
      _buf_f32(packed["glob_in"], packed["glob_in"].shape, device=dev),
      _buf_f32(packed["target"], packed["target"].shape, device=dev),
    )

  def _offline_batch_specs(self) -> tuple[Buffer, ...]:
    cfg, B = self.cfg, self.batch_size
    return (
      Buffer((B, cfg.nt, cfg.it, 16, 16), dtypes.bf16),
      Buffer((B, DIR_RELS, 3, cfg.nt, cfg.nt, 16, 16), dtypes.bf16),
      Buffer((B, cfg.nt, 16, 16), dtypes.f32),
      Buffer((B, cfg.nt, 16, 16), dtypes.f32),
      Buffer((B, cfg.glob_tiles, 1, 16), dtypes.f32),
      Buffer((B, 1, 16), dtypes.f32),
    )

  def trace_offline(self, *, run_opt: bool = True) -> Queue:
    assert self.offline, "trace_offline requires offline=True"
    self.graph = Queue(grid=self.grid, stage="emit")
    self.step(*self._offline_batch_specs(), run_opt=run_opt)
    return self.graph

  def train_step(self, batch_bufs: tuple[Buffer, ...], *, use_jit: bool = True, run_opt: bool = True):
    sig = (tuple(b.key for b in batch_bufs), run_opt)
    names = ("x_in", "adj", "node_w", "role_oh", "glob_in", "target")
    patches = {n: b.mem for n, b in zip(names, batch_bufs, strict=True)}
    if not use_jit or self._step_sig != sig:
      self._compiled = None
      for t in self._temps:
        t.free()
      self._temps = []
      q = Queue()
      self.graph = q
      mem_slots = {id(b.mem): (n, b.mem.addr) for n, b in zip(names, batch_bufs, strict=True)}
      root_slots = {id(b.mem.root): (n, b.mem.root.addr) for n, b in zip(names, batch_bufs, strict=True)}
      self._step_out = self.step(*batch_bufs, run_opt=run_opt)
      self._step_graph = q
      self._compiled = q.compile(_inputs=(mem_slots, root_slots))
      self._step_sig = sig
    self._compiled.run(patches, wait=True)
    loss_buf, pred_buf, eng_buf = self._step_out
    return float(loss_buf.numpy(raw=True).flat[0]), pred_buf, eng_buf

  def eval_batch(self, batch_bufs: tuple[Buffer, ...]) -> np.ndarray:
    """Run forward-only inference on Blackhole and return predicted log2(cycles) [B]."""
    sig = tuple(b.key for b in batch_bufs)
    names = ("x_in", "adj", "node_w", "role_oh", "glob_in", "target")
    patches = {n: b.mem for n, b in zip(names, batch_bufs, strict=True)}
    if self._eval_sig != sig:
      q = Queue()
      self.graph = q
      mem_slots = {id(b.mem): (n, b.mem.addr) for n, b in zip(names, batch_bufs, strict=True)}
      root_slots = {id(b.mem.root): (n, b.mem.root.addr) for n, b in zip(names, batch_bufs, strict=True)}
      _, pred_meta, _ = self.forward(*batch_bufs)
      self._eval_out = pred_meta
      self._eval_compiled = q.compile(_inputs=(mem_slots, root_slots))
      self._eval_sig = sig
    self._eval_compiled.run(patches, wait=True)
    return self._eval_out.numpy(raw=True)[:, 0, 0]

  def set_lr(self, lr: float):
    """Update learning rate in on-device AdamW schedule buffer."""
    self.lr = lr
    if not self.offline and self.opt_state.mem is not None:
      cur = np.ascontiguousarray(self.opt_state.numpy(raw=True), np.float32).copy()
      cur[0, 0, 2] = lr
      self.opt_state.card.copy_host(True, self.opt_state.mem.addr, cur)

  def export_weights_list(self) -> list[np.ndarray]:
    """Return weights in exact CycleModel.parameters() order (FP32 numpy)."""
    cfg, h, dm = self.cfg, self.cfg.hidden, DIR_RELS * self.cfg.rel_dim
    out = [
      self.w_in.numpy_w()[:cfg.in_dim, :h].T.copy(),
      self.b_in.numpy_w(h).copy(),
      self.in_norm.numpy_w(h).copy(),
    ]
    for l in self.layers:
      ew = l.edge_w.w.numpy(raw=True)[:, 0, 0].reshape(DIR_RELS, EDGE_DIM).copy()
      out.extend([
        ew,
        l.w_msg.numpy_w()[:h, :dm].T.copy(),
        l.b_msg.numpy_w(dm).copy(),
        l.w_upd.numpy_w()[:h + dm, :h].T.copy(),
        l.b_upd.numpy_w(h).copy(),
        l.norm.numpy_w(h).copy(),
      ])
    out.extend([
      self.w_nh1.numpy_w()[:h, :h // 2].T.copy(),
      self.b_nh1.numpy_w(h // 2).copy(),
      self.w_nh2.numpy_w()[:h // 2, :4].T.copy(),
      self.b_nh2.numpy_w(4).copy(),
      unpack_glob_h1_weight(self.w_gh1.numpy_w(), cfg).T.copy(),
      self.b_gh1.numpy_w(h).copy(),
      self.w_gh2.numpy_w()[:h, :2].T.copy(),
      self.b_gh2.numpy_w(2).copy(),
    ])
    return out

  def save_bin(self, path: str | Path):
    """Save weights in exact BHGRAPH8 `.bin` format readable by `tinybh.sim.Predictor`."""
    cfg = self.cfg
    with open(path, "wb") as f:
      f.write(struct.pack("<8sIIIII", MAGIC, NODE_DIM, GLOBAL_DIM, cfg.hidden, cfg.depth, cfg.rel_dim))
      for arr in self.export_weights_list():
        arr.astype("<f4").tofile(f)


# =============================================================================
# Dataset Loading Helper
# =============================================================================


def load_bhgraph8_dataset(cache_path: str | Path | None = None, n_pad: int = 64, max_graphs: int | None = None):
  """Load pre-encoded (rows, graphs) from cache if dims match, else encode real rows or synthesize fallback graphs."""
  p = Path(cache_path) if cache_path else Path("/tmp/bhgraph8_cache.pt")
  if p.exists():
    import torch
    blob = torch.load(p, weights_only=False)
    rows, graphs = blob["rows"], blob["graphs"]
    if graphs and graphs[0][0].shape[1] == NODE_DIM and graphs[0][5].shape[0] == GLOBAL_DIM:
      filt_rows, filt_graphs = [], []
      for r, g in zip(rows, graphs):
        if len(g[0]) <= n_pad:
          filt_rows.append(r)
          filt_graphs.append(g)
          if max_graphs is not None and len(filt_graphs) >= max_graphs:
            break
      targets = np.array([math.log2(max(1.0, float(median(r["cycles"])))) for r in filt_rows], dtype=np.float32)
      return filt_rows, filt_graphs, targets
  # Encode real rows from extra/sim/data if available and small sample requested
  data_dir = Path(__file__).resolve().parent.parent / "extra" / "sim" / "data"
  if max_graphs is not None and data_dir.exists():
    try:
      from extra.sim.train import lower as sim_lower, read_rows
      from tinybh.sim.graph import encode
      files = sorted(data_dir.glob("*.jsonl.gz"))
      if files:
        filt_rows, filt_graphs = [], []
        for f in files:
          for r in read_rows([f]):
            try:
              g = encode(sim_lower(r), params=r.get("params") or None)
            except Exception:
              continue
            if len(g[0]) <= n_pad:
              filt_rows.append(r)
              filt_graphs.append(g)
              if len(filt_graphs) >= max_graphs:
                targets = np.array([math.log2(max(1.0, float(median(x["cycles"])))) for x in filt_rows], dtype=np.float32)
                return filt_rows, filt_graphs, targets
    except Exception:
      pass
  # Synthetic fallback if cache/data unavailable or dims mismatch
  rng = np.random.default_rng(0)
  graphs, targets = [], []
  count = max_graphs or 140
  for i in range(count):
    n = int(rng.integers(6, min(n_pad, 48) + 1))
    nodes = np.zeros((n, NODE_DIM), dtype=np.float32)
    kinds = rng.integers(0, 27, size=(n,))
    nodes[np.arange(n), kinds] = 1.0
    nodes[:, 27:] = rng.uniform(0.0, 1.0, (n, NODE_DIM - 27)).astype(np.float32)
    roles = rng.integers(-1, 5, size=(n,), dtype=np.int32)
    weights = rng.uniform(0.1, 200.0, (n, 4)).astype(np.float32)
    m = int(rng.integers(n, 3 * n))
    edges = np.stack([rng.integers(0, n, m), rng.integers(0, NUM_RELS, m), rng.integers(0, n, m)], axis=1).astype(np.int32)
    edges = edges[edges[:, 0] != edges[:, 2]]
    efeats = rng.uniform(0.0, 1.0, (len(edges), EDGE_DIM)).astype(np.float32)
    glob = rng.uniform(0.0, 1.0, (GLOBAL_DIM,)).astype(np.float32)
    graphs.append((nodes, roles, weights, edges, efeats, glob))
    targets.append(float(rng.uniform(10.0, 18.0)))
  return None, graphs, np.array(targets, dtype=np.float32)


def _weights_match_dims(path: Path = DEFAULT_WEIGHTS) -> bool:
  if not path.exists():
    return False
  raw = path.read_bytes()
  if len(raw) < 28:
    return False
  tag, ndim, gdim, *_ = struct.unpack_from("<8sIIIII", raw)
  return tag == MAGIC and ndim == NODE_DIM and gdim == GLOBAL_DIM


# =============================================================================
# Self-Prediction Helper (BHGRAPH8 predicts its own training step time!)
# =============================================================================


def predict_queue_cycles(q: Queue) -> tuple[float, list[tuple[str, int, int, float]]]:
  """Call `bh.sim.predict_cycles` on every kernel in a compiled/traced `Queue`."""
  if not DEFAULT_WEIGHTS.exists():
    raise FileNotFoundError(f"BHGRAPH8 weights not found at {DEFAULT_WEIGHTS}")
  counts: dict[int, int] = {}
  kps: dict[int, tuple[str, object]] = {}
  for op in q.ops:
    if op.kind != "exec":
      continue
    p0 = op.payload[0]
    kp = q._kernels.get(p0.pid) if hasattr(p0, "pid") else p0
    if kp is None:
      continue
    kid = id(kp)
    counts[kid] = counts.get(kid, 0) + 1
    kps[kid] = (op.name, kp)
  rows = []
  total = 0.0
  for kid, cnt in counts.items():
    name, kp = kps[kid]
    cyc = float(bh.sim.predict_cycles(kp))
    cores = int(getattr(kp, "cores", 0))
    rows.append((name, cores, cnt, cyc))
    total += cyc * cnt
  rows.sort(key=lambda r: -(r[2] * r[3]))
  return total, rows


def print_self_sim_report(q: Queue, measured_ms: float | None = None, freq_ghz: float = 1.35):
  if not _weights_match_dims(DEFAULT_WEIGHTS):
    print(f"[self-sim] skipped: {DEFAULT_WEIGHTS} missing or dim mismatch (expected NODE_DIM={NODE_DIM}, GLOBAL_DIM={GLOBAL_DIM})")
    return
  total_cyc, rows = predict_queue_cycles(q)
  pred_ms = total_cyc / (freq_ghz * 1e6)
  print("\n=== BHGRAPH8 Self-Simulation (predicting its own Blackhole trainer!) ===")
  print(f"{'kernel':28s} {'cores':>5s} {'calls':>5s} {'pred_cyc/call':>14s} {'pred_total_us':>14s} {'share':>7s}")
  for name, cores, cnt, cyc in rows:
    tot_us = (cyc * cnt) / (freq_ghz * 1e3)
    pct = 100.0 * (cyc * cnt) / max(1.0, total_cyc)
    print(f"{name:28s} {cores:5d} {cnt:5d} {cyc:14.0f} {tot_us:14.1f} {pct:6.1f}%")
  print(f"Predicted total step: {total_cyc:,.0f} cycles = {pred_ms:.3f} ms @ {freq_ghz:.2f} GHz")
  if measured_ms is not None:
    ratio = pred_ms / measured_ms
    err = 100.0 * (ratio - 1.0)
    print(f"Measured silicon step: {measured_ms:.3f} ms  |  sim/silicon = {ratio:.3f}x ({err:+.1f}%)")


# =============================================================================
# Offline Check, Numerical Parity Check, Overfit, Train, Self-Sim
# =============================================================================


def run_offline(cfg: BHGraphConfig, batch_size: int, phases: int):
  t0 = time.perf_counter()
  trainer = BHGraphTrainer(cfg=cfg, batch_size=batch_size, phases=phases, offline=True, grid=P150)
  q = trainer.trace_offline(run_opt=True)
  uniq = {p.binary.pid: p for _, p in q.launches}
  peak_l1 = max((p.binary.l1_end for p in uniq.values()), default=0)
  total_code = sum(len(p.binary.image) for p in uniq.values())
  print(
    f"BHGRAPH8 offline emit OK in {time.perf_counter() - t0:.2f}s: "
    f"B={batch_size}, N_PAD={cfg.n_pad}, H={cfg.hidden}, D={cfg.depth}, R={cfg.rel_dim} | "
    f"{len(q.launches)} launches, {len(uniq)} unique kernels, "
    f"{total_code // 1024} KiB code, peak L1 {peak_l1 / 1024:.1f} KiB"
  )
  rep = q.precision()
  print(f"Precision audit: {rep}")
  if _weights_match_dims(DEFAULT_WEIGHTS):
    print_self_sim_report(q)


def run_check(cfg: BHGraphConfig, batch_size: int, phases: int, cache_path: str | None):
  import torch
  import torch.nn.functional as F
  from extra.sim.model import CycleModel, pack_batch

  print(f"=== Numerical Parity Check vs PyTorch CycleModel (B={batch_size}, N_PAD={cfg.n_pad}, phases={phases}) ===")
  _, graphs, targets = load_bhgraph8_dataset(cache_path, n_pad=cfg.n_pad, max_graphs=batch_size)
  graphs = graphs[:batch_size]
  targets = targets[:batch_size]

  torch.manual_seed(42)
  pt = CycleModel(hidden=cfg.hidden, depth=cfg.depth, rel_dim=cfg.rel_dim)
  # Give glob_h2 small non-zero init so glob_h1, h_mean, h_max, ratios grads are ALL non-zero on step 0 too!
  with torch.no_grad():
    pt.glob_h2.weight.uniform_(-0.05, 0.05)
    pt.glob_h2.bias.uniform_(-0.05, 0.05)
    for l in pt.layers:
      l.edge_w.uniform_(-0.2, 0.2)

  lr, b1, b2, eps, wd = 3e-3, 0.9, 0.999, 1e-8, 1e-4
  trainer = BHGraphTrainer(
    cfg=cfg, batch_size=batch_size, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
    phases=phases, init_from_torch=pt,
  )
  packed = pack_dense_batch(graphs, targets, batch_size, cfg)
  batch_bufs = trainer.make_batch_buffers(packed)

  # Reference PyTorch forward + backward + 2 AdamW steps (both FP32 and BF16-matmul/FP32-accum!)
  pt_batch = pack_batch(graphs)
  y_t = torch.from_numpy(targets)

  def pt_step(model, opt, use_bf16_mm: bool = False):
    opt.zero_grad()
    if use_bf16_mm:
      with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        pred, eng, launch, body = model(pt_batch, return_parts=True)
    else:
      pred, eng, launch, body = model(pt_batch, return_parts=True)
    loss = F.smooth_l1_loss(pred, y_t, beta=cfg.smooth_l1_beta)
    if cfg.gamma_weight > 0.0:
      m_base = eng[:, :8].amax(dim=-1) + eng[:, 8] + 1e-3
      log_gamma = torch.log((body / m_base).clamp(min=1e-3))
      loss = loss + cfg.gamma_weight * log_gamma.square().mean()
    loss.backward()
    grads = [p.grad.detach().clone().numpy() for p in model.parameters()]
    opt.step()
    ws = [p.detach().clone().numpy() for p in model.parameters()]
    return float(loss.detach()), pred.detach().numpy(), eng.detach().numpy(), launch.detach().numpy(), body.detach().numpy(), grads, ws

  # Clone model for BF16-matmul comparison
  pt_bf16 = CycleModel(hidden=cfg.hidden, depth=cfg.depth, rel_dim=cfg.rel_dim)
  pt_bf16.load_state_dict(pt.state_dict())
  opt_f32 = torch.optim.AdamW(pt.parameters(), lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
  opt_bf16 = torch.optim.AdamW(pt_bf16.parameters(), lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)

  # Capture initial weights before step 1 for exact AdamW formula check
  init_ws = [p.detach().clone().numpy() for p in pt.parameters()]

  # Step 1 (grad check + AdamW step 1)
  loss_bh, pred_buf, eng_buf = trainer.train_step(batch_bufs, use_jit=False, run_opt=True)
  meta_bh = pred_buf.numpy(raw=True)[:, 0, :]
  pred_bh, launch_bh, body_bh = meta_bh[:, 0], meta_bh[:, 1], meta_bh[:, 2]
  eng_bh = eng_buf.numpy(raw=True)[:, 0, :NUM_ENG]

  loss_f32, pred_f32, eng_f32, launch_f32, body_f32, grads_f32, ws_f32 = pt_step(pt, opt_f32, use_bf16_mm=False)
  loss_bf16, pred_bf16, _, _, _, grads_bf16, ws_bf16 = pt_step(pt_bf16, opt_bf16, use_bf16_mm=True)

  def rel_err(a, b):
    return float(np.linalg.norm(a - b) / max(1e-12, np.linalg.norm(b)))

  print(f"Step 1 loss:   BH={loss_bh:.6f}  PT_f32={loss_f32:.6f} (abs={abs(loss_bh - loss_f32):.2e})  "
        f"PT_bf16={loss_bf16:.6f} (abs={abs(loss_bh - loss_bf16):.2e})")
  print(f"Step 1 pred:   max_abs_f32={np.max(np.abs(pred_bh - pred_f32)):.2e}  rel_f32={rel_err(pred_bh, pred_f32):.2e}  "
        f"rel_bf16={rel_err(pred_bh, pred_bf16):.2e}")
  print(f"Step 1 eng:    rel_f32={rel_err(eng_bh, eng_f32):.2e}  launch_rel={rel_err(launch_bh, launch_f32):.2e}  "
        f"body_rel={rel_err(body_bh, body_f32):.2e}")

  # Compare every parameter gradient and exact AdamW step-1 update!
  p_names = [n for n, _ in pt.named_parameters()]
  bh_grads = [
    trainer.w_in.numpy_dw()[:cfg.in_dim, :cfg.hidden].T,
    trainer.b_in.numpy_dw(cfg.hidden),
    trainer.in_norm.numpy_dw(cfg.hidden),
  ]
  for l in trainer.layers:
    dm = DIR_RELS * cfg.rel_dim
    bh_grads.extend([
      l.edge_w.dw.numpy(raw=True)[:, 0, 0].reshape(DIR_RELS, EDGE_DIM),
      l.w_msg.numpy_dw()[:cfg.hidden, :dm].T,
      l.b_msg.numpy_dw(dm),
      l.w_upd.numpy_dw()[:cfg.hidden + dm, :cfg.hidden].T,
      l.b_upd.numpy_dw(cfg.hidden),
      l.norm.numpy_dw(cfg.hidden),
    ])
  bh_grads.extend([
    trainer.w_nh1.numpy_dw()[:cfg.hidden, :cfg.hidden // 2].T,
    trainer.b_nh1.numpy_dw(cfg.hidden // 2),
    trainer.w_nh2.numpy_dw()[:cfg.hidden // 2, :4].T,
    trainer.b_nh2.numpy_dw(4),
    unpack_glob_h1_weight(trainer.w_gh1.numpy_dw(), cfg).T,
    trainer.b_gh1.numpy_dw(cfg.hidden),
    trainer.w_gh2.numpy_dw()[:cfg.hidden, :2].T,
    trainer.b_gh2.numpy_dw(2),
  ])
  bh_ws = trainer.export_weights_list()

  max_g_rel_f32 = max_g_rel_bf16 = max_pt_bf16_vs_f32 = max_adam_err = 0.0
  for name, w0, g_bh, g_f, g_b, w_bh in zip(p_names, init_ws, bh_grads, grads_f32, grads_bf16, bh_ws, strict=True):
    rf = rel_err(g_bh, g_f)
    rb = rel_err(g_bh, g_b)
    r_pt = rel_err(g_b, g_f)
    # Exact FP32 AdamW step-1 reference on device's own FP32 gradient:
    w_adam_ref = w0 * (1.0 - lr * wd) - lr * g_bh / (np.abs(g_bh) + eps)
    ae = float(np.max(np.abs(w_bh - w_adam_ref)))
    max_g_rel_f32 = max(max_g_rel_f32, rf)
    max_g_rel_bf16 = max(max_g_rel_bf16, rb)
    max_pt_bf16_vs_f32 = max(max_pt_bf16_vs_f32, r_pt)
    max_adam_err = max(max_adam_err, ae)
    print(f"  {name:22s}: grad_rel(f32)={rf:.2e}  grad_rel(bf16)={rb:.2e}  pt_bf16_vs_f32={r_pt:.2e}  adam_max={ae:.2e}")

  # Step 2 (verify multi-step AdamW momentum/variance & replayable Queue!)
  loss_bh2, _, _ = trainer.train_step(batch_bufs, use_jit=True, run_opt=True)
  loss_f32_2, _, _, _, _, _, ws_f32_2 = pt_step(pt, opt_f32, use_bf16_mm=False)
  loss_bf16_2, _, _, _, _, _, _ = pt_step(pt_bf16, opt_bf16, use_bf16_mm=True)
  print(f"Step 2 loss:   BH={loss_bh2:.6f}  PT_f32={loss_f32_2:.6f} (abs={abs(loss_bh2 - loss_f32_2):.2e})  "
        f"PT_bf16={loss_bf16_2:.6f} (abs={abs(loss_bh2 - loss_bf16_2):.2e})")

  # Verify save_bin -> tinybh.sim.Predictor roundtrip
  tmp_bin = Path("/tmp/test_bhgraph8_export.bin")
  trainer.save_bin(tmp_bin)
  from tinybh.sim.predict import Predictor
  pred_obj = Predictor(tmp_bin)
  p0_pred = math.log2(max(1.0, pred_obj._run(graphs[0])))
  bh_eval = trainer.eval_batch(batch_bufs)[0]
  print(f"Export .bin roundtrip (graph 0): Predictor={p0_pred:.5f}  BH_eval={bh_eval:.5f}  diff={abs(p0_pred - bh_eval):.2e}")
  tmp_bin.unlink(missing_ok=True)

  grad_tol = max(3e-2, 1.25 * max_pt_bf16_vs_f32)
  assert abs(loss_bh - loss_f32) < 2e-2, f"loss mismatch: {loss_bh} vs {loss_f32}"
  assert max_g_rel_f32 < grad_tol, f"max grad_rel(f32) too high: {max_g_rel_f32} (tol={grad_tol:.2e})"
  assert max_adam_err < 2e-5, f"max step-1 AdamW update diff too high: {max_adam_err}"
  assert abs(loss_bh2 - loss_f32_2) < 2e-2, f"step-2 loss mismatch: {loss_bh2} vs {loss_f32_2}"
  assert abs(p0_pred - bh_eval) < 5e-2, f"export .bin roundtrip mismatch: {p0_pred} vs {bh_eval}"
  print(f"ALL NUMERICAL PARITY CHECKS PASSED! "
        f"(BH_vs_f32={max_g_rel_f32:.2e}, PT_bf16_vs_f32={max_pt_bf16_vs_f32:.2e}, "
        f"BH_vs_bf16={max_g_rel_bf16:.2e}, max adam_err={max_adam_err:.2e})")


def run_overfit(cfg: BHGraphConfig, batch_size: int, steps: int, lr: float, phases: int, cache_path: str | None):
  _, graphs, targets = load_bhgraph8_dataset(cache_path, n_pad=cfg.n_pad, max_graphs=batch_size)
  graphs, targets = graphs[:batch_size], targets[:batch_size]
  trainer = BHGraphTrainer(cfg=cfg, batch_size=batch_size, lr=lr, phases=phases, seed=11)
  bufs = trainer.make_batch_buffers(pack_dense_batch(graphs, targets, batch_size, cfg))

  losses, times = [], []
  for step in range(steps):
    ts = time.perf_counter()
    loss, _, _ = trainer.train_step(bufs, use_jit=True, run_opt=True)
    dt = (time.perf_counter() - ts) * 1e3
    losses.append(loss)
    if step >= 2:
      times.append(dt)
    if step in (0, 1, 2, 5, 10, 20, 30, steps - 1) or step % 20 == 0:
      print(f"step {step:3d}: loss={loss:.5f}  step_time={dt:.2f} ms", flush=True)
  med_ms = float(np.median(times)) if times else 0.0
  print(f"Overfit (B={batch_size}, N_PAD={cfg.n_pad}): loss {losses[0]:.5f} -> {losses[-1]:.5f} | "
        f"median step {med_ms:.2f} ms ({batch_size / (med_ms * 1e-3):.0f} graphs/s)")
  assert losses[-1] < losses[0] * 0.25, f"loss did not decrease enough: {losses[0]} -> {losses[-1]}"


def _make_paired_batches(
  train_ids: list[int],
  rows: list[dict],
  batch_size: int,
  rng: np.random.Generator,
  pair_weight: float,
) -> list[tuple[list[int], np.ndarray]]:
  """Build sqrt-family-balanced batches placing same-group schedule pairs in adjacent (2k, 2k+1) slots."""
  from collections import defaultdict
  from extra.sim.train import group_key

  fam_groups: dict[str, dict[object, list[int]]] = defaultdict(lambda: defaultdict(list))
  for idx in train_ids:
    fam, gkey = group_key(rows[idx])
    fam_groups[fam][gkey].append(idx)

  # Create pairs (a, b, is_pair) with mild sqrt family balancing.
  counts = {f: sum(len(v) for v in gs.values()) for f, gs in fam_groups.items()}
  target_rows = int(np.median(list(counts.values())) * 2.0) if len(counts) > 1 else 0
  pairs: list[tuple[int, int, bool]] = []
  singles: list[int] = []
  for fam, gs in fam_groups.items():
    reps = min(4, max(1, round((target_rows / counts[fam]) ** 0.5))) if counts[fam] < target_rows else 1
    for _ in range(reps):
      for g in gs.values():
        if len(g) >= 2:
          order = list(rng.permutation(g))
          for k in range(0, len(order) - 1, 2):
            pairs.append((int(order[k]), int(order[k + 1]), True))
          if len(order) % 2 == 1:
            pairs.append((int(order[-1]), int(order[0]), True))
        else:
          singles.append(int(g[0]))
  rng.shuffle(singles)
  for k in range(0, len(singles) - 1, 2):
    pairs.append((singles[k], singles[k + 1], False))
  rng.shuffle(pairs)

  half_b = batch_size // 2
  out: list[tuple[list[int], np.ndarray]] = []
  for s in range(0, len(pairs), half_b):
    chunk = pairs[s:s + half_b]
    if len(chunk) < half_b:
      chunk = chunk + pairs[:half_b - len(chunk)]
    ids: list[int] = []
    pw = np.zeros(batch_size, dtype=np.float32)
    n_active = sum(1 for _, _, flag in chunk if flag)
    w_each = (pair_weight / float(n_active)) if (pair_weight > 0.0 and n_active > 0) else 0.0
    for k, (a, b_, flag) in enumerate(chunk):
      ids.extend((a, b_))
      if flag:
        pw[2 * k] = w_each
        pw[2 * k + 1] = w_each
    out.append((ids, pw))
  return out


def run_train(
  cfg: BHGraphConfig, batch_size: int, steps: int, epochs: int, lr: float, phases: int,
  cache_path: str | None, output_bin: str | None, do_self_sim: bool, seed: int = 11,
):
  from extra.sim.train import report, split

  t0 = time.perf_counter()
  import torch
  blob = torch.load(cache_path, weights_only=False)
  all_rows, all_graphs = blob["rows"], blob["graphs"]
  assert all_graphs[0][0].shape[1] == NODE_DIM and all_graphs[0][5].shape[0] == GLOBAL_DIM, (
    f"cache dims mismatch: got {all_graphs[0][0].shape[1]}/{all_graphs[0][5].shape[0]} vs {NODE_DIM}/{GLOBAL_DIM}"
  )
  all_targets = np.array([math.log2(max(1.0, float(median(r["cycles"])))) for r in all_rows], dtype=np.float32)

  # Guarantee zero exact-graph overlap between train and any held-out split (real model kernels strictly held out!).
  eval_keys = {
    b"".join(a.tobytes() for a in all_graphs[i])
    for i, r in enumerate(all_rows)
    if split(r, holdout_models=True) != "train"
  }
  train_ids = [
    i
    for i, r in enumerate(all_rows)
    if split(r, holdout_models=True) == "train"
    and len(all_graphs[i][0]) <= cfg.n_pad
    and b"".join(a.tobytes() for a in all_graphs[i]) not in eval_keys
  ]
  rng = np.random.default_rng(seed)
  batch_specs = _make_paired_batches(train_ids, all_rows, batch_size, rng, cfg.pair_weight)
  total_steps = epochs * len(batch_specs) if epochs > 0 else steps
  print(
    f"Loaded {len(all_rows)} graphs in {time.perf_counter() - t0:.2f}s | "
    f"train={len(train_ids)} (<= {cfg.n_pad} nodes, 0 eval overlap) | "
    f"batches={len(batch_specs)} B={batch_size} total_steps={total_steps} seed={seed} pair_w={cfg.pair_weight}",
    flush=True,
  )

  tp = time.perf_counter()
  packed_batches = [
    pack_dense_batch([all_graphs[i] for i in ids], all_targets[ids], batch_size, cfg, pair_weights=pw)
    for ids, pw in batch_specs
  ]
  print(f"Packed {len(packed_batches)} batches in {time.perf_counter() - tp:.2f}s", flush=True)

  trainer = BHGraphTrainer(cfg=cfg, batch_size=batch_size, lr=lr, phases=phases, seed=seed)
  tu = time.perf_counter()
  dev_batches = [trainer.make_batch_buffers(p) for p in packed_batches]
  print(f"Uploaded {len(dev_batches)} batches to Blackhole GDDR6 in {time.perf_counter() - tu:.2f}s", flush=True)

  losses, step_ms = [], []
  n_b = len(dev_batches)
  order = rng.permutation(n_b)
  t_run = time.perf_counter()
  for step in range(total_steps):
    if step > 0 and step % n_b == 0:
      order = rng.permutation(n_b)
    cos_lr = lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, total_steps))))
    trainer.set_lr(cos_lr)
    ts = time.perf_counter()
    loss, _, _ = trainer.train_step(dev_batches[int(order[step % n_b])], use_jit=True, run_opt=True)
    dt = (time.perf_counter() - ts) * 1e3
    losses.append(loss)
    if step >= 2:
      step_ms.append(dt)
    if step in (0, total_steps - 1) or (step + 1) % max(1, n_b * 10) == 0:
      ep_cur = (step + 1) / n_b
      avg_last = float(np.mean(losses[max(0, step - n_b + 1):step + 1]))
      print(
        f"ep {ep_cur:5.1f} (step {step+1:5d}/{total_steps}): loss={loss:.5f} (ep_avg={avg_last:.5f}) "
        f"lr={cos_lr:.2e} step={dt:.2f} ms ({time.perf_counter() - t_run:.1f}s)",
        flush=True,
      )

  med_ms = float(np.median(step_ms)) if step_ms else 0.0
  print(
    f"\nBlackhole training done in {time.perf_counter() - t_run:.1f}s: "
    f"loss {losses[0]:.5f} -> {float(np.mean(losses[-min(n_b, len(losses)):])):.5f} | "
    f"median step {med_ms:.2f} ms ({batch_size / (med_ms * 1e-3):.0f} graphs/s)",
    flush=True,
  )

  out_path = Path(output_bin) if output_bin else Path("/tmp/bh_trained_bhgraph8.bin")
  out_path.parent.mkdir(parents=True, exist_ok=True)
  trainer.save_bin(out_path)
  print(f"Saved BHGRAPH8 weights -> {out_path}", flush=True)

  # Full zero-leakage held-out evaluation across ALL 27k graphs (including >64-node kernels!)
  from tinybh.sim.predict import Predictor
  pred_obj = Predictor(out_path)
  pred_np = np.array([pred_obj._run(g) for g in all_graphs], dtype=np.float32)
  report(all_rows, pred_np, holdout_models=True)
  for r, est in zip(all_rows, pred_np):
    if r.get("tiles") == 512 and (
      (r["op"].startswith("swiglu") and r["groups"] == 128)
      or (r["op"].startswith("rms") and r["groups"] == 32)
      or (r["op"] == "rope" and r["groups"] == 32 and r.get("seq") == 32)
    ):
      meas = median(r["cycles"])
      print(
        f"  default {r['op']:10s} meas={meas:9.0f} ({meas/1350:6.1f} us) "
        f"pred={est:9.0f} ({est/1350:6.1f} us) err={100*(est/meas-1):+6.1f}%",
        flush=True,
      )

  if do_self_sim and hasattr(trainer, "_step_graph"):
    print_self_sim_report(trainer._step_graph, measured_ms=med_ms)


def run_self_sim(cfg: BHGraphConfig, batch_size: int, phases: int, cache_path: str | None, iters: int = 20):
  """Run the trainer on card 0, measure steady-state step time, and compare with BHGRAPH8 self-prediction."""
  _, graphs, targets = load_bhgraph8_dataset(cache_path, n_pad=cfg.n_pad, max_graphs=batch_size)
  graphs, targets = graphs[:batch_size], targets[:batch_size]
  trainer = BHGraphTrainer(cfg=cfg, batch_size=batch_size, lr=1e-3, phases=phases, seed=11)
  bufs = trainer.make_batch_buffers(pack_dense_batch(graphs, targets, batch_size, cfg))

  # Warmup (compile + 2 replays)
  for _ in range(3):
    trainer.train_step(bufs, use_jit=True, run_opt=True)

  step_ms = []
  for _ in range(iters):
    ts = time.perf_counter()
    trainer.train_step(bufs, use_jit=True, run_opt=True)
    step_ms.append((time.perf_counter() - ts) * 1e3)
  med_ms = float(np.median(step_ms))
  print(f"Measured silicon step (B={batch_size}, N_PAD={cfg.n_pad}, {iters} iters): "
        f"median={med_ms:.3f} ms  min={min(step_ms):.3f} ms  ({batch_size / (med_ms * 1e-3):.0f} graphs/s)")
  print_self_sim_report(trainer._step_graph, measured_ms=med_ms)


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--offline", action="store_true", help="compile full step offline (to='emit'), audit precision & self-sim")
  ap.add_argument("--check", action="store_true", help="verify exact numerical parity vs PyTorch CycleModel on silicon")
  ap.add_argument("--overfit", action="store_true", help="overfit one batch of real BHGRAPH8 graphs on silicon")
  ap.add_argument("--train", action="store_true", help="train on real BHGRAPH8 dataset on silicon")
  ap.add_argument("--self-sim", action="store_true", help="compare BHGRAPH8 predicted step cycles vs measured silicon time")
  ap.add_argument("--bs", type=int, default=140, help="batch size (default 140 = 1 graph per P150 core)")
  ap.add_argument("--n-pad", type=int, default=64, help="padded node count (multiple of 16; 64 covers 99.7%% of dataset)")
  ap.add_argument("--width", type=int, default=64)
  ap.add_argument("--depth", type=int, default=4)
  ap.add_argument("--rel-dim", type=int, default=16)
  ap.add_argument("--steps", type=int, default=80)
  ap.add_argument("--epochs", type=int, default=0, help="number of full epochs for --train (overrides --steps when > 0)")
  ap.add_argument("--lr", type=float, default=3e-3)
  ap.add_argument("--gamma-weight", type=float, default=0.05)
  ap.add_argument("--pair-weight", type=float, default=2.0, help="pairwise ranking SmoothL1 weight for --train")
  ap.add_argument("--seed", type=int, default=11)
  ap.add_argument("--phases", type=int, default=3, choices=(2, 3, 4))
  ap.add_argument("--cache", default="/tmp/bhgraph8_v2_cache.pt", help="path to pre-encoded BHGRAPH8 cache")
  ap.add_argument("--output", default=None, help="optional path to save trained BHGRAPH8 .bin weights")
  args = ap.parse_args()

  cfg = BHGraphConfig(
    hidden=args.width, depth=args.depth, rel_dim=args.rel_dim,
    n_pad=args.n_pad, gamma_weight=args.gamma_weight,
    pair_weight=args.pair_weight if args.train else 0.0,
  )
  if args.offline:
    return run_offline(cfg, args.bs, args.phases)
  if args.check:
    bs = min(args.bs, 32) if args.bs == 140 else args.bs
    return run_check(cfg, bs, args.phases, args.cache)
  if args.overfit:
    return run_overfit(cfg, args.bs, args.steps, args.lr, args.phases, args.cache)
  if args.self_sim:
    return run_self_sim(cfg, args.bs, args.phases, args.cache)
  if args.train:
    return run_train(cfg, args.bs, args.steps, args.epochs, args.lr, args.phases, args.cache, args.output, do_self_sim=True, seed=args.seed)
  return run_offline(cfg, args.bs, args.phases)


if __name__ == "__main__":
  main()
