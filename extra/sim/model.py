from __future__ import annotations

import struct
import torch
from torch import nn
import torch.nn.functional as F

from tinybh.sim.graph import EDGE_DIM, GLOBAL_DIM, NODE_DIM, NUM_COMM_KINDS, NUM_RELS

from tinybh.sim.predict import MAGIC
DIR_RELS = 2 * NUM_RELS  # 5 forward + 5 backward


class RMSNorm(nn.Module):
  def __init__(self, dim: int, eps: float = 1e-5):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(dim))
    self.eps = eps

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class BiMPNNLayer(nn.Module):
  def __init__(self, hidden: int, rel_dim: int):
    super().__init__()
    self.msg = nn.Linear(hidden, DIR_RELS * rel_dim)
    self.edge_w = nn.Parameter(torch.zeros(DIR_RELS, EDGE_DIM))
    self.upd = nn.Linear(hidden + DIR_RELS * rel_dim, hidden)
    self.norm = RMSNorm(hidden)
    self.rel_dim = rel_dim

  def forward(
    self,
    h: torch.Tensor,
    e_dst: torch.Tensor,
    e_rel: torch.Tensor,
    e_src: torch.Tensor,
    e_feat: torch.Tensor,
  ) -> torch.Tensor:
    # h: (V, H)
    v = h.shape[0]
    rdim = self.rel_dim
    m = self.msg(h).view(v, DIR_RELS, rdim)
    agg = h.new_zeros((v, DIR_RELS, rdim))
    deg = h.new_zeros((v, DIR_RELS))

    if e_dst.numel() > 0:
      # Forward: src -> dst on channel rel
      g_fwd = 1.0 + (self.edge_w[e_rel] * e_feat).sum(dim=-1, keepdim=True)
      msg_fwd = m[e_src, e_rel] * g_fwd
      flat_fwd = e_dst * DIR_RELS + e_rel
      agg.view(v * DIR_RELS, rdim).index_add_(0, flat_fwd, msg_fwd)
      deg.view(v * DIR_RELS).index_add_(0, flat_fwd, h.new_ones(flat_fwd.shape))

      # Backward: dst -> src on channel rel + NUM_RELS
      b_rel = e_rel + NUM_RELS
      g_bwd = 1.0 + (self.edge_w[b_rel] * e_feat).sum(dim=-1, keepdim=True)
      msg_bwd = m[e_dst, b_rel] * g_bwd
      flat_bwd = e_src * DIR_RELS + b_rel
      agg.view(v * DIR_RELS, rdim).index_add_(0, flat_bwd, msg_bwd)
      deg.view(v * DIR_RELS).index_add_(0, flat_bwd, h.new_ones(flat_bwd.shape))

    inv_sqrt = torch.where(deg > 0, deg.clamp(min=1.0).rsqrt(), torch.zeros_like(deg))
    agg = (agg * inv_sqrt.unsqueeze(-1)).view(v, DIR_RELS * rdim)
    return h + F.silu(self.norm(self.upd(torch.cat((h, agg), dim=-1))))


class CycleModel(nn.Module):
  def __init__(self, hidden: int = 64, depth: int = 4, rel_dim: int | None = None):
    super().__init__()
    if rel_dim is None:
      rel_dim = max(8, hidden // 4)
    self.hidden = hidden
    self.depth = depth
    self.rel_dim = rel_dim

    self.in_proj = nn.Linear(NODE_DIM + GLOBAL_DIM, hidden)
    self.in_norm = RMSNorm(hidden)
    self.layers = nn.ModuleList(BiMPNNLayer(hidden, rel_dim) for _ in range(depth))

    # Per-node positive cycle contributions: [role, noc0, noc1, stall] * exp-scale
    self.node_h1 = nn.Linear(hidden, hidden // 2)
    self.node_h2 = nn.Linear(hidden // 2, 8)

    # Scale-free overlap/contention multiplier from pooled graph + engine balance ratios
    self.glob_h1 = nn.Linear(2 * hidden + GLOBAL_DIM + 8, hidden)
    self.glob_h2 = nn.Linear(hidden, 1)
    nn.init.zeros_(self.glob_h2.weight)
    nn.init.zeros_(self.glob_h2.bias)

    # Additive launch/dispatch overhead (cycles)
    self.launch_h1 = nn.Linear(GLOBAL_DIM, 32)
    self.launch_h2 = nn.Linear(32, 1)

  def forward(self, batch: dict[str, torch.Tensor], *, return_parts: bool = False):
    x = batch["x"]                  # (V, NODE_DIM)
    roles = batch["roles"]          # (V,) int64 in [-1, 0..4]
    weights = batch["weights"]      # (V, 5) -> [trips_max, trips_mean*cores, p_loc_tot, p_noc0_tot, p_noc1_tot]
    g_idx = batch["graph_idx"]      # (V,) int64 in [0..B-1]
    e_dst = batch["e_dst"]          # (E,) int64
    e_rel = batch["e_rel"]          # (E,) int64
    e_src = batch["e_src"]          # (E,) int64
    e_feat = batch["e_feat"]        # (E, EDGE_DIM)
    glob = batch["glob"]            # (B, GLOBAL_DIM)
    b = glob.shape[0]

    h = F.silu(self.in_norm(self.in_proj(torch.cat((x, glob[g_idx]), dim=-1))))
    for layer in self.layers:
      h = layer(h, e_dst, e_rel, e_src, e_feat)

    # Residual-over-boop-docs per-node cycle estimates:
    # z[:, 0..2]: bounded multipliers on prior_local, prior_noc0, prior_noc1
    # z[:, 3, 7]: learned stall cycles; z[:, 4, 5]: additive role cycles; z[:, 6]: additive comm cycles
    z = self.node_h2(F.silu(self.node_h1(h)))  # (V, 8)
    w_local = weights[:, 0]
    p_loc = weights[:, 2]
    p_n0 = weights[:, 3]
    p_n1 = weights[:, 4]
    is_comm = (x[:, :NUM_COMM_KINDS].sum(dim=-1) > 0.5).to(h.dtype)

    c_role = p_loc * torch.exp(3.5 * torch.tanh(z[:, 0] * 0.35)) + F.softplus(z[:, 4]) * torch.exp(3.0 * torch.tanh(z[:, 5] * 0.25)) * w_local
    a_noc = F.softplus(z[:, 6]) * w_local * is_comm
    use_n0 = (p_n0 >= p_n1).to(h.dtype)
    c_noc0 = p_n0 * torch.exp(3.5 * torch.tanh(z[:, 1] * 0.35)) + a_noc * use_n0
    c_noc1 = p_n1 * torch.exp(3.5 * torch.tanh(z[:, 2] * 0.35)) + a_noc * (1.0 - use_n0)
    c_stall = F.softplus(z[:, 3]) * torch.exp(4.0 * torch.tanh(z[:, 7] * 0.25)) * w_local

    # Aggregate into 8 buckets per graph: 5 RISC-V roles + NoC0 + NoC1 + stall.
    eng = h.new_zeros((b, 8))
    has_role = roles >= 0
    if has_role.any():
      r_flat = g_idx[has_role] * 8 + roles[has_role]
      eng.view(b * 8).index_add_(0, r_flat, c_role[has_role])
    eng[:, 5].index_add_(0, g_idx, c_noc0 * is_comm)
    eng[:, 6].index_add_(0, g_idx, c_noc1 * is_comm)
    eng[:, 7].index_add_(0, g_idx, c_stall)

    m_base = eng[:, :7].amax(dim=-1) + eng[:, 7] + 1e-3
    s_tot = eng.sum(dim=-1, keepdim=True) + 1e-3
    ratios = eng / s_tot  # (B, 8) scale-free engine balance ratios

    # Graph mean + max pooling over node states.
    counts = h.new_zeros((b, 1))
    counts.index_add_(0, g_idx, h.new_ones((h.shape[0], 1)))
    h_mean = h.new_zeros((b, self.hidden))
    h_mean.index_add_(0, g_idx, h)
    h_mean = h_mean / counts.clamp(min=1.0)

    h_max = h.new_full((b, self.hidden), -1e9)
    h_max.index_reduce_(0, g_idx, h, reduce="amax", include_self=True)

    delta = self.glob_h2(F.silu(self.glob_h1(torch.cat((h_mean, h_max, glob, ratios), dim=-1)))).squeeze(-1)
    gamma = torch.exp(1.5 * torch.tanh(delta))

    launch = 2000.0 * F.softplus(self.launch_h2(F.silu(self.launch_h1(glob)))).squeeze(-1)
    body = m_base * gamma
    cycles = launch + body
    log2_c = torch.log2(cycles.clamp(min=1.0))
    if return_parts:
      return log2_c, eng, launch, body
    return log2_c


def pack_batch(graphs: list[tuple]) -> dict[str, torch.Tensor]:
  xs, rs, ws, g_idxs = [], [], [], []
  e_dsts, e_rels, e_srcs, e_feats = [], [], [], []
  globs = []
  offset = 0
  for gi, (nodes, roles, weights, edges, efeats, glob) in enumerate(graphs):
    n = len(nodes)
    xs.append(torch.from_numpy(nodes))
    rs.append(torch.from_numpy(roles.astype("int64")))
    ws.append(torch.from_numpy(weights))
    g_idxs.append(torch.full((n,), gi, dtype=torch.long))
    if len(edges):
      e = torch.from_numpy(edges.astype("int64"))
      e_dsts.append(e[:, 0] + offset)
      e_rels.append(e[:, 1])
      e_srcs.append(e[:, 2] + offset)
      e_feats.append(torch.from_numpy(efeats))
    globs.append(torch.from_numpy(glob))
    offset += n
  return {
    "x": torch.cat(xs, dim=0),
    "roles": torch.cat(rs, dim=0),
    "weights": torch.cat(ws, dim=0),
    "graph_idx": torch.cat(g_idxs, dim=0),
    "e_dst": torch.cat(e_dsts, dim=0) if e_dsts else torch.zeros(0, dtype=torch.long),
    "e_rel": torch.cat(e_rels, dim=0) if e_rels else torch.zeros(0, dtype=torch.long),
    "e_src": torch.cat(e_srcs, dim=0) if e_srcs else torch.zeros(0, dtype=torch.long),
    "e_feat": torch.cat(e_feats, dim=0) if e_feats else torch.zeros((0, EDGE_DIM), dtype=torch.float32),
    "glob": torch.stack(globs, dim=0),
  }


def save_weights(model: CycleModel, path: str):
  with open(path, "wb") as f:
    f.write(struct.pack("<8sIIIII", MAGIC, NODE_DIM, GLOBAL_DIM, model.hidden, model.depth, model.rel_dim))
    for p in model.parameters():
      p.detach().cpu().numpy().astype("<f4").tofile(f)


def expected_param_count(hidden: int, depth: int, rel_dim: int) -> int:
  dm = DIR_RELS * rel_dim
  total = (NODE_DIM + GLOBAL_DIM) * hidden + hidden + hidden  # in_proj + in_norm
  per_layer = (
    hidden * dm + dm          # msg
    + DIR_RELS * EDGE_DIM     # edge_w
    + (hidden + dm) * hidden + hidden  # upd
    + hidden                  # norm
  )
  total += depth * per_layer
  total += hidden * (hidden // 2) + (hidden // 2) + (hidden // 2) * 8 + 8  # node head
  total += (2 * hidden + GLOBAL_DIM + 8) * hidden + hidden + hidden + 1    # glob head
  total += GLOBAL_DIM * 32 + 32 + 32 + 1                                   # launch head
  return total
