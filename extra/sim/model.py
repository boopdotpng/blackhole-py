from __future__ import annotations

import struct
import torch
from torch import nn
import torch.nn.functional as F

try:
  from tinybh.sim.graph import EDGE_DIM, GLOBAL_DIM, NODE_DIM, NUM_COMM_KINDS, NUM_RELS
  from tinybh.sim.predict import MAGIC
except ImportError:
  NODE_DIM, EDGE_DIM, GLOBAL_DIM, NUM_COMM_KINDS, NUM_RELS, MAGIC = 157, 2, 21, 10, 4, b"BHGRAPH8"

DIR_RELS = 2 * NUM_RELS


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
    self.edge_w = nn.Parameter(torch.zeros(DIR_RELS, EDGE_DIM))
    self.msg = nn.Linear(hidden, DIR_RELS * rel_dim)
    self.upd = nn.Linear(hidden + DIR_RELS * rel_dim, hidden)
    self.norm = RMSNorm(hidden)
    self.rel_dim = rel_dim

  def forward(self, h: torch.Tensor, e_dst: torch.Tensor, e_rel: torch.Tensor, e_src: torch.Tensor, e_feat: torch.Tensor) -> torch.Tensor:
    v, rdim = h.shape[0], self.rel_dim
    m = self.msg(h).view(v, DIR_RELS, rdim)
    agg, deg = h.new_zeros((v, DIR_RELS, rdim)), h.new_zeros((v, DIR_RELS))
    if e_dst.numel() > 0:
      for d, (u, dst_i) in enumerate(((e_src, e_dst), (e_dst, e_src))):
        r = e_rel + d * NUM_RELS
        g = 1.0 + (self.edge_w[r] * e_feat).sum(dim=-1, keepdim=True)
        flat = dst_i * DIR_RELS + r
        agg.view(v * DIR_RELS, rdim).index_add_(0, flat, m[u, r] * g)
        deg.view(v * DIR_RELS).index_add_(0, flat, h.new_ones(flat.shape))
    inv_sqrt = torch.where(deg > 0, deg.clamp(min=1.0).rsqrt(), torch.zeros_like(deg))
    agg = (agg * inv_sqrt.unsqueeze(-1)).view(v, DIR_RELS * rdim)
    return h + F.silu(self.norm(self.upd(torch.cat((h, agg), dim=-1))))


class CycleModel(nn.Module):
  def __init__(self, hidden: int = 64, depth: int = 4, rel_dim: int | None = None):
    super().__init__()
    rel_dim = max(8, hidden // 4) if rel_dim is None else rel_dim
    self.hidden, self.depth, self.rel_dim = hidden, depth, rel_dim
    self.in_proj = nn.Linear(NODE_DIM + GLOBAL_DIM, hidden)
    self.in_norm = RMSNorm(hidden)
    self.layers = nn.ModuleList(BiMPNNLayer(hidden, rel_dim) for _ in range(depth))
    self.node_h1 = nn.Linear(hidden, hidden // 2)
    self.node_h2 = nn.Linear(hidden // 2, 4)
    self.glob_h1 = nn.Linear(2 * hidden + GLOBAL_DIM + 9, hidden)
    self.glob_h2 = nn.Linear(hidden, 2)
    nn.init.zeros_(self.glob_h2.weight)
    nn.init.zeros_(self.glob_h2.bias)

  def forward(self, batch: dict[str, torch.Tensor], *, return_parts: bool = False):
    x, roles, weights, g_idx = batch["x"], batch["roles"], batch["weights"], batch["graph_idx"]
    e_dst, e_rel, e_src, e_feat, glob = batch["e_dst"], batch["e_rel"], batch["e_src"], batch["e_feat"], batch["glob"]
    b = glob.shape[0]
    h = F.silu(self.in_norm(self.in_proj(torch.cat((x, glob[g_idx]), dim=-1))))
    for layer in self.layers: h = layer(h, e_dst, e_rel, e_src, e_feat)
    z = self.node_h2(F.silu(self.node_h1(h))).float()
    wl, pl, p0, p1 = weights[:, 0].float(), weights[:, 1].float(), weights[:, 2].float(), weights[:, 3].float()
    is_comm = (x[:, :NUM_COMM_KINDS].sum(dim=-1) > 0.5).float()
    is_dram = (x[:, :3].sum(dim=-1) > 0.5).float()
    c_role = pl * torch.exp(3.5 * torch.tanh(z[:, 0] * 0.35))
    c_noc0 = p0 * torch.exp(3.5 * torch.tanh(z[:, 1] * 0.35))
    c_noc1 = p1 * torch.exp(3.5 * torch.tanh(z[:, 2] * 0.35))
    c_stall = F.softplus(z[:, 3]) * wl
    eng = z.new_zeros((b, 9))
    has_role = roles >= 0
    if has_role.any():
      eng.view(b * 9).index_add_(0, g_idx[has_role] * 9 + roles[has_role], c_role[has_role])
    eng[:, 5].index_add_(0, g_idx, c_noc0 * is_comm)
    eng[:, 6].index_add_(0, g_idx, c_noc1 * is_comm)
    eng[:, 7].index_add_(0, g_idx, (c_noc0 + c_noc1) * is_dram)
    eng[:, 8].index_add_(0, g_idx, c_stall)
    m_base = eng[:, :8].amax(dim=-1) + eng[:, 8] + 1e-3
    ratios = eng / (eng.sum(dim=-1, keepdim=True) + 1e-3)
    hf = h.float()
    counts = hf.new_zeros((b, 1))
    counts.index_add_(0, g_idx, hf.new_ones((hf.shape[0], 1)))
    h_mean = hf.new_zeros((b, self.hidden))
    h_mean.index_add_(0, g_idx, hf)
    h_mean = h_mean / counts.clamp(min=1.0)
    h_max = hf.new_full((b, self.hidden), -1e9)
    h_max.index_reduce_(0, g_idx, hf, reduce="amax", include_self=True)
    out = self.glob_h2(F.silu(self.glob_h1(torch.cat((h_mean, h_max, glob.float(), ratios), dim=-1).to(h.dtype)))).float()
    delta, l_raw = out[:, 0], out[:, 1]
    launch = 2000.0 * F.softplus(l_raw)
    body = m_base * torch.exp(1.5 * torch.tanh(delta))
    log2_c = torch.log2((launch + body).clamp(min=1.0))
    return (log2_c, eng, launch, body) if return_parts else log2_c


def pack_batch(graphs: list[tuple]) -> dict[str, torch.Tensor]:
  xs, rs, ws, g_idxs, e_dsts, e_rels, e_srcs, e_feats, globs = [], [], [], [], [], [], [], [], []
  offset = 0
  for gi, (nodes, roles, weights, edges, efeats, glob) in enumerate(graphs):
    n = len(nodes)
    xs.append(torch.from_numpy(nodes)); rs.append(torch.from_numpy(roles.astype("int64")))
    ws.append(torch.from_numpy(weights)); g_idxs.append(torch.full((n,), gi, dtype=torch.long))
    if len(edges):
      e = torch.from_numpy(edges.astype("int64"))
      e_dsts.append(e[:, 0] + offset); e_rels.append(e[:, 1]); e_srcs.append(e[:, 2] + offset)
      e_feats.append(torch.from_numpy(efeats))
    globs.append(torch.from_numpy(glob)); offset += n
  return {
    "x": torch.cat(xs, dim=0), "roles": torch.cat(rs, dim=0), "weights": torch.cat(ws, dim=0), "graph_idx": torch.cat(g_idxs, dim=0),
    "e_dst": torch.cat(e_dsts, dim=0) if e_dsts else torch.zeros(0, dtype=torch.long),
    "e_rel": torch.cat(e_rels, dim=0) if e_rels else torch.zeros(0, dtype=torch.long),
    "e_src": torch.cat(e_srcs, dim=0) if e_srcs else torch.zeros(0, dtype=torch.long),
    "e_feat": torch.cat(e_feats, dim=0) if e_feats else torch.zeros((0, EDGE_DIM), dtype=torch.float32),
    "glob": torch.stack(globs, dim=0),
  }


def save_weights(model: CycleModel, path: str):
  with open(path, "wb") as f:
    f.write(struct.pack("<8sIIIII", MAGIC, NODE_DIM, GLOBAL_DIM, model.hidden, model.depth, model.rel_dim))
    for p in model.parameters(): p.detach().cpu().numpy().astype("<f4").tofile(f)


def expected_param_count(hidden: int, depth: int, rel_dim: int) -> int:
  dm = DIR_RELS * rel_dim
  return ((NODE_DIM + GLOBAL_DIM) * hidden + 2 * hidden +
          depth * (hidden * dm + dm + DIR_RELS * EDGE_DIM + (hidden + dm) * hidden + 2 * hidden) +
          hidden * (hidden // 2) + (hidden // 2) + (hidden // 2) * 4 + 4 +
          (2 * hidden + GLOBAL_DIM + 9) * hidden + 3 * hidden + 2)
