"""Graph feature encoder translating placed `KernelProgram` IR into GNN node, edge, and global tensors for cycle prediction."""
from __future__ import annotations
from math import ceil, log2
import numpy as np
from ..compiler.ir import (
  MATH, PACK, ROLES, TX, UNPACK, Barrier, Base, Gather, Multicast, Region, RemoteRead, Send, Store, op_load_refs,
)
from ..compiler.lower import InstPlan, MatrixPlan, PackPlan, SfpuPlan, Sync, WidenPlan, ZeroAccPlan
from tinygrad.dtype import dtypes
from ..runtime.abi import DATA_BASE

COMM_KINDS = ("DRAM_READ", "DRAM_WRITE", "DRAM_MCAST", "L1_COPY", "L1_MCAST", "SEND", "GATHER", "REMOTE_READ", "BARRIER", "EXCHANGE")
KINDS = COMM_KINDS + ("UNPACK", "FPU", "WIDEN", "ZEROACC", "MAP", "REDUCE", "BCAST", "STACK", "SPLAT", "PACK",
                      "STORE_L1", "STEP", "RANGE", "IF", "ELSE", "END", "SYNC")
NUM_COMM_KINDS, NUM_RELS, NODE_DIM, EDGE_DIM, GLOBAL_DIM, WEIGHT_DIM = len(COMM_KINDS), 4, 157, 2, 21, 4
KIND_IDX = {k: i for i, k in enumerate(KINDS)}
SPACE_IDX = {s: i for i, s in enumerate(("DRAM", "L1", "Dst", "A", "B"))}
REASON_IDX = {r: i for i, r in enumerate(("dataflow", "ring_credit", "Dst", "Dst release", "alias", "branch reuse", "arrive", "release"))}

_INST_GROUPS = {
  "MVMUL": 0, "ELWADD": 1, "ELWSUB": 1, "ELWMUL": 1, "GAPOOL": 1, "GMPOOL": 1,
  "MOVA2D": 1, "MOVB2D": 1, "MOVB2A": 1, "TRNSPSRCB": 1, "ZEROACC": 1, "ZEROSRC": 1,
  "UNPACR": 2, "UNPACR_NOP": 2, "PACR": 3,
}
_BIN_OPS = {
  "add": np.add, "sub": np.subtract, "mul": np.multiply,
  "div": lambda a, b: np.floor_divide(a, np.maximum(b, 1)), "rem": lambda a, b: np.remainder(a, np.maximum(b, 1)),
  "slt": lambda a, b: (a < b).astype(np.int64), "eq": lambda a, b: (a == b).astype(np.int64), "ne": lambda a, b: (a != b).astype(np.int64),
  "sll": np.left_shift, "sra": np.right_shift, "xor": np.bitwise_xor, "and": np.bitwise_and, "or": np.bitwise_or,
}
_DTYPE_IDX = {dtypes.f32: 0, dtypes.tf32: 0, dtypes.bf16: 1, dtypes.f16: 2, dtypes.bfp8: 3, dtypes.bfp4: 4, **{d: 5 for d in dtypes.fp8s}}
_COMM_TYPES = {Multicast: "L1_MCAST", Send: "SEND", Gather: "GATHER", RemoteRead: "REMOTE_READ", Barrier: "BARRIER"}
_DMA_KINDS = {"read": "DRAM_READ", "write": "DRAM_WRITE", "l1_copy": "L1_COPY"}

def scale(x: float) -> float: return log2(1.0 + max(0.0, float(x))) / 8.0

def node_kind(o) -> str:
  match o.kind:
    case "DMA": return "DRAM_MCAST" if isinstance(o.arg, Multicast) else _DMA_KINDS[o.arg]
    case "COMM": return "EXCHANGE" if o.arg == "exchange" else _COMM_TYPES[type(o.arg)]
    case "SCALAR": return "STORE_L1" if isinstance(o.arg, Store) else "STEP"
    case "FPU": return "WIDEN" if isinstance(o.arg, WidenPlan) else "FPU"
    case "SFPU":
      if isinstance(o.arg, ZeroAccPlan): return "ZEROACC"
      for attr, name in (("reduce", "REDUCE"), ("bcast", "BCAST"), ("scalar", "SPLAT")):
        if getattr(o.arg, attr) is not None: return name
      return "STACK" if o.arg.kind in ("stack", "copy") else "MAP"
    case "UNPACK" | "PACK" | "RANGE" | "IF" | "ELSE" | "END" | "SYNC": return o.kind
  raise ValueError(f"unsupported op {o.kind} {o.arg!r}")

def _eval_vec(v, n_cores: int, rows: int, idx_env: dict[int, int], param_env: dict[int, int], memo=None) -> np.ndarray | None:
  if memo is None: memo = {}
  if (vid := id(v)) in memo: return memo[vid]
  op, res = v.op, None
  if op == "const": res = np.full(n_cores, v.arg, dtype=np.int64)
  elif op == "special":
    ids = np.arange(n_cores, dtype=np.int64)
    res = ids if v.arg == "id" else ids // rows if v.arg == "x" else ids % rows
  elif op == "index": res = np.full(n_cores, idx_env[v.arg], dtype=np.int64)
  elif op == "param": res = np.full(n_cores, param_env.get(v.arg[0], (v.vmin + v.vmax) // 2), dtype=np.int64)
  elif op not in ("load_l1", "state", "result"):
    args = [_eval_vec(s, n_cores, rows, idx_env, param_env, memo) for s in v.src]
    if all(a is not None for a in args):
      res = np.clip(*args) if op == "clamp" else np.where(args[0] != 0, args[1], args[2]) if op == "select" else _BIN_OPS[op](args[0], args[1])
  memo[vid] = res
  return res

def _eval_scopes(p, regions: dict[int, Region], param_env: dict[int, int]):
  n_cores, rows, cache = p.cores, p.grid.rows, {(): np.ones(p.cores, dtype=np.float64)}
  def factor_of(r, otherwise: bool, idx_env: dict[int, int]):
    if (arr := _eval_vec(r.bound, n_cores, rows, idx_env, param_env)) is None:
      return 0.5 if r.index is None else float(max(r.bound.vmax, 0))
    if r.index is None: return ((arr == 0) if otherwise else (arr != 0)).astype(np.float64)
    trips = np.maximum(arr, 0).astype(np.float64)
    if r.test is not None and r.test.op == "slt" and r.test.src[0].op in ("index", "state"):
      if (rhs := _eval_vec(r.test.src[1], n_cores, rows, idx_env, param_env)) is not None:
        init = 0
        if r.test.src[0].op == "state" and r.test.src[0].arg[1] < len(r.scalars):
          if (iv := _eval_vec(r.scalars[r.test.src[0].arg[1]], n_cores, rows, idx_env, param_env)) is not None: init = iv
        trips = np.minimum(trips, np.maximum(rhs - init, 0).astype(np.float64))
    return trips
  def compute(scope: tuple[int, ...]) -> np.ndarray:
    if scope in cache: return cache[scope]
    items = [(regions[max(k, ~k)], k < 0) for k in scope]
    if not any(u.op == "index" for u in items[-1][0].bound.walk()):
      cache[scope] = compute(scope[:-1]) * factor_of(*items[-1], {})
      return cache[scope]
    needed = {u.arg for r, _ in items for u in r.bound.walk() if u.op == "index"}
    counts = np.zeros(n_cores, dtype=np.float64)
    def walk(level: int, cur: np.ndarray, idx_env: dict[int, int]):
      if not np.any(cur > 0): return
      if level == len(items): counts.__iadd__(cur); return
      r, otherwise = items[level]
      if r.index is not None and r.opener in needed and (arr := _eval_vec(r.bound, n_cores, rows, idx_env, param_env)) is not None:
        if (vmax := int(arr.max())) <= 0: return
        step = 1.0 if vmax <= 32 else vmax / 32.0
        for s in range(min(vmax, 32)):
          idx_env[r.opener] = s if vmax <= 32 else min(vmax - 1, int(s * step))
          walk(level + 1, cur * ((idx_env[r.opener] < arr).astype(np.float64) * step), idx_env)
        idx_env.pop(r.opener, None)
      else: walk(level + 1, cur * factor_of(r, otherwise, idx_env), idx_env)
    walk(0, np.ones(n_cores, dtype=np.float64), {})
    cache[scope] = counts
    return counts
  return compute

def _bank_max_share(addrs: np.ndarray, size: int) -> float:
  if len(addrs) == 0 or size <= 0: return 0.0
  if size >= 32768 and size % 32768 == 0 and np.all((addrs & 32767) == 0): return 0.125
  n_pg = max(1, (size + 4095) // 4096)
  pages = (addrs[:, None] >> 12) + np.arange(min(n_pg, 8), dtype=np.int64)[None, :]
  banks = np.bincount(((pages ^ (pages >> 5) ^ (pages >> 9)) & 7).ravel(), minlength=8)
  return float(banks.max()) / float(banks.sum()) if banks.sum() > 0 else 0.0

def _inst_features(o, trips_max: float) -> tuple[list[float], int, float]:
  plan = o.arg
  if not isinstance(plan, InstPlan): return [0.0] * 22, 0, 0.0
  if not isinstance(plan, SfpuPlan) or plan.repeat is None: mult, drain, lane_extra, has_repeat = 1, 0, 0, 0.0
  else:
    stride, drain, lane = plan.repeat
    mult, lane_extra, has_repeat = o.dst[0].faces * ceil(max(o.dst[0].rows, 4) / stride), int(lane is not None), 1.0
  bins = [0] * 6
  for w in plan.body:
    if isinstance(w, Base): bins[5] += 1; continue
    op_obj = w.word.op if isinstance(w, TX) else getattr(w, "op", None)
    name = op_obj.name if op_obj is not None else ""
    bins[_INST_GROUPS.get(name, 4 if name.startswith("SFP") else 5)] += 1
  out_x, src_x = (o.dst[0] if o.dst else None), (o.src[0] if o.src else None)
  prior = float(len(plan.setup) + bins[5] * mult) * 1.25 + bins[1] * mult
  if bins[0]: prior += bins[0] * mult * 4.0
  if bins[2]: prior += max(bins[2] * mult * 2.0, (src_x.nbytes if src_x else 0) / 118.15)
  if bins[3]: prior += max(bins[3] * mult * 2.0, (out_x.nbytes if out_x else 0) / 118.15)
  if bins[4]: prior += bins[4] * 1.4 * mult + drain
  issued = (len(plan.body) + lane_extra) * mult + drain
  is_pk, is_sf = isinstance(plan, PackPlan), isinstance(plan, SfpuPlan)
  feats = [*(scale(c * mult) for c in bins[:5]), scale(bins[5] * mult + len(plan.setup)), scale(issued), scale(issued * trips_max),
           float(plan.uses_sfpu), float(plan.inplace), float(plan.fidelity if isinstance(plan, MatrixPlan) else 0) / 4.0,
           float(plan.kind == "transpose"), float(plan.kind == "widen"), float(is_pk and plan.accumulate is not None),
           float(is_pk and bool(plan.relu)), has_repeat, float(is_sf and plan.macro),
           float(is_sf and plan.scalar is not None and plan.scalar.op != "const"),
           float(is_pk and plan.mask is not None), float(is_pk and plan.fill != 0.0),
           float(getattr(plan, "bcast", 0) != 0), float(is_pk and not isinstance(plan.relu, bool) and plan.relu != 0.0)]
  return feats, issued, prior

def _ref_features(refs, placement: dict) -> list[float]:
  if not refs: return [0.0] * 24
  sp, dt = [0.0] * 5, [0.0] * 7
  for x in refs:
    if x.space in SPACE_IDX: sp[SPACE_IDX[x.space]] = 1.0
    dt[_DTYPE_IDX.get(x.dtype, 6)] = 1.0
  depths = [s.depth for x in refs if (s := placement.get(x.id)) is not None]
  slots = [s for x in refs if (s := placement.get(x.id)) is not None]
  return [*sp, *dt, scale(sum(v.nbytes for v in refs)), scale(sum(v.faces for v in refs)),
          max(v.rows for v in refs) / 16.0, scale(max(v.stride for v in refs)), scale(max(v.pitch for v in refs)),
          scale(max(v.row_pitch for v in refs)), float(any(v.row_major for v in refs)), float(any(v.valid is not None for v in refs)),
          scale(min(depths) if depths else 0), scale(max(depths) if depths else 0),
          float(any(s.ring for s in slots)), scale(len(refs))]

def _leader_peers(plan, active_mask: np.ndarray, n_cores: int, rows: int, idx0: dict[int, int], param_env: dict[int, int]):
  ld = _eval_vec(plan.leader, n_cores, rows, idx0, param_env)
  mask = active_mask & (ld != 0) if ld is not None else active_mask
  pr = _eval_vec(plan.peers, n_cores, rows, idx0, param_env)
  peers_arr = pr[mask] if (pr is not None and np.any(mask)) else np.array([plan.peers.vmax], dtype=np.int64)
  return mask, (int(peers_arr.max()) if len(peers_arr) else 0), int(peers_arr.sum())

def _noc_features(o, kind: str, p, active_mask: np.ndarray, param_env: dict[int, int], trips_max: float) -> tuple[list[float], float, float, float]:
  n_cores, rows, cols = p.cores, p.grid.rows, p.grid.cols
  if kind not in COMM_KINDS: return [0.0] * 19, 0.0, 0.0, 0.0
  idx0, idx1 = {k: 0 for k in o.scope if k >= 0}, {k: 1 for k in o.scope if k >= 0}
  if kind in ("DRAM_READ", "DRAM_WRITE", "DRAM_MCAST"):
    is_read, is_mcast = kind != "DRAM_WRITE", kind == "DRAM_MCAST"
    remote, plan = (o.src[0] if is_read else o.dst[0]), o.arg
    noc_id, bytes_call, rows_2d = float(plan.noc if is_mcast else (o.role or 0)), remote.nbytes, (remote.tiles[0] if remote.row_pitch else 1)
    if is_mcast:
      mask, peers_max, peers_sum = _leader_peers(plan, active_mask, n_cores, rows, idx0, param_env)
      delivered = peers_sum * bytes_call
      lc = (np.arange(n_cores, dtype=np.int64) % rows if plan.noc else np.arange(n_cores, dtype=np.int64) // rows)[mask]
      max_per_line = int(np.unique(lc, return_counts=True)[1].max()) if len(lc) else 0
      rx, ry = (_eval_vec(c, n_cores, rows, idx0, param_env) for c in plan.root_xy) if plan.root_xy else (None, None)
      dist_rx = len(np.unique(rx[active_mask])) if (rx is not None and np.any(active_mask)) else 1
      dist_ry = len(np.unique(ry[active_mask])) if (ry is not None and np.any(active_mask)) else 1
    else: mask, peers_max, delivered, max_per_line, dist_rx, dist_ry = active_mask, 0, 0, 0, 0, 0
    num_leaders = int(mask.sum())
    dram_payload, chunk_bytes = num_leaders * bytes_call, bytes_call // rows_2d
    is_64b = float((chunk_bytes % 64 == 0) and (remote.stride % 64 == 0))
    is_pg = float(chunk_bytes > 0 and ((chunk_bytes <= 4096 and 4096 % chunk_bytes == 0) or (chunk_bytes % 4096 == 0)))
    if (off0 := _eval_vec(remote.offset, n_cores, rows, idx0, param_env)) is not None and num_leaders > 0:
      addrs0 = off0[mask] * remote.stride
      uniq_frac, bank_share = float(len(np.unique(addrs0))) / num_leaders, _bank_max_share(addrs0, chunk_bytes)
      crosses = float(np.mean(((addrs0 & 4095) + chunk_bytes) > 4096))
      reused = float(np.mean(off1[mask] == off0[mask])) if (o.scope and (off1 := _eval_vec(remote.offset, n_cores, rows, idx1, param_env)) is not None) else 0.0
    else: uniq_frac, bank_share, reused, crosses = 1.0, 0.125, 0.0, 0.0
    rate = 368.0 if is_read else 360.0
    n_pages = max(1, (bytes_call + 4095) // 4096)
    base_loc = (max(65.0 * rows_2d, bytes_call / 62.0) if rows_2d > 1
                else max(105.0 if n_pages == 1 else 65.0 * n_pages, bytes_call / 62.0))
    if trips_max <= 1.0: base_loc += 400.0 if is_read else 300.0
    p_local = (base_loc + (bytes_call / 63.0 if is_mcast else 0.0)) * (1.3 if not is_64b and is_read else 1.0)
    p_chip = max(dram_payload / rate, (dram_payload * bank_share) / 46.0, (max_per_line * bytes_call) / 63.0 if is_mcast else 0.0)
    return ([float(is_read), float(not is_read), float(is_mcast), noc_id, scale(bytes_call), scale(dram_payload), scale(delivered),
             scale(num_leaders), scale(peers_max), uniq_frac, bank_share, reused, scale(max_per_line), scale(dist_rx), scale(dist_ry),
             scale(rows_2d), is_64b, is_pg, crosses], p_local, p_chip if noc_id < 0.5 else 0.0, p_chip if noc_id >= 0.5 else 0.0)

  plan, bytes_call = o.arg, (o.src[0].nbytes if o.src and kind != "BARRIER" else 0)
  uniq_frac, max_per_line, n_act = 0.0, 0, int(active_mask.sum())
  if kind == "L1_MCAST":
    mask, peers_max, peers_sum = _leader_peers(plan, active_mask, n_cores, rows, idx0, param_env)
    num_senders, delivered, noc_id = int(mask.sum()), peers_sum * bytes_call, float(plan.noc)
    p_local, p_noc0, p_noc1 = 160.0 + bytes_call / 63.0, (bytes_call / 63.0 if noc_id < 0.5 else 0.0), (bytes_call / 63.0 if noc_id >= 0.5 else 0.0)
  elif kind == "L1_COPY":
    num_senders, peers_max, delivered, noc_id = n_act, 1, n_act * bytes_call, 1.0
    p_local, p_noc0, p_noc1 = 64.0 + bytes_call / 63.0, 0.0, bytes_call / 63.0
  elif kind == "REMOTE_READ":
    num_senders, peers_max, delivered, noc_id = n_act, 1, n_act * bytes_call, 0.0
    if (pr := _eval_vec(plan.peer, n_cores, rows, idx0, param_env)) is not None and num_senders > 0:
      uniq, cnts = np.unique(pr[active_mask], return_counts=True)
      uniq_frac, max_per_line = float(len(uniq)) / num_senders, int(cnts.max())
    else: uniq_frac, max_per_line = 1.0, 1
    p_local, p_noc0, p_noc1 = 160.0 + max_per_line * bytes_call / 61.0, max_per_line * bytes_call / 61.0, 0.0
  elif kind == "BARRIER":
    mask, peers_max, _ = _leader_peers(plan, active_mask, n_cores, rows, idx0, param_env)
    num_senders, delivered, noc_id, p_local, p_noc0, p_noc1 = int(mask.sum()), 0, 1.0, 120.0 + 4.0 * peers_max, 0.0, 4.0 * peers_max
  elif kind == "EXCHANGE":
    num_senders, peers_max, delivered, noc_id = n_act, 1, n_act * bytes_call, 1.0
    p_local, p_noc0, p_noc1 = 10000.0 + delivered / 60.0, 0.0, delivered / 60.0
  else:
    ev = _eval_vec(plan.send_pred if isinstance(plan, Send) else plan.pred, n_cores, rows, idx0, param_env)
    mask = active_mask & (ev != 0) if ev is not None else active_mask
    num_senders = int(mask.sum())
    peers_max, delivered, noc_id = (plan.count if isinstance(plan, Gather) else 1), num_senders * bytes_call, 1.0
    hops = 1
    if isinstance(plan, Send) and num_senders > 0:
      tx, ty = _eval_vec(plan.peer_xy[0], n_cores, rows, idx0, param_env), _eval_vec(plan.peer_xy[1], n_cores, rows, idx0, param_env)
      if tx is not None and ty is not None:
        ids = np.arange(n_cores, dtype=np.int64)[mask]
        sx, sy = ids // rows, ids % rows
        dx, dy = (sx - tx[mask]) % cols, (sy - ty[mask]) % rows
        hops = max(1, int((dx + dy).max()))
        max_per_line = hops
    p_local, p_noc0, p_noc1 = 180.0 + max(peers_max, hops) * bytes_call / 63.0, 0.0, max(peers_max, hops) * bytes_call / 63.0
  return [float(kind == "REMOTE_READ"), float(kind == "L1_COPY"), float(kind == "L1_MCAST"), noc_id, scale(bytes_call), 0.0,
          scale(delivered), scale(num_senders), scale(peers_max), uniq_frac, 0.0, 0.0, scale(max_per_line), 0.0,
          0.0, 1.0, float(bytes_call % 64 == 0), 0.0, 0.0], p_local, p_noc0, p_noc1

def encode(p, *, params: dict[str, int] | None = None):
  """Encode a placed P150 `KernelProgram` `p` into `(nodes, node_roles, node_weights, edges, efeats, globals_vec)`."""
  if p.placement is None: p = (p.trace or p).lower(to="place")
  if p.grid.banks != 8 or p.grid.workers != 140: raise ValueError("P150 only")
  if not (ops := p.ops): raise ValueError("empty graph")
  param_env = {slot: int(params[name]) for slot, (name, _, _) in enumerate(p.params) if params and name in params}
  scope_eval = _eval_scopes(p, {o.id: o.arg for o in ops if o.kind in ("RANGE", "IF") and isinstance(o.arg, Region)}, param_env)
  n = len(ops)
  nodes, node_roles, node_weights = np.zeros((n, NODE_DIM), np.float32), np.full(n, -1, np.int32), np.zeros((n, WEIGHT_DIM), np.float32)
  op_to_idx, loop_vmax = {o.id: i for i, o in enumerate(ops)}, {o.id: o.arg.bound.vmax for o in ops if o.kind == "RANGE"}
  total_dram_read = total_dram_write = ex_rounds = ex_bytes_total = has_l1_scalar = 0.0
  total_issued, prior_eng, num_syncs, has_trisc = [0.0, 0.0, 0.0], [0.0] * 8, 0, False
  op_counts = [scope_eval(o.scope) for o in ops]
  for i, o in enumerate(ops):
    kind, cnt = node_kind(o), op_counts[i]
    trips_max, trips_mean, active_mask = float(cnt.max()), float(cnt.mean()), cnt > 0
    if o.kind == "SYNC": node_roles[i] = o.arg.dst; num_syncs += 1
    elif o.role is not None: node_roles[i] = o.role
    if o.role in (UNPACK, MATH, PACK): has_trisc = True
    inst_feats, issued, prior_inst = _inst_features(o, trips_max)
    if issued > 0 and o.role in (UNPACK, MATH, PACK): total_issued[o.role - UNPACK] += issued * trips_max
    noc_feats, prior_noc_loc, prior_noc0, prior_noc1 = _noc_features(o, kind, p, active_mask, param_env, trips_max)
    scalar_prior = 16.0 if kind == "STORE_L1" else (2.0 * max(1, len(o.arg.values)) if kind == "STEP" else 0.0)
    sync_prior = (4.0 if min(o.arg.src, o.arg.dst) >= UNPACK else 25.0) if o.kind == "SYNC" else 0.0
    prior_loc = prior_inst + prior_noc_loc + scalar_prior + sync_prior
    p_loc_tot, p_noc0_tot, p_noc1_tot = prior_loc * trips_max, prior_noc0 * trips_mean, prior_noc1 * trips_mean
    node_weights[i] = (trips_max, p_loc_tot, p_noc0_tot, p_noc1_tot)
    if node_roles[i] >= 0: prior_eng[node_roles[i]] += p_loc_tot
    prior_eng[5] += p_noc0_tot; prior_eng[6] += p_noc1_tot
    if kind in ("DRAM_READ", "DRAM_WRITE", "DRAM_MCAST"): prior_eng[7] += p_noc0_tot + p_noc1_tot
    if kind == "EXCHANGE": ex_rounds += trips_max; ex_bytes_total += o.src[0].nbytes * trips_mean * p.cores
    if not has_l1_scalar and op_load_refs(o): has_l1_scalar = 1.0
    if o.dma:
      is_read = o.src[0].space == "DRAM"
      remote = o.src[0] if is_read else o.dst[0]
      dram_bytes = remote.nbytes * trips_mean * p.cores / ((1.0 + max(o.arg.peers.vmax, 0)) if isinstance(o.arg, Multicast) else 1.0)
      if is_read: total_dram_read += dram_bytes
      else: total_dram_write += dram_bytes
    kind_oh, role_oh, sync_feats = [0.0] * len(KINDS), [0.0] * len(ROLES), [0.0] * 20
    kind_oh[KIND_IDX[kind]] = 1.0
    if o.role is not None: role_oh[o.role] = 1.0
    is_rng = o.kind == "RANGE" and isinstance(o.arg, Region)
    own_vmax, own_vmin = (float(o.arg.bound.vmax), float(o.arg.bound.vmin)) if is_rng else (0.0, 0.0)
    if o.kind == "SYNC" and isinstance(o.arg, Sync):
      s = o.arg
      sync_feats[s.src] = sync_feats[5 + s.dst] = 1.0
      if s.reason in REASON_IDX: sync_feats[10 + REASON_IDX[s.reason]] = 1.0
      sync_feats[18:20] = [scale(s.credits), float(s.credits == 0)]
    nodes[i] = [*kind_oh, *role_oh, scale(trips_max), scale(trips_mean), float(active_mask.mean()), scale(trips_mean * p.cores),
                i / n, scale(len(o.scope)), scale(own_vmax), scale(own_vmin), float(is_rng and own_vmin < own_vmax),
                float(is_rng and o.arg.test is not None), scale(len(o.dst)), *inst_feats,
                *_ref_features(o.dst, p.placement), *_ref_features(o.src, p.placement), *noc_feats, *sync_feats,
                scale(prior_loc), scale(prior_noc0), scale(prior_noc1), scale(p_loc_tot), scale(p_noc0_tot + p_noc1_tot)]
  edges, efeats = [], []
  def add_edge(dst: int, rel: int, src: int, f0: float = 0.0, f1: float = 0.0):
    if dst != src: edges.append((dst, rel, src)); efeats.append((f0, f1))
  producers, last_role, first_in_loop, last_in_loop, pending_sync = {}, {}, {}, {}, {}
  for i, o in enumerate(ops):
    if o.scope and (hdr_id := max(o.scope[-1], ~o.scope[-1])) in op_to_idx:
      hdr_idx = op_to_idx[hdr_id]
      add_edge(i, 3, hdr_idx, float(ops[hdr_idx].kind == "RANGE"), float((op_counts[i] > 0).mean()))
    if o.kind == "SYNC":
      s, f0, f1 = o.arg, scale(o.arg.credits), float(o.arg.credits == 0)
      src_idx = last_role.get(s.src)
      if src_idx is not None: add_edge(i, 2, src_idx, f0, f1)
      if i + 1 < n and ops[i + 1].kind == "END" and ops[i + 1].arg.opener in o.scope and (dst_idx := first_in_loop.get((ops[i + 1].arg.opener, s.dst))) is not None:
        add_edge(dst_idx, 2, i, f0, 1.0)
        if src_idx is not None: add_edge(dst_idx, 2, src_idx, f0, 1.0)
      else: pending_sync.setdefault(s.dst, []).append((i, src_idx, f0))
      continue
    if o.kind == "END" and o.arg.opener in loop_vmax:
      lid, ltrips = o.arg.opener, scale(loop_vmax[o.arg.opener])
      for r in range(len(ROLES)):
        if (f_idx := first_in_loop.get((lid, r))) is not None and (l_idx := last_in_loop.get((lid, r))) is not None:
          add_edge(f_idx, 1, l_idx, 1.0, ltrips)
    seen_prod = set()
    for x in (*o.src, *op_load_refs(o)):
      if (j := producers.get(x.id)) is not None and j not in seen_prod:
        seen_prod.add(j); slot = p.placement.get(x.id)
        add_edge(i, 0, j, scale(slot.depth if slot else 0), float(bool(slot and slot.depth == 1)))
    for x in o.dst: producers[x.id] = i
    if o.role is not None:
      for si, src_idx, f0 in pending_sync.pop(o.role, ()):
        add_edge(i, 2, si, f0, 0.0)
        if src_idx is not None: add_edge(i, 2, src_idx, f0, 0.0)
      if o.role in last_role: add_edge(i, 1, last_role[o.role])
      last_role[o.role] = i
      for k in o.scope:
        if k in loop_vmax: first_in_loop.setdefault((k, o.role), i); last_in_loop[k, o.role] = i
  l1_end = max((s.end for s in p.placement.values() if s.output is None and s.at >= DATA_BASE), default=DATA_BASE)
  globals_vec = np.array([
    scale(p.cores), p.cores / p.grid.workers, scale(n), scale(total_dram_read), scale(total_dram_write),
    scale(l1_end - DATA_BASE), scale(num_syncs), scale(total_issued[0]), scale(total_issued[1]), scale(total_issued[2]),
    float(ex_rounds > 0), scale(ex_rounds), scale(ex_bytes_total), has_l1_scalar,
    scale(max(prior_eng[2:5])), scale(prior_eng[5]), scale(prior_eng[6]), scale(max(prior_eng)), float(not has_trisc),
    float(total_dram_read > total_dram_write), scale(prior_eng[7]),
  ], dtype=np.float32)
  return nodes, node_roles, node_weights, np.array(edges, dtype=np.int32).reshape(-1, 3), np.array(efeats, dtype=np.float32).reshape(-1, EDGE_DIM), globals_vec
