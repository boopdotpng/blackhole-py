from __future__ import annotations
from dataclasses import replace
from itertools import count
from math import ceil, log2
import numpy as np
from ..compiler.ir import MATH, PACK, ROLES, TX, UNPACK, Base, Gather, Multicast, Send, load_refs, op_load_refs
from ..compiler.lower import InstPlan, MatrixPlan, PackPlan, SfpuPlan, WidenPlan, _sem_bound
from ..dtype import dtypes
from ..runtime.abi import DATA_BASE

KINDS = ("COPY", "MOVE", "FPU", "PACK", "MAP", "STACK", "REDUCE", "BCAST", "BCAST_L1", "SEND", "GATHER", "EXCHANGE", "SYNC", "RANGE", "IF", "ELSE", "END", "YIELD")
KIND_IDX = {k: i for i, k in enumerate(KINDS)}
SPACE_IDX = {s: i for i, s in enumerate(("DRAM", "L1", "Dst", "A", "B"))}
REASON_IDX = {r: i for i, r in enumerate(("dataflow", "ring_credit", "Dst", "Dst release", "alias", "branch reuse"))}
NUM_RELS, NODE_DIM, EDGE_DIM, GLOBAL_DIM, WEIGHT_DIM = 5, 152, 2, 24, 5

_INST_GROUPS = {
  "MVMUL": 0, "ELWADD": 1, "ELWSUB": 1, "ELWMUL": 1, "GAPOOL": 1, "GMPOOL": 1,
  "MOVA2D": 2, "MOVB2D": 2, "MOVD2A": 2, "MOVD2B": 2, "MOVB2A": 2, "TRNSPSRCB": 2,
  "ZEROACC": 3, "ZEROSRC": 3, "UNPACR": 4, "UNPACR_NOP": 4, "PACR": 5,
  "SFPLOAD": 6, "SFPSTORE": 6, "SFPLOADI": 6,
  "SFPMAD": 7, "SFPADD": 7, "SFPMUL": 7, "SFPMULI": 7, "SFPADDI": 7,
  "SFPNOP": 8, "SFPLOADMACRO": 9, "SFPTRANSP": 10,
  "SFPARECIP": 11, "SFPLUT": 11, "SFPLUTFP32": 11, "SFPSHFT2": 11, "SFP_STOCH_RND": 11, "SFPMUL24": 11, "SFPDIVP2": 11,
}
_BIN_OPS = {
  "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
  "div": lambda a, b: np.floor_divide(a, np.maximum(b, 1)), "rem": lambda a, b: np.remainder(a, np.maximum(b, 1)),
  "slt": lambda a, b: (a < b).astype(np.int64), "eq": lambda a, b: (a == b).astype(np.int64), "ne": lambda a, b: (a != b).astype(np.int64),
  "sll": np.left_shift, "sra": np.right_shift, "xor": np.bitwise_xor, "and": np.bitwise_and, "or": np.bitwise_or,
}
_DTYPE_IDX = {dtypes.f32: 0, dtypes.tf32: 0, dtypes.bf16: 1, dtypes.f16: 2, dtypes.bfp8: 3, dtypes.bfp4: 4, **{d: 5 for d in dtypes.fp8s}}

def scale(x: float) -> float: return log2(1.0 + max(0.0, float(x))) / 8.0
def _dtype_idx(dt) -> int: return _DTYPE_IDX.get(dt, 6)

def model_ops(p) -> list:
  ids, loops, elses, out = count(min(o.id for o in p.ops) - 1, -1), set(), set(), []
  for o in p.ops:
    if o.kind == "RANGE": loops.add(o.id)
    if o.kind == "ELSE" or (o.kind == "END" and (o.src or o.arg.opener in elses)):
      opener = o.arg.opener
      out.append(replace(o, id=next(ids), kind="YIELD", scope=o.scope + (opener if o.kind == "ELSE" or opener in loops else ~opener,)))
      if o.kind == "ELSE": elses.add(opener)
      o = replace(o, src=())
    out.append(o)
  return out

def node_kind(o) -> str:
  match o.kind:
    case "UNPACK": return "MOVE"
    case "FPU" if isinstance(o.arg, WidenPlan): return "MOVE"
    case "SFPU":
      name = o.arg.kind
      return "STACK" if name == "stack" else "BCAST" if name.startswith("broadcast") else "REDUCE" if name[:4] in ("row_", "col_") or name.endswith("_all") else "MAP"
    case "COPY" if not o.dma: return {Multicast: "BCAST_L1", Send: "SEND", Gather: "GATHER"}.get(type(o.arg), "EXCHANGE")
  return o.kind

def _indices(v, out: set[int]):
  if v.op == "index": out.add(v.arg)
  for s in v.src: _indices(s, out)

def _eval_vec(v, n_cores: int, rows: int, idx_env: dict[int, int], param_env: dict[int, int], memo: dict[int, object] | None = None):
  if memo is None: memo = {}
  if (vid := id(v)) in memo: return memo[vid]
  op = v.op
  if op == "const": res = np.full(n_cores, v.arg, dtype=np.int64)
  elif op == "special":
    ids = np.arange(n_cores, dtype=np.int64)
    res = ids if v.arg == "id" else ids // rows if v.arg == "x" else ids % rows
  elif op == "index": res = np.full(n_cores, idx_env[v.arg], dtype=np.int64)
  elif op == "param": res = np.full(n_cores, param_env.get(v.arg[0], (v.vmin + v.vmax) // 2), dtype=np.int64)
  elif op == "load_l1": res = None
  else:
    args = [_eval_vec(s, n_cores, rows, idx_env, param_env, memo) for s in v.src]
    if any(a is None for a in args): res = None
    elif op == "clamp": res = np.clip(args[0], args[1], args[2])
    elif op == "select": res = np.where(args[0] != 0, args[1], args[2])
    else: res = _BIN_OPS[op](args[0], args[1])
  memo[vid] = res
  return res

def _eval_scopes(p, regions: dict[int, object], param_env: dict[int, int]):
  n_cores, rows = p.cores, p.grid.rows
  cache: dict[tuple[int, ...], np.ndarray] = {(): np.ones(n_cores, dtype=np.float64)}
  def factor_of(r, otherwise: bool, idx_env: dict[int, int]):
    if load_refs(r.bound): return 0.5 if r.index is None else float(max(r.bound.vmax, 0))
    arr = _eval_vec(r.bound, n_cores, rows, idx_env, param_env)
    return ((arr == 0) if otherwise else (arr != 0)).astype(np.float64) if r.index is None else np.maximum(arr, 0).astype(np.float64)
  def compute(scope: tuple[int, ...]) -> np.ndarray:
    if scope in cache: return cache[scope]
    items = [(regions[max(k, ~k)], k < 0) for k in scope]
    last_idx: set[int] = set()
    _indices(items[-1][0].bound, last_idx)
    if not last_idx:
      cache[scope] = compute(scope[:-1]) * factor_of(*items[-1], {})
      return cache[scope]
    needed: set[int] = set()
    for r, _ in items: _indices(r.bound, needed)
    counts = np.zeros(n_cores, dtype=np.float64)
    def walk(level: int, cur: np.ndarray, idx_env: dict[int, int]):
      if not np.any(cur > 0): return
      if level == len(items): counts.__iadd__(cur); return
      r, otherwise = items[level]
      if not load_refs(r.bound) and r.index is not None and r.opener in needed:
        arr = _eval_vec(r.bound, n_cores, rows, idx_env, param_env)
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
  banks = np.zeros(8, dtype=np.int64)
  if size <= 32768:
    off, rem = 0, size
    while rem > 0:
      cur = addrs + off
      page, step = cur >> 12, np.minimum(rem, 4096 - (cur & 4095))
      np.add.at(banks, (page ^ (page >> 5) ^ (page >> 9)) & 7, step)
      min_s = int(step.min())
      if min_s == rem: break
      if not np.all(step == min_s):
        banks.fill(0)
        uniq, cnts = np.unique(addrs & 0xFFFFFFFF, return_counts=True)
        for cur_a, cnt in zip(uniq.tolist(), cnts.tolist()):
          r_sz = size
          while r_sz > 0:
            if (cur_a & 32767) == 0 and r_sz >= 32768:
              q, r_sz = divmod(r_sz, 32768)
              banks += q * 4096 * cnt; cur_a += q * 32768
            else:
              pg, p_off = divmod(cur_a, 4096)
              n = min(r_sz, 4096 - p_off)
              banks[(pg ^ (pg >> 5) ^ (pg >> 9)) & 7] += n * cnt; cur_a += n; r_sz -= n
        break
      off += min_s; rem -= min_s
  else:
    banks += (size // 32768) * 4096 * len(addrs)
    if (rem := size % 32768) > 0:
      page = (addrs + (size - rem)) >> 12
      np.add.at(banks, (page ^ (page >> 5) ^ (page >> 9)) & 7, rem)
  return float(banks.max()) / total if (total := int(banks.sum())) > 0 else 0.0

def _inst_features(o, trips_max: float) -> tuple[list[float], int, float]:
  plan = o.arg
  if not isinstance(plan, InstPlan): return [0.0] * 24, 0, 0.0
  if not isinstance(plan, SfpuPlan) or plan.repeat is None: mult, drain, lane_extra, has_repeat = 1, 0, 0, 0.0
  else:
    stride, drain, lane = plan.repeat
    mult, lane_extra, has_repeat = o.dst[0].faces * ceil(max(o.dst[0].rows, 4) / stride), int(lane is not None), 1.0
  bins = [0] * 14
  for w in plan.body:
    if isinstance(w, Base): bins[13] += 1; continue
    op_obj = w.word.op if isinstance(w, TX) else getattr(w, "op", None)
    name = op_obj.name if op_obj is not None else ""
    bins[_INST_GROUPS[name] if name in _INST_GROUPS else (12 if name.startswith("SFP") else 13)] += 1
  out_x, src_x = (o.dst[0] if o.dst else None), (o.src[0] if o.src else None)
  prior = float(len(plan.setup) + bins[13] * mult) * 1.25 + (bins[1] + bins[3] + bins[2] * 1.5) * mult
  if bins[0]: prior += bins[0] * mult * max(1.0, 6.0 / max(1, (out_x.faces * max(1, out_x.rows // 8)) if out_x else 1))
  if bins[4]: prior += max(bins[4] * mult * 2.0, (src_x.nbytes if src_x else 0) / 128.0)
  if bins[5]: prior += max(bins[5] * mult * 2.0, (out_x.nbytes if out_x else 0) / 64.0)
  if (sfp_ops := sum(bins[6:13])): prior += (sfp_ops * 1.2 + bins[7] * 0.4 + bins[11] * 1.0) * mult + drain
  issued = (len(plan.body) + lane_extra) * mult + drain
  feats = [*(scale(c * mult) for c in bins[:13]), scale(bins[13] * mult + len(plan.setup)), scale(issued), scale(issued * trips_max),
           float(plan.uses_sfpu), float(plan.inplace), float(plan.fidelity if isinstance(plan, MatrixPlan) else 0) / 4.0,
           float(plan.kind == "transpose"), float(plan.kind == "widen"), float(isinstance(plan, PackPlan) and plan.accumulate is not None),
           float(isinstance(plan, PackPlan) and plan.relu), has_repeat]
  return feats, issued, prior

def _ref_features(refs, placement: dict, *, is_src: bool) -> list[float]:
  if not refs: return [0.0] * (25 if is_src else 24)
  sp, dt = [0.0] * 5, [0.0] * 7
  if not is_src:
    x, slot = refs[0], placement.get(refs[0].id)
    if x.space in SPACE_IDX: sp[SPACE_IDX[x.space]] = 1.0
    dt[_dtype_idx(x.dtype)] = 1.0
    return [*sp, *dt, scale(sum(v.nbytes for v in refs)), scale(sum(v.faces for v in refs)), x.rows / 16.0, scale(x.stride),
            scale(x.pitch), scale(x.row_pitch), float(x.row_major), float(x.valid is not None), scale(slot.size if slot else 0),
            scale(slot.depth if slot else 0), float(bool(slot and slot.ring)), float(bool(slot and slot.depth == 1))]
  depths, any_ring, any_d1 = [], False, False
  for x in refs:
    if x.space in SPACE_IDX: sp[SPACE_IDX[x.space]] = 1.0
    dt[_dtype_idx(x.dtype)] = 1.0
    if (slot := placement.get(x.id)) is not None: depths.append(slot.depth); any_ring |= bool(slot.ring); any_d1 |= slot.depth == 1
  return [*sp, *dt, scale(sum(v.nbytes for v in refs)), scale(max(v.faces for v in refs)), max(v.rows for v in refs) / 16.0,
          scale(max(v.stride for v in refs)), scale(max(v.pitch for v in refs)), scale(max(v.row_pitch for v in refs)),
          float(any(v.row_major for v in refs)), float(any(v.valid is not None for v in refs)),
          scale(min(depths) if depths else 0), scale(max(depths) if depths else 0), float(any_ring), float(any_d1), scale(len(refs))]

def _noc_features(o, p, active_mask: np.ndarray, param_env: dict[int, int]) -> tuple[list[float], float, float, float]:
  n_cores, rows, kind = p.cores, p.grid.rows, node_kind(o)
  if kind not in ("COPY", "BCAST_L1", "SEND", "GATHER", "EXCHANGE"): return [0.0] * 19, 0.0, 0.0, 0.0
  idx0, idx1 = {k: 0 for k in o.scope if k >= 0}, {k: 1 for k in o.scope if k >= 0}
  if kind == "COPY":
    is_read = o.src[0].space == "DRAM"
    remote, plan = (o.src[0] if is_read else o.dst[0]), o.arg
    is_mcast = isinstance(plan, Multicast)
    noc_id, bytes_call, rows_2d = float(plan.noc if is_mcast else (o.role or 0)), remote.nbytes, (remote.shape[0] if remote.row_pitch else 1)
    if is_mcast:
      ld = _eval_vec(plan.leader, n_cores, rows, idx0, param_env)
      mask = active_mask & (ld != 0) if ld is not None else active_mask
      pr = _eval_vec(plan.peers, n_cores, rows, idx0, param_env)
      peers_arr = pr[mask] if (pr is not None and np.any(mask)) else np.array([plan.peers.vmax], dtype=np.int64)
      peers_max, delivered = (int(peers_arr.max()) if len(peers_arr) else 0), int(peers_arr.sum()) * bytes_call
      lc = (np.arange(n_cores, dtype=np.int64) % rows if plan.noc else np.arange(n_cores, dtype=np.int64) // rows)[mask]
      max_per_line = int(np.unique(lc, return_counts=True)[1].max()) if len(lc) else 0
      if plan.root_xy:
        rx, ry = _eval_vec(plan.root_xy[0], n_cores, rows, idx0, param_env), _eval_vec(plan.root_xy[1], n_cores, rows, idx0, param_env)
        dist_rx = len(np.unique(rx[active_mask])) if (rx is not None and np.any(active_mask)) else 1
        dist_ry = len(np.unique(ry[active_mask])) if (ry is not None and np.any(active_mask)) else 1
      else: dist_rx, dist_ry = 1, 1
    else: mask, peers_max, delivered, max_per_line, dist_rx, dist_ry = active_mask, 0, 0, 0, 0, 0
    num_leaders = int(mask.sum())
    dram_payload, chunk_bytes = num_leaders * bytes_call, bytes_call // rows_2d
    is_64b = float((chunk_bytes % 64 == 0) and (remote.stride % 64 == 0))
    is_pg = float(chunk_bytes > 0 and ((chunk_bytes <= 4096 and 4096 % chunk_bytes == 0) or (chunk_bytes % 4096 == 0)))
    off0 = _eval_vec(remote.offset, n_cores, rows, idx0, param_env)
    if off0 is not None and num_leaders > 0:
      addrs0 = off0[mask] * remote.stride
      uniq_frac, bank_share = float(len(np.unique(addrs0))) / num_leaders, _bank_max_share(addrs0, chunk_bytes)
      crosses = float(np.mean(((addrs0 & 4095) + chunk_bytes) > 4096))
      reused = float(np.mean(off1[mask] == off0[mask])) if (o.scope and (off1 := _eval_vec(remote.offset, n_cores, rows, idx1, param_env)) is not None) else 0.0
    else: uniq_frac, bank_share, reused, crosses = 1.0, 0.125, 0.0, 0.0
    rate = 310.0 if is_read else 345.0
    p_local = (max(41.0 * rows_2d, bytes_call / 61.0) + (bytes_call / 63.0 if is_mcast else 0.0)) * (1.5 if not is_64b and is_read else 1.0)
    p_chip = max(dram_payload / rate, (dram_payload * bank_share) / 47.3, (max_per_line * bytes_call) / 63.0 if is_mcast else 0.0)
    if is_read and uniq_frac < 0.99 and not is_mcast: p_chip += dram_payload * (1.0 - uniq_frac) / rate
    return ([float(is_read), float(not is_read), float(is_mcast), noc_id, scale(bytes_call), scale(dram_payload), scale(delivered),
             scale(num_leaders), scale(peers_max), uniq_frac, bank_share, reused, scale(max_per_line), scale(dist_rx), scale(dist_ry),
             scale(rows_2d), is_64b, is_pg, crosses], p_local, p_chip if noc_id < 0.5 else 0.0, p_chip if noc_id >= 0.5 else 0.0)
  bytes_call, plan = (o.src[0].nbytes if o.src else 0), o.arg
  if kind == "BCAST_L1" and isinstance(plan, Multicast):
    ld = _eval_vec(plan.leader, n_cores, rows, idx0, param_env)
    mask = active_mask & (ld != 0) if ld is not None else active_mask
    pr = _eval_vec(plan.peers, n_cores, rows, idx0, param_env)
    peers_arr = pr[mask] if (pr is not None and np.any(mask)) else np.array([plan.peers.vmax], dtype=np.int64)
    num_senders, peers_max, delivered, noc_id = int(mask.sum()), (int(peers_arr.max()) if len(peers_arr) else 0), int(peers_arr.sum()) * bytes_call, float(plan.noc)
  else:
    pred = plan.send_pred if (kind == "SEND" and isinstance(plan, Send)) else plan.pred if (kind == "GATHER" and isinstance(plan, Gather)) else None
    ev = _eval_vec(pred, n_cores, rows, idx0, param_env) if pred is not None else None
    num_senders = int((active_mask & (ev != 0) if ev is not None else active_mask).sum())
    peers_max, delivered, noc_id = (plan.count if kind == "GATHER" and isinstance(plan, Gather) else 1), num_senders * bytes_call, float(o.role or 0)
  if kind == "EXCHANGE": p_local, p_noc0, p_noc1 = 10000.0 + (num_senders * bytes_call) / 60.0, 0.0, (num_senders * bytes_call) / 60.0
  elif kind == "BCAST_L1": p_local, p_noc0, p_noc1 = 160.0 + bytes_call / 63.0, (bytes_call / 63.0 if noc_id < 0.5 else 0.0), (bytes_call / 63.0 if noc_id >= 0.5 else 0.0)
  else: p_local, p_noc0, p_noc1 = 180.0 + (peers_max if kind == "GATHER" else 1) * bytes_call / 63.0, 0.0, (peers_max if kind == "GATHER" else 1) * bytes_call / 63.0
  return [0.0, 0.0, float(kind == "BCAST_L1"), noc_id, scale(bytes_call), 0.0, scale(delivered), scale(num_senders), scale(peers_max),
          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, float(bytes_call % 64 == 0), 0.0, 0.0], p_local, p_noc0, p_noc1

def encode(p, *, params: dict[str, int] | None = None):
  if p.placement is None: p = p.lower(to="place")
  if p.grid.banks != 8 or p.grid.workers != 138: raise ValueError("P150 only")
  if not (ops := model_ops(p)): raise ValueError("empty graph")
  param_env = {slot: int(params[name]) for slot, (name, _, _) in enumerate(p.params) if params and name in params}
  scope_eval = _eval_scopes(p, {o.id: o.arg for o in ops if o.kind in ("RANGE", "IF")}, param_env)
  sem_count, sync_is_sem, num_hw_sems, num_l1_counters = 0, {}, 0, 0
  for o in ops:
    if o.kind == "SYNC":
      is_sem = min(o.arg.src, o.arg.dst) >= UNPACK and sem_count < 8 and _sem_bound(p, o) <= 15
      sync_is_sem[o.id] = is_sem
      sem_count += is_sem; num_hw_sems += is_sem; num_l1_counters += not is_sem
  n = len(ops)
  nodes, node_roles, node_weights = np.zeros((n, NODE_DIM), np.float32), np.full(n, -1, np.int32), np.zeros((n, WEIGHT_DIM), np.float32)
  op_to_idx, loop_vmax = {o.id: i for i, o in enumerate(ops)}, {o.id: o.arg.bound.vmax for o in ops if o.kind == "RANGE"}
  traffic, total_dram_read, total_dram_write, total_issued, prior_eng = [0.0, 0.0], 0.0, 0.0, [0.0, 0.0, 0.0], [0.0] * 7
  num_syncs, ex_rounds, ex_bytes_total, has_l1_scalar = 0, 0.0, 0.0, 0.0
  op_counts = [scope_eval(o.scope) for o in ops]
  for i, o in enumerate(ops):
    cnt = op_counts[i]
    trips_max, trips_mean, active_mask = float(cnt.max()), float(cnt.mean()), cnt > 0
    if o.kind == "SYNC": num_syncs += 1; node_roles[i] = o.arg.dst
    elif o.role is not None: node_roles[i] = o.role
    inst_feats, issued, prior_inst = _inst_features(o, trips_max)
    if issued > 0 and o.role in (UNPACK, MATH, PACK): total_issued[o.role - UNPACK] += issued * trips_max
    noc_feats, prior_noc_loc, prior_noc0, prior_noc1 = _noc_features(o, p, active_mask, param_env)
    prior_loc = prior_inst + prior_noc_loc + ((4.0 if sync_is_sem[o.id] else 25.0) if o.kind == "SYNC" else 0.0)
    p_loc_tot, p_noc0_tot, p_noc1_tot = prior_loc * trips_max, prior_noc0 * trips_mean, prior_noc1 * trips_mean
    node_weights[i] = (trips_max, trips_mean * p.cores, p_loc_tot, p_noc0_tot, p_noc1_tot)
    if node_roles[i] >= 0: prior_eng[node_roles[i]] += p_loc_tot
    prior_eng[5] += p_noc0_tot; prior_eng[6] += p_noc1_tot
    if node_kind(o) == "EXCHANGE": ex_rounds += trips_max; ex_bytes_total += o.src[0].nbytes * trips_mean * p.cores
    if not has_l1_scalar and op_load_refs(o): has_l1_scalar = 1.0
    if o.dma:
      is_read = o.src[0].space == "DRAM"
      remote = o.src[0] if is_read else o.dst[0]
      div = (1.0 + max(o.arg.peers.vmax, 0)) if isinstance(o.arg, Multicast) else 1.0
      dram_bytes = remote.nbytes * trips_mean * p.cores / div
      traffic[o.role] += (remote.nbytes * trips_max / div) * (348.0 if is_read or isinstance(o.arg, Multicast) else 428.0)
      if is_read: total_dram_read += dram_bytes
      else: total_dram_write += dram_bytes
    kind_oh, role_oh, sync_feats = [0.0] * len(KINDS), [0.0] * len(ROLES), [0.0] * 19
    kind_oh[KIND_IDX[node_kind(o)]] = 1.0
    if o.role is not None: role_oh[o.role] = 1.0
    own_vmax, own_vmin = (float(o.arg.bound.vmax), float(o.arg.bound.vmin)) if o.kind == "RANGE" else (0.0, 0.0)
    if o.kind == "SYNC":
      s = o.arg
      sync_feats[s.src] = sync_feats[5 + s.dst] = 1.0
      if s.reason in REASON_IDX: sync_feats[10 + REASON_IDX[s.reason]] = 1.0
      sync_feats[16:19] = [scale(s.credits), float(s.credits == 0), float(sync_is_sem[o.id])]
    feat = [*kind_oh, *role_oh, scale(p.cores), p.cores / 138.0, scale(trips_max), scale(trips_mean), float(active_mask.mean()),
            scale(trips_mean * p.cores), scale(n), i / n, scale(len(o.scope)), scale(own_vmax), scale(own_vmin),
            float(o.kind == "RANGE" and own_vmin < own_vmax), scale(len(o.dst)), *inst_feats, *_ref_features(o.dst, p.placement, is_src=False),
            *_ref_features(o.src, p.placement, is_src=True), *noc_feats, *sync_feats,
            scale(prior_loc), scale(prior_noc0), scale(prior_noc1), scale(p_loc_tot), scale(p_noc0_tot + p_noc1_tot)]
    nodes[i, : len(feat)] = feat
  edges, efeats = [], []
  def add_edge(dst: int, rel: int, src: int, f0: float = 0.0, f1: float = 0.0):
    if dst != src: edges.append((dst, rel, src)); efeats.append((f0, f1))
  producers, last_role, last_dst_row, last_l1_slot, first_in_loop, last_in_loop = {}, {}, {}, {}, {}, {}
  next_role_at: list[dict[int, int]] = [{} for _ in range(n + 1)]
  cur_next: dict[int, int] = {}
  for i in range(n - 1, -1, -1):
    next_role_at[i] = cur_next.copy()
    if ops[i].role is not None: cur_next[ops[i].role] = i
  for i, o in enumerate(ops):
    if o.scope and (hdr_id := max(o.scope[-1], ~o.scope[-1])) in op_to_idx:
      hdr_idx = op_to_idx[hdr_id]
      add_edge(i, 4, hdr_idx, float(ops[hdr_idx].kind == "RANGE"), float((op_counts[i] > 0).mean()))
    if o.kind == "SYNC":
      s, f0, f1 = o.arg, scale(o.arg.credits), float(o.arg.credits == 0)
      src_idx = last_role.get(s.src)
      is_end_rel = i + 1 < n and ops[i + 1].kind == "END" and ops[i + 1].arg.opener in o.scope
      dst_idx = first_in_loop.get((ops[i + 1].arg.opener, s.dst), next_role_at[i].get(s.dst)) if is_end_rel else next_role_at[i].get(s.dst)
      if src_idx is not None: add_edge(i, 3, src_idx, f0, f1)
      if dst_idx is not None: add_edge(dst_idx, 3, i, f0, float(is_end_rel))
      if src_idx is not None and dst_idx is not None: add_edge(dst_idx, 3, src_idx, f0, float(is_end_rel))
      continue
    if o.kind == "END" and o.arg.opener in loop_vmax:
      lid, ltrips = o.arg.opener, scale(loop_vmax[o.arg.opener])
      for r in range(len(ROLES)):
        if (f_idx := first_in_loop.get((lid, r))) is not None and (l_idx := last_in_loop.get((lid, r))) is not None:
          add_edge(f_idx, 1, l_idx, 1.0, ltrips)
    seen_prod, reads = set(), (*o.src, *op_load_refs(o))
    for x in reads:
      if (j := producers.get(x.id)) is not None and j not in seen_prod:
        seen_prod.add(j); slot = p.placement.get(x.id)
        add_edge(i, 0, j, scale(slot.depth if slot else 0), float(bool(slot and slot.depth == 1)))
    for x in o.dst: producers[x.id] = i
    if o.role is not None:
      if o.role in last_role: add_edge(i, 1, last_role[o.role], 0.0, 0.0)
      last_role[o.role] = i
      for k in o.scope:
        if k in loop_vmax: first_in_loop.setdefault((k, o.role), i); last_in_loop[k, o.role] = i
    dst_rows, l1_spans = set(), []
    for x in (*reads, *o.dst):
      if (slot := p.placement.get(x.id)) is None: continue
      if x.space == "Dst": dst_rows.update(range(slot.at, slot.end))
      elif x.space == "L1" and slot.output is None: l1_spans.append((slot.at, slot.end))
    for j in sorted({last_dst_row[r] for r in dst_rows if r in last_dst_row}): add_edge(i, 2, j, 1.0, 0.0)
    for r in dst_rows: last_dst_row[r] = i
    if l1_spans:
      for j in sorted({j for lo, hi in l1_spans for (plo, phi), j in last_l1_slot.items() if lo < phi and plo < hi}): add_edge(i, 2, j, 0.0, 1.0)
      for span in l1_spans: last_l1_slot[span] = i
  l1_end = max((s.end for s in p.placement.values() if s.output is None and s.at >= DATA_BASE), default=DATA_BASE)
  globals_vec = np.array([
    scale(p.cores), p.cores / 138.0, scale(n), float(traffic[0] > traffic[1]), scale(traffic[0]), scale(traffic[1]),
    scale(total_dram_read), scale(total_dram_write), scale(l1_end - DATA_BASE), scale(num_syncs), scale(num_hw_sems),
    scale(num_l1_counters), float(num_l1_counters > 0), scale(total_issued[0]), scale(total_issued[1]), scale(total_issued[2]),
    float(ex_rounds > 0), scale(ex_rounds), scale(ex_bytes_total), has_l1_scalar,
    scale(max(prior_eng[2], prior_eng[3], prior_eng[4])), scale(prior_eng[5]), scale(prior_eng[6]), scale(max(prior_eng)),
  ], dtype=np.float32)
  return nodes, node_roles, node_weights, np.array(edges, dtype=np.int32).reshape(-1, 3), np.array(efeats, dtype=np.float32).reshape(-1, EDGE_DIM), globals_vec
