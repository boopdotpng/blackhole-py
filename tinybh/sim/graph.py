from __future__ import annotations

from dataclasses import replace
from itertools import count
from math import ceil, log2
import numpy as np

from ..compiler.lower import InstPlan, MatrixPlan, PackPlan, SfpuPlan, WidenPlan, _sem_bound
from ..compiler.ir import (
  MATH,
  PACK,
  ROLES,
  TX,
  UNPACK,
  Base,
  Gather,
  Multicast,
  Send,
  load_refs,
)
from ..dtype import dtypes
from ..runtime.abi import DATA_BASE

KINDS = (
  "COPY",
  "MOVE",
  "FPU",
  "PACK",
  "MAP",
  "STACK",
  "REDUCE",
  "BCAST",
  "BCAST_L1",
  "SEND",
  "GATHER",
  "EXCHANGE",
  "SYNC",
  "RANGE",
  "IF",
  "ELSE",
  "END",
  "YIELD",
)
KIND_IDX = {k: i for i, k in enumerate(KINDS)}

def model_ops(p) -> list:
  """The ops as the model was trained to see them: each arm of a region hands its values to the join through a `YIELD` node of its own."""
  ids, loops, elses, out = count(min(o.id for o in p.ops) - 1, -1), set(), set(), []
  for o in p.ops:
    if o.kind == "RANGE": loops.add(o.id)
    if o.kind == "ELSE" or (o.kind == "END" and (o.src or o.arg.opener in elses)):
      opener = o.arg.opener
      arm = opener if o.kind == "ELSE" or opener in loops else ~opener
      out.append(replace(o, id=next(ids), kind="YIELD", scope=o.scope + (arm,)))
      if o.kind == "ELSE": elses.add(opener)
      o = replace(o, src=())
    out.append(o)
  return out

def node_kind(o) -> str:
  """The model's name for an op. Its vocabulary is finer than the IR's op kinds, because the weights were trained on the finer one."""
  match o.kind:
    case "UNPACK": return "MOVE"
    case "FPU" if isinstance(o.arg, WidenPlan): return "MOVE"
    case "SFPU":
      name = o.arg.kind
      if name == "stack": return "STACK"
      if name.startswith("broadcast"): return "BCAST"
      return "REDUCE" if name[:4] in ("row_", "col_") or name.endswith("_all") else "MAP"
    case "COPY" if not o.dma:
      return {Multicast: "BCAST_L1", Send: "SEND", Gather: "GATHER"}.get(type(o.arg), "EXCHANGE")
  return o.kind
SPACES = ("DRAM", "L1", "Dst", "A", "B")
SPACE_IDX = {s: i for i, s in enumerate(SPACES)}
SYNC_REASONS = ("dataflow", "ring_credit", "Dst", "Dst release", "alias", "branch reuse")
REASON_IDX = {r: i for i, r in enumerate(SYNC_REASONS)}

NUM_RELS = 5
NODE_DIM = 152
EDGE_DIM = 2
GLOBAL_DIM = 24
WEIGHT_DIM = 5

_INST_GROUPS = {
  "MVMUL": 0,
  "ELWADD": 1, "ELWSUB": 1, "ELWMUL": 1, "GAPOOL": 1, "GMPOOL": 1,
  "MOVA2D": 2, "MOVB2D": 2, "MOVD2A": 2, "MOVD2B": 2, "MOVB2A": 2, "TRNSPSRCB": 2,
  "ZEROACC": 3, "ZEROSRC": 3,
  "UNPACR": 4, "UNPACR_NOP": 4,
  "PACR": 5,
  "SFPLOAD": 6, "SFPSTORE": 6, "SFPLOADI": 6,
  "SFPMAD": 7, "SFPADD": 7, "SFPMUL": 7, "SFPMULI": 7, "SFPADDI": 7,
  "SFPNOP": 8,
  "SFPLOADMACRO": 9,
  "SFPTRANSP": 10,
  "SFPARECIP": 11, "SFPLUT": 11, "SFPLUTFP32": 11, "SFPSHFT2": 11,
  "SFP_STOCH_RND": 11, "SFPMUL24": 11, "SFPDIVP2": 11,
}


def scale(x: float) -> float:
  return log2(1.0 + max(0.0, float(x))) / 8.0


def _dtype_idx(dt) -> int:
  if dt is dtypes.f32 or dt is dtypes.tf32:
    return 0
  if dt is dtypes.bf16:
    return 1
  if dt is dtypes.f16:
    return 2
  if dt is dtypes.bfp8:
    return 3
  if dt is dtypes.bfp4:
    return 4
  if dt in dtypes.fp8s:
    return 5
  return 6  # i32/u32/bool/other int


def _indices(v, out: set[int]):
  if v.op == "index":
    out.add(v.arg)
  for s in v.src:
    _indices(s, out)


def _eval_vec(v, n_cores: int, rows: int, idx_env: dict[int, int], param_env: dict[int, int], memo: dict[int, object] | None = None):
  if memo is None:
    memo = {}
  vid = id(v)
  if vid in memo:
    return memo[vid]
  op = v.op
  if op == "const":
    res = np.full(n_cores, v.arg, dtype=np.int64)
  elif op == "special":
    ids = np.arange(n_cores, dtype=np.int64)
    if v.arg == "id":
      res = ids
    elif v.arg == "x":
      res = ids // rows
    elif v.arg == "y":
      res = ids % rows
    else:
      raise ValueError(f"unknown special {v.arg}")
  elif op == "index":
    res = np.full(n_cores, idx_env[v.arg], dtype=np.int64)
  elif op == "param":
    slot = v.arg[0]
    val_p = param_env.get(slot, (v.vmin + v.vmax) // 2)
    res = np.full(n_cores, val_p, dtype=np.int64)
  elif op == "load_l1":
    res = None
  else:
    args = [_eval_vec(s, n_cores, rows, idx_env, param_env, memo) for s in v.src]
    if any(a is None for a in args):
      res = None
    else:
      a = args[0]
      if op == "clamp":
        res = np.clip(a, args[1], args[2])
      elif op == "select":
        res = np.where(a != 0, args[1], args[2])
      else:
        b = args[1]
        if op == "add":
          res = a + b
        elif op == "sub":
          res = a - b
        elif op == "mul":
          res = a * b
        elif op == "div":
          res = np.floor_divide(a, np.maximum(b, 1))
        elif op == "rem":
          res = np.remainder(a, np.maximum(b, 1))
        elif op == "slt":
          res = (a < b).astype(np.int64)
        elif op == "eq":
          res = (a == b).astype(np.int64)
        elif op == "ne":
          res = (a != b).astype(np.int64)
        elif op == "sll":
          res = np.left_shift(a, b)
        elif op == "sra":
          res = np.right_shift(a, b)
        elif op == "xor":
          res = np.bitwise_xor(a, b)
        elif op == "and":
          res = np.bitwise_and(a, b)
        elif op == "or":
          res = np.bitwise_or(a, b)
        else:
          raise ValueError(f"unsupported Val op {op}")
  memo[vid] = res
  return res


def _eval_scopes(p, regions: dict[int, object], param_env: dict[int, int]):
  # Compute exact per-core execution count array (shape [cores]) for each lexical scope.
  n_cores, rows = p.cores, p.grid.rows
  cache: dict[tuple[int, ...], np.ndarray] = {(): np.ones(n_cores, dtype=np.float64)}

  def compute(scope: tuple[int, ...]) -> np.ndarray:
    if scope in cache:
      return cache[scope]
    # Check if any region bound inside this scope depends on an enclosing loop index.
    items = [(regions[max(k, ~k)], k < 0) for k in scope]
    needed: set[int] = set()
    for r, _ in items:
      _indices(r.bound, needed)
    if not needed:
      counts = compute(scope[:-1]).copy()
      r, otherwise = items[-1]
      if load_refs(r.bound):
        factor = 0.5 if r.index is None else float(max(r.bound.vmax, 0))
        counts *= factor
      else:
        arr = _eval_vec(r.bound, n_cores, rows, {}, param_env)
        if r.index is None:
          mask = (arr == 0) if otherwise else (arr != 0)
          counts *= mask.astype(np.float64)
        else:
          counts *= np.maximum(arr, 0).astype(np.float64)
      cache[scope] = counts
      return counts

    # Slow path only when a nested loop/IF depends on an outer loop index (e.g. causal kt <= qt).
    # First check if the last region is independent of outer indices so we can reuse compute(scope[:-1])!
    last_r, last_oth = items[-1]
    last_idx: set[int] = set()
    _indices(last_r.bound, last_idx)
    if not last_idx:
      counts = compute(scope[:-1]).copy()
      if load_refs(last_r.bound):
        counts *= 0.5 if last_r.index is None else float(max(last_r.bound.vmax, 0))
      else:
        arr = _eval_vec(last_r.bound, n_cores, rows, {}, param_env)
        if last_r.index is None:
          counts *= ((arr == 0) if last_oth else (arr != 0)).astype(np.float64)
        else:
          counts *= np.maximum(arr, 0).astype(np.float64)
      cache[scope] = counts
      return counts

    counts = np.zeros(n_cores, dtype=np.float64)

    def walk(level: int, cur: np.ndarray, idx_env: dict[int, int]):
      nonlocal counts
      if not np.any(cur > 0):
        return
      if level == len(items):
        counts += cur
        return
      r, otherwise = items[level]
      if load_refs(r.bound):
        factor = 0.5 if r.index is None else float(max(r.bound.vmax, 0))
        walk(level + 1, cur * factor, idx_env)
        return
      arr = _eval_vec(r.bound, n_cores, rows, idx_env, param_env)
      if r.index is None:
        mask = (arr == 0) if otherwise else (arr != 0)
        walk(level + 1, cur * mask.astype(np.float64), idx_env)
      elif r.opener in needed:
        vmax = int(arr.max())
        if vmax <= 0:
          return
        # Sample up to 32 points if a dependent outer loop is huge.
        if vmax <= 32:
          for j in range(vmax):
            idx_env[r.opener] = j
            walk(level + 1, cur * (j < arr).astype(np.float64), idx_env)
        else:
          step = vmax / 32.0
          for s in range(32):
            j = min(vmax - 1, int(s * step))
            idx_env[r.opener] = j
            walk(level + 1, cur * ((j < arr).astype(np.float64) * step), idx_env)
        idx_env.pop(r.opener, None)
      else:
        walk(level + 1, cur * np.maximum(arr, 0).astype(np.float64), idx_env)

    walk(0, np.ones(n_cores, dtype=np.float64), {})
    cache[scope] = counts
    return counts

  return compute


def _bank_max_share(addrs: np.ndarray, size: int) -> float:
  if len(addrs) == 0 or size <= 0:
    return 0.0
  # Fast exact path when every transfer is >= 32 KiB and 32 KiB aligned: uniform across 8 banks.
  if size >= 32768 and size % 32768 == 0 and np.all((addrs & 32767) == 0):
    return 0.125
  banks = np.zeros(8, dtype=np.int64)
  # Sample up to 64 evenly spaced chunks per address if size is large, else exact per 4 KiB page.
  if size <= 32768:
    off = 0
    rem = size
    while rem > 0:
      cur = addrs + off
      page = cur >> 12
      in_page = cur & 4095
      step = np.minimum(rem, 4096 - in_page)
      b = (page ^ (page >> 5) ^ (page >> 9)) & 7
      np.add.at(banks, b, step)
      # Advance by the minimum step when aligned, or per-page ceiling.
      min_s = int(step.min())
      if min_s == rem:
        break
      # Handle mixed alignment simply by stepping page-by-page via scalar loop on unique (addr % 32768)
      if not np.all(step == min_s):
        banks.fill(0)
        uniq, cnts = np.unique(addrs & 0xFFFFFFFF, return_counts=True)
        for a, cnt in zip(uniq.tolist(), cnts.tolist()):
          r_sz = size
          cur_a = a
          while r_sz > 0:
            if (cur_a & 32767) == 0 and r_sz >= 32768:
              q, r_sz = divmod(r_sz, 32768)
              banks += q * 4096 * cnt
              cur_a += q * 32768
            else:
              pg, p_off = divmod(cur_a, 4096)
              n = min(r_sz, 4096 - p_off)
              banks[(pg ^ (pg >> 5) ^ (pg >> 9)) & 7] += n * cnt
              cur_a += n
              r_sz -= n
        break
      off += min_s
      rem -= min_s
  else:
    # Split into full 32 KiB aligned blocks (balanced) + head/tail remainder.
    full_groups = (size // 32768) * 4096 * len(addrs)
    banks += full_groups
    rem = size % 32768
    if rem > 0:
      page = (addrs + (size - rem)) >> 12
      b = (page ^ (page >> 5) ^ (page >> 9)) & 7
      np.add.at(banks, b, rem)
  total = int(banks.sum())
  return float(banks.max()) / total if total > 0 else 0.0


def _inst_features(o, trips_max: float) -> tuple[list[float], int, float]:
  plan = o.arg
  if not isinstance(plan, InstPlan):
    return [0.0] * 24, 0, 0.0
  if not isinstance(plan, SfpuPlan) or plan.repeat is None:
    mult, drain, lane_extra = 1, 0, 0
    has_repeat = 0.0
  else:
    stride, drain, lane = plan.repeat
    x = o.dst[0]
    mult = x.faces * ceil(max(x.rows, 4) / stride)
    lane_extra = int(lane is not None)
    has_repeat = 1.0

  bins = [0] * 14
  for w in plan.body:
    if isinstance(w, Base):
      bins[13] += 1
      continue
    op_obj = w.word.op if isinstance(w, TX) else getattr(w, "op", None)
    name = op_obj.name if op_obj is not None else ""
    g = _INST_GROUPS.get(name)
    if g is not None:
      bins[g] += 1
    elif name.startswith("SFP"):
      bins[12] += 1
    else:
      bins[13] += 1

  # boop-docs/data/{fpu,sfpu,unpack-pack}.json isolated per-op cycle lower bound (cycles per iter):
  out_x = o.dst[0] if o.dst else None
  src_x = o.src[0] if o.src else None
  prior = float(len(plan.setup) + bins[13] * mult) * 1.25
  if bins[0]:  # MVMUL: 1 cyc rotating >=6 blocks, up to 6/n_blocks Dst RAW chain (fpu.json dst-chain)
    n_blk = max(1, (out_x.faces * max(1, out_x.rows // 8)) if out_x is not None else 1)
    cyc_per_mv = max(1.0, 6.0 / n_blk)
    prior += bins[0] * mult * cyc_per_mv
  prior += bins[1] * mult * 1.0   # ELWADD/ELWMUL
  prior += bins[2] * mult * 1.5   # MOVA2D stream
  prior += bins[3] * mult * 1.0   # ZEROACC
  if bins[4]:  # UNPACR: 128 B/cyc L1 bandwidth, >= 2 cyc/op (unpack-pack.json)
    in_bytes = src_x.nbytes if src_x is not None else 0
    prior += max(bins[4] * mult * 2.0, in_bytes / 128.0)
  if bins[5]:  # PACR: 64 B/cyc L1 write bandwidth, >= 2 cyc/op (unpack-pack.json)
    out_bytes = out_x.nbytes if out_x is not None else 0
    prior += max(bins[5] * mult * 2.0, out_bytes / 64.0)
  sfp_ops = sum(bins[6:13])
  if sfp_ops:
    # sfpu.json: ~1 cyc/op + 0.5 avg hazard/macro latency + drain
    prior += (sfp_ops * 1.2 + bins[7] * 0.4 + bins[11] * 1.0) * mult + drain

  scaled_bins = [scale(c * mult) for c in bins[:13]]
  scaled_bins.append(scale(bins[13] * mult + len(plan.setup)))
  issued = (len(plan.body) + lane_extra) * mult + drain
  feats = [
    *scaled_bins,  # 14
    scale(issued),
    scale(issued * trips_max),
    float(plan.uses_sfpu),
    float(plan.inplace),
    float(plan.fidelity if isinstance(plan, MatrixPlan) else 0) / 4.0,
    float(plan.kind == "transpose"),
    float(plan.kind == "widen"),
    float(isinstance(plan, PackPlan) and plan.accumulate is not None),
    float(isinstance(plan, PackPlan) and plan.relu),
    has_repeat,
  ]
  return feats, issued, prior


def _dst_features(o, placement: dict) -> list[float]:
  if not o.dst:
    return [0.0] * 24
  x = o.dst[0]
  slot = placement.get(x.id)
  sp = [0.0] * 5
  if x.space in SPACE_IDX:
    sp[SPACE_IDX[x.space]] = 1.0
  dt = [0.0] * 7
  dt[_dtype_idx(x.dtype)] = 1.0
  return [
    *sp,
    *dt,
    scale(sum(v.nbytes for v in o.dst)),
    scale(sum(v.faces for v in o.dst)),
    x.rows / 16.0,
    scale(x.stride),
    scale(x.pitch),
    scale(x.row_pitch),
    float(x.row_major),
    float(x.valid is not None),
    scale(slot.size if slot else 0),
    scale(slot.depth if slot else 0),
    float(bool(slot and slot.ring)),
    float(bool(slot and slot.depth == 1)),
  ]


def _src_features(o, placement: dict) -> list[float]:
  if not o.src:
    return [0.0] * 25
  sp = [0.0] * 5
  dt = [0.0] * 7
  depths = []
  any_ring = False
  any_depth1 = False
  for x in o.src:
    if x.space in SPACE_IDX:
      sp[SPACE_IDX[x.space]] = 1.0
    dt[_dtype_idx(x.dtype)] = 1.0
    slot = placement.get(x.id)
    if slot is not None:
      depths.append(slot.depth)
      any_ring |= bool(slot.ring)
      any_depth1 |= slot.depth == 1
  return [
    *sp,
    *dt,
    scale(sum(v.nbytes for v in o.src)),
    scale(max(v.faces for v in o.src)),
    max(v.rows for v in o.src) / 16.0,
    scale(max(v.stride for v in o.src)),
    scale(max(v.pitch for v in o.src)),
    scale(max(v.row_pitch for v in o.src)),
    float(any(v.row_major for v in o.src)),
    float(any(v.valid is not None for v in o.src)),
    scale(min(depths) if depths else 0),
    scale(max(depths) if depths else 0),
    float(any_ring),
    float(any_depth1),
    scale(len(o.src)),
  ]


def _noc_features(o, p, active_mask: np.ndarray, param_env: dict[int, int]) -> tuple[list[float], float, float, float]:
  n_cores, rows = p.cores, p.grid.rows
  kind = node_kind(o)
  if kind not in ("COPY", "BCAST_L1", "SEND", "GATHER", "EXCHANGE"):
    return [0.0] * 19, 0.0, 0.0, 0.0

  idx0 = {k: 0 for k in o.scope if k >= 0}
  idx1 = {k: 1 for k in o.scope if k >= 0}
  core_x = np.arange(n_cores, dtype=np.int64) // rows
  core_y = np.arange(n_cores, dtype=np.int64) % rows

  if kind == "COPY":
    is_read = o.src[0].space == "DRAM"
    remote = o.src[0] if is_read else o.dst[0]
    plan = o.arg
    is_mcast = isinstance(plan, Multicast)
    noc_id = float(plan.noc if is_mcast else (o.role or 0))
    bytes_call = remote.nbytes
    rows_2d = remote.shape[0] if remote.row_pitch else 1

    if is_mcast:
      ld = _eval_vec(plan.leader, n_cores, rows, idx0, param_env)
      mask = active_mask & (ld != 0) if ld is not None else active_mask
      pr = _eval_vec(plan.peers, n_cores, rows, idx0, param_env)
      peers_arr = pr[mask] if (pr is not None and np.any(mask)) else np.array([plan.peers.vmax], dtype=np.int64)
      peers_max = int(peers_arr.max()) if len(peers_arr) else 0
      delivered = int(peers_arr.sum()) * bytes_call
      # NoC0 responses return along column (core_x); NoC1 along row (core_y).
      line_coord = core_y[mask] if plan.noc else core_x[mask]
      if len(line_coord):
        _, line_cnts = np.unique(line_coord, return_counts=True)
        max_per_line = int(line_cnts.max())
      else:
        max_per_line = 0
      if plan.root_xy:
        rx = _eval_vec(plan.root_xy[0], n_cores, rows, idx0, param_env)
        ry = _eval_vec(plan.root_xy[1], n_cores, rows, idx0, param_env)
        dist_rx = len(np.unique(rx[active_mask])) if (rx is not None and np.any(active_mask)) else 1
        dist_ry = len(np.unique(ry[active_mask])) if (ry is not None and np.any(active_mask)) else 1
      else:
        dist_rx, dist_ry = 1, 1
    else:
      mask = active_mask
      peers_max = 0
      delivered = 0
      max_per_line = 0
      dist_rx, dist_ry = 0, 0

    num_leaders = int(mask.sum())
    dram_payload = num_leaders * bytes_call
    chunk_bytes = bytes_call // rows_2d
    # Mirror fw/src/worker/loops.cpp:123,324 fast stream alignment & page-divisibility conditions.
    is_64b_aligned = float((chunk_bytes % 64 == 0) and (remote.stride % 64 == 0))
    is_page_div = float(chunk_bytes > 0 and ((chunk_bytes <= 4096 and 4096 % chunk_bytes == 0) or (chunk_bytes % 4096 == 0)))
    off0 = _eval_vec(remote.offset, n_cores, rows, idx0, param_env)
    if off0 is not None and num_leaders > 0:
      addrs0 = off0[mask] * remote.stride
      uniq_frac = float(len(np.unique(addrs0))) / num_leaders
      bank_share = _bank_max_share(addrs0, chunk_bytes)
      crosses_page = float(np.mean(((addrs0 & 4095) + chunk_bytes) > 4096))
      if o.scope:
        off1 = _eval_vec(remote.offset, n_cores, rows, idx1, param_env)
        reused = float(np.mean(off1[mask] == off0[mask])) if off1 is not None else 0.0
      else:
        reused = 0.0
    else:
      uniq_frac, bank_share, reused, crosses_page = 1.0, 0.125, 0.0, 0.0

    # boop-docs/data/noc.json + heuristic.py calibrated per-iter cycle lower bounds:
    rate = 310.0 if is_read else 345.0
    p_local = max(41.0 * rows_2d, bytes_call / 61.0)
    if is_mcast:
      p_local += bytes_call / 63.0
    if not is_64b_aligned and is_read:
      p_local *= 1.5
    p_chip = max(
      dram_payload / rate,
      (dram_payload * bank_share) / 47.3,
      (max_per_line * bytes_call) / 63.0 if is_mcast else 0.0,
    )
    if is_read and uniq_frac < 0.99 and not is_mcast:
      p_chip += dram_payload * (1.0 - uniq_frac) / rate
    p_noc0 = p_chip if noc_id < 0.5 else 0.0
    p_noc1 = p_chip if noc_id >= 0.5 else 0.0

    return [
      float(is_read),
      float(not is_read),
      float(is_mcast),
      noc_id,
      scale(bytes_call),
      scale(dram_payload),
      scale(delivered),
      scale(num_leaders),
      scale(peers_max),
      uniq_frac,
      bank_share,
      reused,
      scale(max_per_line),
      scale(dist_rx),
      scale(dist_ry),
      scale(rows_2d),
      is_64b_aligned,
      is_page_div,
      crosses_page,
    ], p_local, p_noc0, p_noc1

  # L1 collectives: BCAST_L1, SEND, GATHER, EXCHANGE
  bytes_call = o.src[0].nbytes if o.src else 0
  plan = o.arg
  if kind == "BCAST_L1" and isinstance(plan, Multicast):
    ld = _eval_vec(plan.leader, n_cores, rows, idx0, param_env)
    mask = active_mask & (ld != 0) if ld is not None else active_mask
    pr = _eval_vec(plan.peers, n_cores, rows, idx0, param_env)
    peers_arr = pr[mask] if (pr is not None and np.any(mask)) else np.array([plan.peers.vmax], dtype=np.int64)
    num_senders = int(mask.sum())
    peers_max = int(peers_arr.max()) if len(peers_arr) else 0
    delivered = int(peers_arr.sum()) * bytes_call
    noc_id = float(plan.noc)
  elif kind == "SEND" and isinstance(plan, Send):
    sp = _eval_vec(plan.send_pred, n_cores, rows, idx0, param_env)
    mask = active_mask & (sp != 0) if sp is not None else active_mask
    num_senders = int(mask.sum())
    peers_max = 1
    delivered = num_senders * bytes_call
    noc_id = float(o.role or 0)
  elif kind == "GATHER" and isinstance(plan, Gather):
    gp = _eval_vec(plan.pred, n_cores, rows, idx0, param_env)
    mask = active_mask & (gp != 0) if gp is not None else active_mask
    num_senders = int(mask.sum())
    peers_max = plan.count
    delivered = num_senders * bytes_call
    noc_id = float(o.role or 0)
  else:
    num_senders = int(active_mask.sum())
    peers_max = 1
    delivered = num_senders * bytes_call
    noc_id = float(o.role or 0)

  if kind == "EXCHANGE":
    p_local = 10000.0 + (num_senders * bytes_call) / 60.0
    p_noc0, p_noc1 = 0.0, (num_senders * bytes_call) / 60.0
  elif kind == "BCAST_L1":
    p_local = 160.0 + bytes_call / 63.0
    p_noc0 = (bytes_call / 63.0) if noc_id < 0.5 else 0.0
    p_noc1 = (bytes_call / 63.0) if noc_id >= 0.5 else 0.0
  elif kind == "GATHER":
    p_local = 180.0 + peers_max * bytes_call / 63.0
    p_noc0, p_noc1 = 0.0, peers_max * bytes_call / 63.0
  else:  # SEND
    p_local = 180.0 + bytes_call / 63.0
    p_noc0, p_noc1 = 0.0, bytes_call / 63.0

  return [
    0.0,
    0.0,
    float(kind == "BCAST_L1"),
    noc_id,
    scale(bytes_call),
    0.0,
    scale(delivered),
    scale(num_senders),
    scale(peers_max),
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    float(bytes_call % 64 == 0),
    0.0,
    0.0,
  ], p_local, p_noc0, p_noc1


def encode(p, *, params: dict[str, int] | None = None):
  # Encode a placed KernelProgram into dense arrays for the bidirectional GNN.
  #
  # Returns:
  #   nodes: (N, NODE_DIM) float32
  #   node_roles: (N,) int32 in [-1, 0..4] (-1 for control/no-role ops; sync.dst for SYNC ops)
  #   node_weights: (N, 2) float32 -> [trips_max, trips_mean * cores]
  #   edges: (E, 3) int32 -> (dst_idx, rel_id, src_idx)
  #   edge_feats: (E, EDGE_DIM) float32
  #   globals_vec: (GLOBAL_DIM,) float32
  if p.placement is None:
    p = p.lower(to="place")
  if p.grid.banks != 8 or p.grid.workers != 138:
    raise ValueError("P150 only")

  ops = model_ops(p)
  if not ops:
    raise ValueError("empty graph")

  param_env: dict[int, int] = {}
  if params:
    for slot, (name, _, _) in enumerate(p.params):
      if name in params:
        param_env[slot] = int(params[name])

  regions = {o.id: o.arg for o in ops if o.kind in ("RANGE", "IF")}
  scope_eval = _eval_scopes(p, regions, param_env)

  # Mirror split.py semaphore vs L1 counter assignment for every SYNC op.
  sem_count = 0
  sync_is_sem: dict[int, bool] = {}
  num_hw_sems = 0
  num_l1_counters = 0
  for o in ops:
    if o.kind == "SYNC":
      s = o.arg
      if min(s.src, s.dst) >= UNPACK and sem_count < 8 and _sem_bound(p, o) <= 15:
        sync_is_sem[o.id] = True
        sem_count += 1
        num_hw_sems += 1
      else:
        sync_is_sem[o.id] = False
        num_l1_counters += 1

  n = len(ops)
  nodes = np.zeros((n, NODE_DIM), np.float32)
  node_roles = np.full(n, -1, np.int32)
  node_weights = np.zeros((n, WEIGHT_DIM), np.float32)

  op_to_idx = {o.id: i for i, o in enumerate(ops)}
  loop_vmax = {o.id: o.arg.bound.vmax for o in ops if o.kind == "RANGE"}

  # Compute exact emit.py PROG_READ_PORTS + PROG_EXCHANGE + global totals.
  traffic = [0.0, 0.0]
  total_dram_read = 0.0
  total_dram_write = 0.0
  total_issued = [0.0, 0.0, 0.0]  # UNPACK, MATH, PACK
  prior_eng = [0.0] * 7  # 5 roles + noc0 + noc1
  num_syncs = 0
  ex_rounds = 0.0
  ex_bytes_core = 0.0
  ex_bytes_total = 0.0
  has_l1_scalar = 0.0

  # Precompute per-op scope execution counts.
  op_counts: list[np.ndarray] = []
  for o in ops:
    cnt = scope_eval(o.scope)
    op_counts.append(cnt)

  for i, o in enumerate(ops):
    cnt = op_counts[i]
    trips_max = float(cnt.max())
    trips_mean = float(cnt.mean())
    active_mask = cnt > 0
    active_frac = float(active_mask.mean())

    if o.kind == "SYNC":
      num_syncs += 1
      node_roles[i] = o.arg.dst
    elif o.role is not None:
      node_roles[i] = o.role

    inst_feats, issued, prior_inst = _inst_features(o, trips_max)
    if issued > 0 and o.role in (UNPACK, MATH, PACK):
      total_issued[o.role - UNPACK] += issued * trips_max

    noc_feats, prior_noc_loc, prior_noc0, prior_noc1 = _noc_features(o, p, active_mask, param_env)
    prior_sync = (4.0 if sync_is_sem[o.id] else 25.0) if o.kind == "SYNC" else 0.0
    prior_loc = prior_inst + prior_noc_loc + prior_sync
    p_loc_tot = prior_loc * trips_max
    p_noc0_tot = prior_noc0 * trips_mean
    p_noc1_tot = prior_noc1 * trips_mean

    node_weights[i, 0] = trips_max
    node_weights[i, 1] = trips_mean * p.cores
    node_weights[i, 2] = p_loc_tot
    node_weights[i, 3] = p_noc0_tot
    node_weights[i, 4] = p_noc1_tot

    if node_roles[i] >= 0:
      prior_eng[node_roles[i]] += p_loc_tot
    prior_eng[5] += p_noc0_tot
    prior_eng[6] += p_noc1_tot
    if node_kind(o) == "EXCHANGE":
      ex_rounds += trips_max
      ex_bytes_core += o.src[0].nbytes * trips_max
      ex_bytes_total += o.src[0].nbytes * trips_mean * p.cores
    if not has_l1_scalar and (any(load_refs(x.offset) for x in (*o.src, *o.dst)) or (o.kind in ("RANGE", "IF") and load_refs(o.arg.bound))):
      has_l1_scalar = 1.0
    if o.dma:
      is_read = o.src[0].space == "DRAM"
      remote = o.src[0] if is_read else o.dst[0]
      if isinstance(o.arg, Multicast):
        dram_bytes = remote.nbytes * trips_mean * p.cores / (1.0 + max(o.arg.peers.vmax, 0))
        traffic[o.role] += (remote.nbytes * trips_max / (1.0 + max(o.arg.peers.vmax, 0))) * 348.0
      else:
        dram_bytes = remote.nbytes * trips_mean * p.cores
        traffic[o.role] += remote.nbytes * trips_max * (348.0 if is_read else 428.0)
      if is_read:
        total_dram_read += dram_bytes
      else:
        total_dram_write += dram_bytes

    kind_oh = [0.0] * len(KINDS)
    kind_oh[KIND_IDX[node_kind(o)]] = 1.0
    role_oh = [0.0] * len(ROLES)
    if o.role is not None:
      role_oh[o.role] = 1.0

    own_vmax = float(o.arg.bound.vmax) if o.kind == "RANGE" else 0.0
    own_vmin = float(o.arg.bound.vmin) if o.kind == "RANGE" else 0.0
    is_partial = float(own_vmin < own_vmax) if o.kind == "RANGE" else 0.0

    sync_feats = [0.0] * 19
    if o.kind == "SYNC":
      s = o.arg
      sync_feats[s.src] = 1.0
      sync_feats[5 + s.dst] = 1.0
      if s.reason in REASON_IDX:
        sync_feats[10 + REASON_IDX[s.reason]] = 1.0
      sync_feats[16] = scale(s.credits)
      sync_feats[17] = float(s.credits == 0)
      sync_feats[18] = float(sync_is_sem[o.id])

    feat = [
      *kind_oh,             # 18
      *role_oh,             # 5
      scale(p.cores),
      p.cores / 138.0,
      scale(trips_max),
      scale(trips_mean),
      active_frac,
      scale(trips_mean * p.cores),
      scale(n),
      i / n,
      scale(len(o.scope)),
      scale(own_vmax),
      scale(own_vmin),
      is_partial,
      scale(len(o.dst)),    # +13 -> 36
      *inst_feats,          # +24 -> 60
      *_dst_features(o, p.placement),  # +24 -> 84
      *_src_features(o, p.placement),  # +25 -> 109
      *noc_feats,           # +19 -> 128
      *sync_feats,          # +19 -> 147
      scale(prior_loc),
      scale(prior_noc0),
      scale(prior_noc1),
      scale(p_loc_tot),
      scale(p_noc0_tot + p_noc1_tot),  # +5 -> 152
    ]
    nodes[i, : len(feat)] = feat

  # Build typed edges: (dst, rel, src) + (ef0, ef1)
  # rel 0: SSA dataflow
  # rel 1: Per-role program order + loop backedges
  # rel 2: Physical storage alias (Dst rows and L1 scratch slots)
  # rel 3: SYNC dependencies (src_op -> sync -> dst_op + direct shortcut)
  # rel 4: Lexical control nesting (RANGE/IF header -> body op)
  edges: list[tuple[int, int, int]] = []
  efeats: list[tuple[float, float]] = []

  def add_edge(dst: int, rel: int, src: int, f0: float = 0.0, f1: float = 0.0):
    if dst != src:
      edges.append((dst, rel, src))
      efeats.append((f0, f1))

  producers: dict[int, int] = {}
  last_role: dict[int, int] = {}
  last_dst_row: dict[int, int] = {}
  last_l1_slot: dict[tuple[int, int], int] = {}
  first_in_loop: dict[tuple[int, int], int] = {}  # (loop_id, role) -> first op idx
  last_in_loop: dict[tuple[int, int], int] = {}   # (loop_id, role) -> last op idx

  # Precompute next op per role after each index for SYNC -> dst_op wiring.
  next_role_at: list[dict[int, int]] = [{} for _ in range(n + 1)]
  cur_next: dict[int, int] = {}
  for i in range(n - 1, -1, -1):
    next_role_at[i] = cur_next.copy()
    o = ops[i]
    if o.role is not None:
      cur_next[o.role] = i

  for i, o in enumerate(ops):
    # rel 4: Control nesting edge from immediate enclosing RANGE/IF header.
    if o.scope:
      hdr_id = max(o.scope[-1], ~o.scope[-1])
      if hdr_id in op_to_idx:
        hdr_idx = op_to_idx[hdr_id]
        hdr_op = ops[hdr_idx]
        add_edge(i, 4, hdr_idx, float(hdr_op.kind == "RANGE"), float((op_counts[i] > 0).mean()))

    if o.kind == "SYNC":
      s = o.arg
      f0, f1 = scale(s.credits), float(s.credits == 0)
      src_idx = last_role.get(s.src)
      # Check if this SYNC is a loop-end release (placed right before END of a loop in its scope).
      is_end_release = (i + 1 < n and ops[i + 1].kind == "END" and ops[i + 1].arg.opener in o.scope)
      if is_end_release:
        loop_id = ops[i + 1].arg.opener
        dst_idx = first_in_loop.get((loop_id, s.dst), next_role_at[i].get(s.dst))
      else:
        dst_idx = next_role_at[i].get(s.dst)
      if src_idx is not None:
        add_edge(i, 3, src_idx, f0, f1)
      if dst_idx is not None:
        add_edge(dst_idx, 3, i, f0, float(is_end_release))
      if src_idx is not None and dst_idx is not None:
        add_edge(dst_idx, 3, src_idx, f0, float(is_end_release))
      continue

    if o.kind == "END" and o.arg.opener in loop_vmax:
      loop_id = o.arg.opener
      ltrips = scale(loop_vmax[loop_id])
      for r in range(len(ROLES)):
        f_idx = first_in_loop.get((loop_id, r))
        l_idx = last_in_loop.get((loop_id, r))
        if f_idx is not None and l_idx is not None:
          add_edge(f_idx, 1, l_idx, 1.0, ltrips)

    # rel 0: SSA dataflow
    seen_prod: set[int] = set()
    for x in o.src:
      j = producers.get(x.id)
      if j is not None and j not in seen_prod:
        seen_prod.add(j)
        slot = p.placement.get(x.id)
        add_edge(i, 0, j, scale(slot.depth if slot else 0), float(bool(slot and slot.depth == 1)))
    for x in o.dst:
      producers[x.id] = i

    # rel 1: Per-role program order
    if o.role is not None:
      if o.role in last_role:
        add_edge(i, 1, last_role[o.role], 0.0, 0.0)
      last_role[o.role] = i
      for k in o.scope:
        if k in loop_vmax:
          if (k, o.role) not in first_in_loop:
            first_in_loop[k, o.role] = i
          last_in_loop[k, o.role] = i

    # rel 2: Physical storage alias (Dst rows and L1 overlapping slots)
    dst_rows: set[int] = set()
    l1_spans: list[tuple[int, int]] = []
    for x in (*o.src, *o.dst):
      slot = p.placement.get(x.id)
      if slot is None:
        continue
      if x.space == "Dst":
        dst_rows.update(range(slot.at, slot.end))
      elif x.space == "L1" and slot.output is None:
        l1_spans.append((slot.at, slot.end))

    for j in sorted({last_dst_row[r] for r in dst_rows if r in last_dst_row}):
      add_edge(i, 2, j, 1.0, 0.0)
    for r in dst_rows:
      last_dst_row[r] = i

    if l1_spans:
      l1_prev: set[int] = set()
      for lo, hi in l1_spans:
        for (plo, phi), j in last_l1_slot.items():
          if lo < phi and plo < hi:
            l1_prev.add(j)
      for j in sorted(l1_prev):
        add_edge(i, 2, j, 0.0, 1.0)
      for span in l1_spans:
        last_l1_slot[span] = i

  l1_end = max((s.end for s in p.placement.values() if s.output is None and s.at >= DATA_BASE), default=DATA_BASE)
  prog_read_ports = float(traffic[0] > traffic[1])
  globals_vec = np.array(
    [
      scale(p.cores),
      p.cores / 138.0,
      scale(n),
      prog_read_ports,
      scale(traffic[0]),
      scale(traffic[1]),
      scale(total_dram_read),
      scale(total_dram_write),
      scale(l1_end - DATA_BASE),
      scale(num_syncs),
      scale(num_hw_sems),
      scale(num_l1_counters),
      float(num_l1_counters > 0),
      scale(total_issued[0]),
      scale(total_issued[1]),
      scale(total_issued[2]),
      float(ex_rounds > 0),
      scale(ex_rounds),
      scale(ex_bytes_total),
      has_l1_scalar,
      scale(max(prior_eng[2], prior_eng[3], prior_eng[4])),
      scale(prior_eng[5]),
      scale(prior_eng[6]),
      scale(max(prior_eng)),
    ],
    dtype=np.float32,
  )

  edges_arr = np.array(edges, dtype=np.int32).reshape(-1, 3)
  efeats_arr = np.array(efeats, dtype=np.float32).reshape(-1, EDGE_DIM)
  return nodes, node_roles, node_weights, edges_arr, efeats_arr, globals_vec
