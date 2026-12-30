from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from itertools import combinations
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

try:
  from .model import CycleModel, pack_batch, save_weights
except ImportError:
  from model import CycleModel, pack_batch, save_weights


_UNIVERSAL_SUITES = {"gemv", "write_update", "runtime_dyn", "ethernet", "weird_unseen"}
_CALIB_SUITES = {"calib_1op", "pmc_sample", "dyn_gqa"}
_ACTIVE1_SUITES = {"serial_recur", "chunked_softmax", "gemv_sched", "gemm_2d_sched", "bad_patterns", "eth_edge"}
_ACTIVE2_SUITES = {"gemv_wide_k", "gather_bcast_reduce", "deep_chunk_attn", "dtype_fpu_edge"}
_PRIM_SUITES = {"prim_l1_noc", "prim_scalar_ctrl", "prim_tensix_new"}
_PROC_SUITES = {"proc_matmul", "proc_pack_flags", "proc_mcast_ring", "proc_scalar_skew", "proc_sfpu_comp", "proc_dram_bad", "proc_eth_2card"}


def lower(r: dict):
  s = r.get("suite")
  if s in _PROC_SUITES:
    from . import procedural
    return procedural.lower(r)
  if s in _PRIM_SUITES:
    from . import primitives
    return primitives.lower(r)
  if s in _ACTIVE2_SUITES:
    from . import active2
    return active2.lower(r)
  if s in _ACTIVE1_SUITES:
    from . import active1
    return active1.lower(r)
  if s in _CALIB_SUITES:
    from . import calibrate
    return calibrate.lower(r)
  if s in _UNIVERSAL_SUITES:
    from . import universal
    return universal.lower(r)
  if "suite" in r:
    from . import varied
    return varied.lower(r)
  if "tiles" in r:
    from . import llama
    return llama.lower(r)
  if r["op"] == "random":
    from . import randomized
    return randomized.lower(r)
  from . import collect
  return collect.lower(r)


def group_key(r: dict):
  if "suite" in r:
    return r["suite"], (r["suite"], r.get("seed", 0), r["group"])
  if "tiles" in r:
    return f"llama_{r['op']}", ("llama", r["op"], r["tiles"], r["groups"], r.get("seq", 0))
  if r["op"] == "random":
    return "random", ("random", r["seed"], r["group"])
  fam = "dual" if r["op"] in ("live", "prefetch", "serial") else r["op"]
  return fam, (fam, r["cores"], r["trips"], r["faces"])


def split(r: dict, *, holdout_models: bool = True) -> str:
  if "suite" in r:
    if r.get("holdout"):
      return r["holdout"]
    s = r["suite"]
    if s == "gemm":
      return "gemm_val" if r["group"] % 5 == 0 else "train"
    if s == "gemm_slab":
      return "gemm_slab_val" if r["group"] % 5 == 0 else "train"
    if s == "multipass":
      return "multipass_val" if r["group"] % 5 == 0 else "train"
    if s == "collective":
      return "collective_val" if r["group"] % 5 == 0 else "train"
    if s == "stream_dtype":
      return "stream_dtype_val" if r["group"] % 5 == 0 else "train"
    if s == "llama_sched":
      if r["n"] in (48, 112, 288, 416, 480, 512) or (r["op"].startswith("swiglu") and r["n"] * r["g"] in (192, 1536, 4096, 16384, 32768, 65536)):
        return "llama_sched_val"
      return "llama_sched_val" if r["group"] % 4 == 0 else "train"
    if s == "llama_unseen":
      return "llama_unseen"
    if s in ("gemv", "write_update", "runtime_dyn", "ethernet"):
      return f"{s}_val" if r["group"] % 5 == 0 else "train"
    if s in ("calib_1op", "dyn_gqa"):
      return f"{s}_val" if r["group"] % 6 == 0 else "train"
    if s in _ACTIVE1_SUITES or s in _ACTIVE2_SUITES or s in _PRIM_SUITES or s in _PROC_SUITES:
      return f"{s}_val" if r["group"] % 5 == 0 else "train"
    if s == "pmc_sample":
      orig = r.get("orig") or {}
      if holdout_models and ("tiles" in orig or orig.get("suite") in ("llama_unseen", "weird_unseen")):
        return "pmc_model_holdout"
      return "train"
    return "train"
  if "tiles" in r:
    if holdout_models:
      return "llama"
    if r["op"].startswith("swiglu"):
      return "llama" if (r["tiles"] * r["groups"]) in (192, 1536, 4096, 16384, 32768, 65536) else "train"
    return "llama" if r["tiles"] in (48, 112, 288, 416, 480, 512) else "train"
  if r["op"] == "random":
    return "routing" if r["trips"] in (22, 36, 52) else "train"
  if r["cores"] in (32, 96):
    return "unseen"
  if r["op"] == "sum":
    return "sum"
  return "shape" if r["trips"] == 16 else "train"


def read_rows(files) -> list[dict]:
  rows = []
  for file in files:
    with (gzip.open if str(file).endswith(".gz") else open)(file, "rt") as f:
      rows.extend(map(json.loads, f))
  return rows


def evaluate(name: str, rows: list[dict], pred: np.ndarray):
  groups = defaultdict(list)
  errors = []
  for r, est in zip(rows, pred):
    measured = median(r["cycles"])
    errors.append(abs(est / measured - 1.0))
    _, key = group_key(r)
    variant = r.get("variant", r.get("route", r.get("op", "")))
    depth = r.get("depth", r.get("stages", 0))
    groups[key].append((measured, float(est), depth, variant))

  pairs = [
    (a, b)
    for g in groups.values()
    for a, b in combinations(g, 2)
    if max(a[0], b[0]) > 1.05 * min(a[0], b[0])
  ]

  def acc(sub):
    if not sub:
      return "0/0"
    ok = sum(int((a[0] - b[0]) * (a[1] - b[1]) > 0) for a, b in sub)
    return f"{ok}/{len(sub)} ({100.0 * ok / len(sub):.1f}%)"

  multi_groups = [g for g in groups.values() if len(g) >= 2]
  regret = [min(g, key=lambda a: a[1])[0] / min(a[0] for a in g) - 1.0 for g in multi_groups]
  err_pct = np.round(np.percentile(errors, [50, 90]) * 100, 2)
  if multi_groups:
    reg_pct = np.round(np.percentile(regret, [50, 90]) * 100, 2)
    same_d = [(a, b) for a, b in pairs if a[2] == b[2]]
    depth_only = [(a, b) for a, b in pairs if a[3] == b[3]]
    print(
      f"{name:16s} n={len(rows):4d} err%[p50,p90]={err_pct} regret%={reg_pct} "
      f"pairs={acc(pairs)} same_d={acc(same_d)} d_only={acc(depth_only)}",
      flush=True,
    )
  else:
    print(f"{name:16s} n={len(rows):4d} err%[p50,p90]={err_pct}", flush=True)


def report(rows: list[dict], pred: np.ndarray, *, holdout_models: bool = True):
  split_ids = np.array([split(r, holdout_models=holdout_models) for r in rows])
  order = [
    "shape",
    "sum",
    "routing",
    "unseen",
    "llama",
    "gemm_val",
    "multipass_val",
    "collective_val",
    "llama_sched_val",
    "llama_unseen",
  ]
  seen = set(order)
  for k in sorted(set(split_ids.tolist()) - seen - {"train"}):
    order.append(k)
  for key in order:
    ids = np.flatnonzero(split_ids == key)
    if len(ids):
      evaluate(key, [rows[i] for i in ids], pred[ids])
  # Per-op breakdown for strictly held-out unseen real Llama / Qwen / Inkling kernels
  for hsplit in ("llama_unseen", "weird_unseen"):
    u_ids = np.flatnonzero(split_ids == hsplit)
    if len(u_ids):
      by_op = defaultdict(list)
      for i in u_ids:
        by_op[rows[i]["op"]].append(i)
      for op_name, oids in sorted(by_op.items()):
        evaluate(f"  {hsplit}/{op_name}", [rows[i] for i in oids], pred[oids])


def _make_group_batches(
  train_indices: list[int],
  rows: list[dict],
  batch_size: int,
  rng: np.random.Generator,
  balance: bool = True,
) -> list[tuple[list[int], list[list[int]]]]:
  fam_groups: dict[str, dict[object, list[int]]] = defaultdict(lambda: defaultdict(list))
  for idx in train_indices:
    fam, gkey = group_key(rows[idx])
    fam_groups[fam][gkey].append(idx)

  all_groups: list[list[int]] = []
  if balance and len(fam_groups) > 1:
    # Mild square-root balancing so dominant families don't starve smaller families.
    counts = {f: sum(len(v) for v in gs.values()) for f, gs in fam_groups.items()}
    target_rows = int(np.median(list(counts.values())) * 2.0)
    for fam, gs in fam_groups.items():
      glist = list(gs.values())
      fam_rows = counts[fam]
      if fam_rows < target_rows:
        reps = min(4, max(1, round((target_rows / fam_rows) ** 0.5)))
        for _ in range(reps):
          all_groups.extend(glist)
      else:
        all_groups.extend(glist)
  else:
    for gs in fam_groups.values():
      all_groups.extend(gs.values())

  perm = rng.permutation(len(all_groups))
  batches: list[tuple[list[int], list[list[int]]]] = []
  cur_ids: list[int] = []
  cur_groups: list[list[int]] = []
  for pi in perm:
    g = all_groups[pi]
    if cur_ids and len(cur_ids) + len(g) > batch_size:
      batches.append((cur_ids, cur_groups))
      cur_ids, cur_groups = [], []
    start = len(cur_ids)
    cur_ids.extend(g)
    if len(g) >= 2:
      cur_groups.append(list(range(start, start + len(g))))
  if cur_ids:
    batches.append((cur_ids, cur_groups))
  return batches


def train(rows: list[dict] | None, args):
  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  if args.device == "auto":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  else:
    dev = torch.device(args.device)
  if dev.type == "cuda":
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
  else:
    torch.set_num_threads(args.threads)

  t0 = perf_counter()
  if args.cache and Path(args.cache).exists():
    blob = torch.load(args.cache, weights_only=False)
    rows, graphs = blob["rows"], blob["graphs"]
    print(f"loaded {len(graphs)} cached graphs from {args.cache} in {perf_counter() - t0:.2f}s", flush=True)
  else:
    assert rows is not None
    from tinybh.sim.graph import encode
    graphs = [encode(lower(row), params=row.get("params") or None) for row in rows]
    print(f"encoded {len(graphs)} graphs in {perf_counter() - t0:.2f}s", flush=True)
    if args.cache:
      Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
      torch.save({"rows": rows, "graphs": graphs}, args.cache)
      print(f"saved graph cache -> {args.cache}", flush=True)
      if args.cache_only:
        return

  target = torch.tensor([median(r["cycles"]) for r in rows], dtype=torch.float32, device=dev).log2()
  # Pre-extract optional VIZ=2 hardware PMC supervision tensors:
  # [has_pmc, log2(cyc_max), log2(launch), log2(unpack_cyc), log2(math_cyc), log2(pack_cyc), m_unp, m_mth, m_pck]
  pmc_targets = torch.zeros((len(rows), 9), dtype=torch.float32)
  n_pmc = 0
  for i, r in enumerate(rows):
    pm = r.get("pmc")
    if not pm or pm.get("cyc_max", 0) <= 0:
      continue
    wall = median(r["cycles"])
    cmax = float(pm["cyc_max"])
    cmed = float(pm.get("cyc_med", cmax))
    launch_est = max(1000.0, wall - cmax)
    u_pct = max(float(pm.get("unpackA", 0.0)), float(pm.get("unpackB", 0.0)))
    m_pct = float(pm.get("FPU", 0.0)) + float(pm.get("SFPU", 0.0))
    p_pct = float(pm.get("pack", 0.0))
    pmc_targets[i, 0] = 1.0
    pmc_targets[i, 1] = float(np.log2(max(cmax, 10.0)))
    pmc_targets[i, 2] = float(np.log2(launch_est))
    pmc_targets[i, 3] = float(np.log2(u_pct * cmed * 0.01 + 10.0))
    pmc_targets[i, 4] = float(np.log2(m_pct * cmed * 0.01 + 10.0))
    pmc_targets[i, 5] = float(np.log2(p_pct * cmed * 0.01 + 10.0))
    pmc_targets[i, 6] = float(u_pct >= 5.0)
    pmc_targets[i, 7] = float(m_pct >= 5.0)
    pmc_targets[i, 8] = float(p_pct >= 5.0)
    n_pmc += 1
  pmc_targets = pmc_targets.to(dev)
  fam_ids_list = [group_key(r)[0] for r in rows]
  fam_to_int = {f: i for i, f in enumerate(sorted(set(fam_ids_list)))}
  row_fam = torch.tensor([fam_to_int[f] for f in fam_ids_list], dtype=torch.long, device=dev)

  # Guarantee zero exact-graph overlap between train and any held-out split.
  holdout_models = not args.include_models
  eval_keys = {
    b"".join(a.tobytes() for a in graphs[i])
    for i, r in enumerate(rows)
    if split(r, holdout_models=holdout_models) != "train"
  }
  train_ids = [
    i
    for i, r in enumerate(rows)
    if split(r, holdout_models=holdout_models) == "train"
    and b"".join(a.tobytes() for a in graphs[i]) not in eval_keys
  ]

  model = CycleModel(hidden=args.width, depth=args.depth, rel_dim=args.rel_dim).to(dev)
  if args.resume:
    raw = Path(args.resume).read_bytes()
    w = torch.from_numpy(np.frombuffer(raw, dtype="<f4", offset=28).copy()).to(dev)
    torch.nn.utils.vector_to_parameters(w, model.parameters())
    print(f"resumed weights from {args.resume}", flush=True)
  n_params = sum(p.numel() for p in model.parameters())
  use_amp = bool(args.amp and dev.type == "cuda")
  print(
    f"BHGRAPH8 dev={dev} amp={use_amp} params={n_params} hidden={model.hidden} depth={model.depth} rel_dim={model.rel_dim} train={len(train_ids)} pmc={n_pmc} holdout_models={holdout_models}",
    flush=True,
  )

  # Pre-convert numpy arrays to tensors once (avoids millions of astype/from_numpy calls per epoch).
  t_graphs = [
    (
      torch.from_numpy(n),
      torch.from_numpy(r.astype(np.int64)),
      torch.from_numpy(w),
      torch.from_numpy(e.astype(np.int64)) if len(e) else None,
      torch.from_numpy(ef) if len(e) else None,
      torch.from_numpy(g),
    )
    for n, r, w, e, ef, g in graphs
  ]
  edge_dim = graphs[0][4].shape[1]

  def pack_fast(id_list):
    xs, rs, ws, g_idxs, e_dsts, e_rels, e_srcs, e_feats, globs = [], [], [], [], [], [], [], [], []
    offset = 0
    for gi, idx in enumerate(id_list):
      n, r, w, e, ef, g = t_graphs[idx]
      nn_ = n.shape[0]
      xs.append(n); rs.append(r); ws.append(w); g_idxs.append(torch.full((nn_,), gi, dtype=torch.long))
      if e is not None:
        e_dsts.append(e[:, 0] + offset); e_rels.append(e[:, 1]); e_srcs.append(e[:, 2] + offset)
        e_feats.append(ef)
      globs.append(g); offset += nn_
    return {
      "x": torch.cat(xs, dim=0).to(dev, non_blocking=True),
      "roles": torch.cat(rs, dim=0).to(dev, non_blocking=True),
      "weights": torch.cat(ws, dim=0).to(dev, non_blocking=True),
      "graph_idx": torch.cat(g_idxs, dim=0).to(dev, non_blocking=True),
      "e_dst": (torch.cat(e_dsts, dim=0) if e_dsts else torch.zeros(0, dtype=torch.long)).to(dev, non_blocking=True),
      "e_rel": (torch.cat(e_rels, dim=0) if e_rels else torch.zeros(0, dtype=torch.long)).to(dev, non_blocking=True),
      "e_src": (torch.cat(e_srcs, dim=0) if e_srcs else torch.zeros(0, dtype=torch.long)).to(dev, non_blocking=True),
      "e_feat": (torch.cat(e_feats, dim=0) if e_feats else torch.zeros((0, edge_dim), dtype=torch.float32)).to(dev, non_blocking=True),
      "glob": torch.stack(globs, dim=0).to(dev, non_blocking=True),
    }

  opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * 0.02)
  amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if use_amp else nullcontext

  t_train = perf_counter()
  for epoch in range(args.epochs):
    model.train()
    batches = _make_group_batches(train_ids, rows, args.batch_size, rng, balance=not args.no_balance)
    ep_loss = 0.0
    for ids, local_groups in batches:
      b = pack_fast(ids)
      y = target[ids]
      with amp_ctx():
        pred, eng, launch, body = model(b, return_parts=True)
      loss_abs = F.smooth_l1_loss(pred, y, beta=0.04)
      loss = loss_abs

      if args.pair_weight > 0 and local_groups:
        p_i, p_j = [], []
        for grp in local_groups:
          for a, c in combinations(grp, 2):
            p_i.append(a)
            p_j.append(c)
        if p_i:
          ti = torch.tensor(p_i, dtype=torch.long, device=dev)
          tj = torch.tensor(p_j, dtype=torch.long, device=dev)
          dp = pred[ti] - pred[tj]
          dy = y[ti] - y[tj]
          loss = loss + args.pair_weight * F.smooth_l1_loss(dp, dy, beta=0.025)

      # Signed per-family bias penalty: drives systematic mean drift to 0% across layers!
      if args.bias_weight > 0:
        fams = row_fam[ids]
        err = pred - y
        uniq_f = torch.unique(fams)
        b_terms = []
        for uf in uniq_f:
          m_f = fams == uf
          if int(m_f.sum()) >= 2:
            b_terms.append(err[m_f].mean().square())
        if b_terms:
          loss = loss + args.bias_weight * torch.stack(b_terms).mean()

      # Keep global overlap multiplier gamma centered near 1.0 (alive in tanh's linear regime)
      # so eng[0..7] stays calibrated to real hardware cycles and consistent with VIZ=2 PMC targets.
      if args.gamma_weight > 0:
        m_base = eng[:, :8].amax(dim=-1) + eng[:, 8] + 1e-3
        log_gamma = torch.log((body / m_base).clamp(min=1e-3))
        loss = loss + args.gamma_weight * log_gamma.square().mean()

      # Gentle VIZ=2 hardware PMC auxiliary supervision on active units (zero cost at inference!)
      if args.pmc_weight > 0:
        pm = pmc_targets[ids]
        has_pm = pm[:, 0] > 0.5
        if has_pm.any():
          l_pm = F.smooth_l1_loss(torch.log2(body[has_pm].clamp(min=10.0)), pm[has_pm, 1], beta=0.08)
          l_pm = l_pm + 0.3 * F.smooth_l1_loss(torch.log2(launch[has_pm].clamp(min=100.0)), pm[has_pm, 2], beta=0.15)
          for eng_col, tgt_col, mask_col in ((2, 3, 6), (3, 4, 7), (4, 5, 8)):
            m_u = has_pm & (pm[:, mask_col] > 0.5)
            if m_u.any():
              l_pm = l_pm + 0.25 * F.smooth_l1_loss(torch.log2(eng[m_u, eng_col] + 10.0), pm[m_u, tgt_col], beta=0.15)
          loss = loss + args.pmc_weight * l_pm

      opt.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
      opt.step()
      ep_loss += float(loss.detach())
    sched.step()
    if (epoch + 1) % 20 == 0 or epoch == args.epochs - 1:
      print(f"epoch {epoch + 1:3d}/{args.epochs} loss={ep_loss / len(batches):.5f} ({perf_counter() - t_train:.1f}s)", flush=True)

  model.eval()
  with torch.no_grad():
    preds = []
    for s in range(0, len(graphs), 256):
      b = {k: v.to(dev) for k, v in pack_batch(graphs[s : s + 256]).items()}
      preds.append(model(b).exp2().cpu())
    pred_np = torch.cat(preds).numpy()
    report(rows, pred_np, holdout_models=holdout_models)
    # Print the 5 default Llama target shapes explicitly if present.
    for r, est in zip(rows, pred_np):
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
    if args.output:
      Path(args.output).parent.mkdir(parents=True, exist_ok=True)
      save_weights(model, args.output)
      print(f"saved weights -> {args.output}", flush=True)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("output")
  ap.add_argument("data", nargs="*")
  ap.add_argument("--epochs", type=int, default=80)
  ap.add_argument("--width", type=int, default=64)
  ap.add_argument("--depth", type=int, default=4)
  ap.add_argument("--rel-dim", type=int, default=None)
  ap.add_argument("--batch-size", type=int, default=128)
  ap.add_argument("--lr", type=float, default=3e-3)
  ap.add_argument("--pair-weight", type=float, default=2.0)
  ap.add_argument("--bias-weight", type=float, default=0.5)
  ap.add_argument("--gamma-weight", type=float, default=0.05)
  ap.add_argument("--pmc-weight", type=float, default=0.05)
  ap.add_argument("--threads", type=int, default=4)
  ap.add_argument("--seed", type=int, default=11)
  ap.add_argument("--device", default="auto")
  ap.add_argument("--amp", action="store_true", help="use BF16 autocast on CUDA (FP32 readout)")
  ap.add_argument("--cache", default=None, help="path to save/load pre-encoded (rows, graphs) .pt cache")
  ap.add_argument("--cache-only", action="store_true", help="build --cache and exit without training")
  ap.add_argument("--resume", default=None, help="path to BHGRAPH8 .bin weights to finetune from")
  ap.add_argument("--include-models", action="store_true", help="allow real model kernels in training (default: strictly held out)")
  ap.add_argument("--no-balance", action="store_true")
  args = ap.parse_args()
  train(read_rows(args.data) if args.data else None, args)
