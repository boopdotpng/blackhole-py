from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from tinybh.sim.graph import encode
from .model import CycleModel, pack_batch
from tinybh.sim.predict import EnsemblePredictor, Predictor, build_library
from .train import lower, read_rows, report, split


def reference(predictor: Predictor) -> CycleModel:
  model = CycleModel(hidden=predictor.hidden, depth=predictor.depth, rel_dim=predictor.rel_dim)
  weights = torch.from_numpy(predictor.weights.copy())
  torch.nn.utils.vector_to_parameters(weights, model.parameters())
  return model.eval()


@torch.no_grad()
def validate(rows: list[dict], weights_paths: list[str], *, zero_shot_llama: bool = False):
  torch.set_num_threads(2)
  lib = build_library()
  # Verify zero leakage between training rows (after excluding any eval-graph collisions) and eval splits.
  eval_keys = set()
  selected = []
  all_encoded = []
  for r in rows:
    p = lower(r)
    g = encode(p, params=r.get("params") or None)
    key = b"".join(arr.tobytes() for arr in g)
    is_eval = split(r, zero_shot_llama=zero_shot_llama) != "train"
    all_encoded.append((r, p, g, key, is_eval))
    if is_eval:
      eval_keys.add(key)
      selected.append((r, p, g))
  n_train = sum(1 for _, _, _, key, is_eval in all_encoded if not is_eval and key not in eval_keys)
  n_distinct = len({key for _, _, _, key, _ in all_encoded})
  print(f"{len(rows)} measurements, {n_distinct} distinct graphs, {n_train} train, {len(selected)} held out (0 train/eval overlap)", flush=True)

  test, programs, graphs = zip(*selected)
  all_preds = []
  for wp in weights_paths:
    predictor = Predictor(wp, lib)
    model = reference(predictor)
    py = torch.cat([model(pack_batch(list(graphs[i : i + 128]))).exp2() for i in range(0, len(graphs), 128)]).numpy()
    times, preds = [], []
    for r, p in zip(test, programs):
      t0 = perf_counter_ns()
      preds.append(predictor.cycles(p, params=r.get("params") or None))
      times.append((perf_counter_ns() - t0) * 0.001)
    preds = np.array(preds)
    all_preds.append(preds)
    np.testing.assert_allclose(preds, py, rtol=1e-4, atol=1e-2)
    print(
      f"{wp}: {len(predictor.weights)} params, encode+C++ median {median(times):.1f} us (max {max(times):.1f} us), C++ == PyTorch OK",
      flush=True,
    )
    report(list(test), preds, zero_shot_llama=zero_shot_llama)
  if len(all_preds) > 1:
    ens = EnsemblePredictor(weights_paths, lib)
    etimes, epreds = [], []
    for r, p in zip(test, programs):
      t0 = perf_counter_ns()
      epreds.append(ens.cycles(p, params=r.get("params") or None))
      etimes.append((perf_counter_ns() - t0) * 0.001)
    epreds = np.array(epreds)
    geo = np.exp(np.mean(np.log(np.maximum(np.stack(all_preds), 1.0)), axis=0))
    np.testing.assert_allclose(epreds, geo, rtol=1e-5, atol=1e-3)
    print(
      f"\nENSEMBLE ({len(weights_paths)} models): encode+C++ median {median(etimes):.1f} us (max {max(etimes):.1f} us)",
      flush=True,
    )
    report(list(test), epreds, zero_shot_llama=zero_shot_llama)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("models", nargs="+")
  ap.add_argument("--data", nargs="+", default=[str(Path(__file__).resolve().parents[2] / "tinybh" / "sim" / "data" / "card1.jsonl.gz")])
  ap.add_argument("--zero-shot-llama", action="store_true")
  args = ap.parse_args()
  validate(read_rows(args.data), args.models, zero_shot_llama=args.zero_shot_llama)
