"""Fast NumPy token sampler (greedy fast-path, temperature, top-k, top-p, min-p, penalties)."""
from __future__ import annotations
from typing import Sequence
import numpy as np
from infserver.backend import SamplingParams


def sample_token(
  logits: np.ndarray,
  params: SamplingParams,
  history: Sequence[int] = (),
  rng: np.random.Generator | None = None,
) -> int:
  """Sample one token id from 1D float32 `logits`."""
  x = np.asarray(logits, dtype=np.float32)
  if (
    params.repetition_penalty != 1.0
    or params.presence_penalty != 0.0
    or params.frequency_penalty != 0.0
  ) and history:
    x = x.copy()
    ids = np.asarray(history, dtype=np.int64)
    ids = ids[(ids >= 0) & (ids < x.shape[0])]
    if ids.size:
      uniq, counts = np.unique(ids, return_counts=True)
      if params.repetition_penalty != 1.0:
        rp = float(params.repetition_penalty)
        vals = x[uniq]
        x[uniq] = np.where(vals > 0.0, vals / rp, vals * rp)
      if params.presence_penalty != 0.0:
        x[uniq] -= float(params.presence_penalty)
      if params.frequency_penalty != 0.0:
        x[uniq] -= float(params.frequency_penalty) * counts.astype(np.float32)

  if params.temperature <= 0.0:
    return int(np.argmax(x))

  if x is logits: x = x.copy()
  x /= float(params.temperature)

  # Top-k pre-filter using O(V) argpartition
  n = x.shape[0]
  top_k = params.top_k if 0 < params.top_k < n else 0
  if top_k:
    idx = np.argpartition(x, -top_k)[-top_k:]
    vals = x[idx]
  else:
    idx = None
    vals = x

  # Softmax on candidate slice
  mx = float(np.max(vals))
  probs = np.exp(vals - mx, dtype=np.float32)
  probs_sum = float(np.sum(probs))
  if not np.isfinite(probs_sum) or probs_sum <= 0.0:
    return int(np.argmax(x))
  probs /= probs_sum

  # Min-p filter
  if 0.0 < params.min_p < 1.0:
    p_max = float(np.max(probs))
    keep = probs >= (params.min_p * p_max)
    if np.any(keep):
      probs = probs[keep]
      idx = idx[keep] if idx is not None else np.flatnonzero(keep)

  # Top-p (nucleus) filter
  if 0.0 < params.top_p < 1.0:
    order = np.argsort(-probs)
    sp = probs[order]
    csum = np.cumsum(sp, dtype=np.float64)
    cutoff = int(np.searchsorted(csum, params.top_p, side="right")) + 1
    cutoff = min(cutoff, sp.shape[0])
    keep_order = order[:cutoff]
    probs = probs[keep_order]
    idx = idx[keep_order] if idx is not None else keep_order

  probs = probs.astype(np.float64)
  probs /= probs.sum()
  gen = rng if rng is not None else np.random.default_rng()
  choice = int(gen.choice(probs.shape[0], p=probs))
  return int(idx[choice]) if idx is not None else choice
