"""Fast NumPy token sampler (greedy fast-path, temperature, top-k, top-p, min-p, penalties, logit bias)."""
from __future__ import annotations
import math
from typing import Sequence
import numpy as np
from infserver.backend import SamplingParams


def make_rng(seed: int | None = None) -> np.random.Generator:
  """Create an isolated per-request NumPy Generator supporting any signed integer seed."""
  if seed is None:
    return np.random.default_rng()
  if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
    raise ValueError(f"seed must be an integer, got {type(seed).__name__}")
  s = int(seed)
  if s < 0:
    return np.random.default_rng(np.random.SeedSequence([1, -s]))
  return np.random.default_rng(s)


def validate_sampling_params(params: SamplingParams) -> None:
  """Validate numeric ranges and finiteness of `SamplingParams`."""
  if not math.isfinite(params.temperature) or params.temperature < 0.0:
    raise ValueError(f"temperature must be finite and >= 0, got {params.temperature}")
  if not math.isfinite(params.top_p) or not (0.0 <= params.top_p <= 1.0):
    raise ValueError(f"top_p must be finite and in [0, 1], got {params.top_p}")
  if not math.isfinite(params.min_p) or not (0.0 <= params.min_p <= 1.0):
    raise ValueError(f"min_p must be finite and in [0, 1], got {params.min_p}")
  if not math.isfinite(params.repetition_penalty) or params.repetition_penalty <= 0.0:
    raise ValueError(f"repetition_penalty must be finite and > 0, got {params.repetition_penalty}")
  if not math.isfinite(params.presence_penalty):
    raise ValueError(f"presence_penalty must be finite, got {params.presence_penalty}")
  if not math.isfinite(params.frequency_penalty):
    raise ValueError(f"frequency_penalty must be finite, got {params.frequency_penalty}")
  if params.logit_bias:
    for tid, bias in params.logit_bias.items():
      if isinstance(bias, bool) or math.isnan(float(bias)):
        raise ValueError(f"logit_bias[{tid}] must not be NaN")


def _prepare_logits(
  logits: np.ndarray,
  params: SamplingParams,
  history: Sequence[int] = (),
) -> np.ndarray:
  """Convert logits to writable float64, sanitize NaN -> -inf, and apply penalties + logit_bias."""
  validate_sampling_params(params)
  x = np.array(logits, dtype=np.float64, copy=True)
  if x.ndim != 1:
    x = x.reshape(-1)
  if x.size == 0:
    raise ValueError("logits must be non-empty")

  # Sanitize NaN immediately so NaN tokens are never selected by argmax, top-k, or softmax.
  nan_mask = np.isnan(x)
  if nan_mask.any():
    x[nan_mask] = -np.inf

  # Apply penalties BEFORE temperature/softmax and BEFORE greedy argmax.
  if (
    params.repetition_penalty != 1.0
    or params.presence_penalty != 0.0
    or params.frequency_penalty != 0.0
  ) and len(history) > 0:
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
        x[uniq] -= float(params.frequency_penalty) * counts.astype(np.float64)

  # Apply per-token logit_bias BEFORE temperature/softmax and BEFORE greedy argmax.
  if params.logit_bias:
    n = x.shape[0]
    for tid, bias in params.logit_bias.items():
      tid_i = int(tid)
      if 0 <= tid_i < n:
        b = float(bias)
        if math.isinf(b):
          x[tid_i] = b
        else:
          x[tid_i] += b

  return x


def _filter_distribution(
  x: np.ndarray,
  params: SamplingParams,
) -> tuple[np.ndarray | None, np.ndarray]:
  """Run top-k -> temperature/softmax -> top-p -> min-p -> float64 renormalization.

  Returns `(idx_or_None, probs_f64)` where `probs_f64` sums to 1.0.
  """
  n = x.shape[0]
  top_k = params.top_k if 0 < params.top_k < n else 0

  # 1. Top-k filter with O(V) selection and deterministic lowest-index tie-breaking.
  # Since temperature > 0 is strictly monotone, top-k before scaling selects the exact same set
  # while preventing overflow and shrinking downstream work.
  if top_k:
    part = np.argpartition(x, -top_k)[-top_k:]
    kth = float(np.min(x[part]))
    above = np.flatnonzero(x > kth)
    need = top_k - above.size
    if need > 0:
      eq = np.flatnonzero(x == kth)[:need]
      idx: np.ndarray | None = np.concatenate((above, eq))
    else:
      idx = above[:top_k]
    vals = x[idx]
  else:
    idx = None
    vals = x

  # 2. Numerically stable temperature scaling + softmax in float64.
  mx = float(np.max(vals))
  if np.isposinf(mx):
    # +Inf dominates all finite values; split mass uniformly across all +Inf candidates.
    probs = np.isposinf(vals).astype(np.float64)
    probs /= float(probs.sum())
  elif not np.isfinite(mx):
    # All candidates are -inf (e.g. all-NaN or all--inf input).
    best_tok = int(idx[0]) if idx is not None else 0
    return np.array([best_tok], dtype=np.int64), np.array([1.0], dtype=np.float64)
  else:
    # Subtract max BEFORE dividing by temperature so tiny temperatures never overflow to +Inf.
    scaled = (vals - mx) / float(params.temperature)
    probs = np.exp(scaled)
    probs_sum = float(probs.sum())
    if not np.isfinite(probs_sum) or probs_sum <= 0.0:
      best = int(np.argmax(vals))
      best_tok = int(idx[best]) if idx is not None else best
      return np.array([best_tok], dtype=np.int64), np.array([1.0], dtype=np.float64)
    probs /= probs_sum

  # 3. Top-p (nucleus) filter using shifted cumulative probability.
  # Keeps the smallest prefix whose cumulative probability reaches >= top_p:
  # token i is kept iff sum_{j < i} p_j < top_p (so token 0 is always kept, and the first
  # token pushing cumulative probability >= top_p is kept while strictly subsequent tokens are dropped).
  if params.top_p < 1.0:
    if idx is None:
      order = np.argsort(-probs, kind="stable")
    else:
      order = np.lexsort((idx, -probs))
    sp = probs[order]
    csum = np.cumsum(sp, dtype=np.float64)
    shifted = np.empty_like(csum)
    shifted[0] = 0.0
    shifted[1:] = csum[:-1]
    keep = shifted < params.top_p
    keep[0] = True
    keep_order = order[keep]
    probs = probs[keep_order]
    idx = idx[keep_order] if idx is not None else keep_order

  # 4. Min-p filter (scale-invariant: p >= min_p * p_max, always keeping at least 1 token).
  if params.min_p > 0.0:
    p_max = float(np.max(probs))
    keep = probs >= (params.min_p * p_max)
    if np.any(keep):
      probs = probs[keep]
      idx = idx[keep] if idx is not None else np.flatnonzero(keep)
    else:
      best = int(np.argmax(probs))
      probs = probs[best : best + 1]
      idx = idx[best : best + 1] if idx is not None else np.array([best], dtype=np.int64)

  # 5. Final float64 renormalization.
  probs = np.maximum(probs, 0.0)
  total = float(probs.sum())
  if not np.isfinite(total) or total <= 0.0:
    best = int(np.argmax(probs))
    best_tok = int(idx[best]) if idx is not None else best
    return np.array([best_tok], dtype=np.int64), np.array([1.0], dtype=np.float64)
  probs = probs / total
  return idx, probs


def sampling_probs(
  logits: np.ndarray,
  params: SamplingParams,
  history: Sequence[int] = (),
) -> tuple[np.ndarray, np.ndarray]:
  """Return `(token_ids, probs_f64)` representing the exact post-filter sampling distribution."""
  x = _prepare_logits(logits, params, history)
  if params.temperature <= 0.0 or params.top_k == 1 or params.top_p <= 0.0:
    return np.array([int(np.argmax(x))], dtype=np.int64), np.array([1.0], dtype=np.float64)
  idx, probs = _filter_distribution(x, params)
  tok_ids = idx if idx is not None else np.arange(probs.shape[0], dtype=np.int64)
  return tok_ids, probs


def sample_token(
  logits: np.ndarray,
  params: SamplingParams,
  history: Sequence[int] = (),
  rng: np.random.Generator | None = None,
) -> int:
  """Sample one token id from 1D `logits`."""
  x = _prepare_logits(logits, params, history)

  if params.temperature <= 0.0 or params.top_k == 1 or params.top_p <= 0.0:
    return int(np.argmax(x))

  idx, probs = _filter_distribution(x, params)
  if probs.shape[0] == 1:
    return int(idx[0]) if idx is not None else 0

  gen = rng if rng is not None else make_rng(params.seed)
  choice = int(gen.choice(probs.shape[0], p=probs))
  return int(idx[choice]) if idx is not None else choice
