"""Comprehensive offline unit & integration tests for infserver sampling, engine, and HTTP API."""
from __future__ import annotations

import asyncio
import json
import struct
import unittest
from typing import Any, Sequence

import numpy as np

from infserver.backend import ModelBackend, SamplingParams, StateBlob
from infserver.engine import Engine
from infserver.kvcache import TieredStateCache
from infserver.models import load_backend
from infserver.models.mock import MockBackend
from infserver.sampler import make_rng, sample_token, sampling_probs
from infserver.server import OpenAIServer, _parse_sampling
from infserver.templates import InklingStreamParser, format_inkling_chat, format_qwen_chat


# =============================================================================
# Synthetic-logit Backend for Deterministic Engine & Server Tests (No Hardware)
# =============================================================================


class SyntheticLogitBackend(ModelBackend):
  """Programmable multi-slot mock backend with custom per-step logits for sampling tests.

  Vocab is 0..255 ASCII/UTF-8 bytes, 256 = EOS.
  `logit_fn(slot, history)` returns a 1D float32 array of shape (257,).
  """
  block_size = 16
  eos_token_ids = (256,)

  def __init__(self, logit_fn, *, slots: int = 4, max_ctx: int = 512):
    self.model_id = "synthetic-test"
    self.model_tag = f"synthetic:slots{slots}"
    self.max_slots = slots
    self.max_ctx = max_ctx
    self._logit_fn = logit_fn
    self._slot_history: list[list[int]] = [[] for _ in range(slots)]
    self.need_logits_calls: list[bool] = []

  def encode(self, text: str) -> list[int]:
    return list(text.encode("utf-8"))

  def decode(self, token_ids: Sequence[int]) -> str:
    return bytes(t for t in token_ids if 0 <= t < 256).decode("utf-8", errors="replace")

  def plan_prefill_chunks(self, n_tokens: int) -> list[int]:
    chunks, rem = [], n_tokens
    while rem > 0:
      take = min(32, rem)
      chunks.append(take)
      rem -= take
    return chunks

  def clear_slot(self, slot: int) -> None:
    self._slot_history[slot] = []

  def prefill_chunk(self, slot: int, token_ids: Sequence[int], base: int) -> None:
    assert base == len(self._slot_history[slot])
    self._slot_history[slot].extend(token_ids)

  def _eval(self, slot: int) -> tuple[int, np.ndarray]:
    logits = np.asarray(self._logit_fn(slot, list(self._slot_history[slot])), dtype=np.float32)
    am = int(np.argmax(np.where(np.isnan(logits), -np.inf, logits)))
    return am, logits

  def head_step(self, slot: int, *, need_logits: bool) -> tuple[int, np.ndarray | None]:
    self.need_logits_calls.append(need_logits)
    am, logits = self._eval(slot)
    return am, (logits if need_logits else None)

  def decode_step(
    self,
    slot_tokens: dict[int, int],
    slot_positions: dict[int, int],
    *,
    need_logits: bool,
    run_head: bool = True,
  ) -> tuple[dict[int, int], dict[int, np.ndarray] | None]:
    if run_head:
      self.need_logits_calls.append(need_logits)
    am: dict[int, int] = {}
    lm: dict[int, np.ndarray] = {}
    for s, tok in slot_tokens.items():
      assert slot_positions[s] == len(self._slot_history[s])
      self._slot_history[s].append(tok)
      if run_head:
        a, l = self._eval(s)
        am[s] = a
        if need_logits:
          lm[s] = l
    return am, (lm if (run_head and need_logits) else None)

  def save_slot(self, slot: int, n_tokens: int) -> StateBlob:
    hist = self._slot_history[slot][:n_tokens]
    raw = struct.pack(f"<I{len(hist)}i", len(hist), *hist)
    return StateBlob(self.model_tag, n_tokens, (raw,))

  def load_slot(self, slot: int, blob: StateBlob) -> None:
    raw = blob.rank_blobs[0]
    (n,) = struct.unpack_from("<I", raw, 0)
    self._slot_history[slot] = list(struct.unpack_from(f"<{n}i", raw, 4))


# =============================================================================
# 1. Greedy & Fast-Path Tests
# =============================================================================


class TestSamplerGreedy(unittest.TestCase):
  def test_greedy_temperature_zero(self):
    logits = np.array([-2.0, 5.5, 3.1, 5.4], dtype=np.float32)
    orig = logits.copy()
    tok = sample_token(logits, SamplingParams(temperature=0.0))
    self.assertEqual(tok, 1)
    np.testing.assert_array_equal(logits, orig)

  def test_greedy_ties_pick_lowest_index(self):
    logits = np.array([1.0, 4.0, 4.0, 4.0], dtype=np.float32)
    self.assertEqual(sample_token(logits, SamplingParams(temperature=0.0)), 1)
    self.assertEqual(sample_token(logits, SamplingParams(temperature=1.5, top_k=1)), 1)
    self.assertEqual(sample_token(logits, SamplingParams(temperature=1.5, top_p=0.0)), 1)

  def test_top_k_one_is_greedy_regardless_of_temperature(self):
    logits = np.array([0.1, 0.2, 0.3, 0.25], dtype=np.float32)
    rng = make_rng(0)
    for _ in range(50):
      self.assertEqual(sample_token(logits, SamplingParams(temperature=5.0, top_k=1), rng=rng), 2)

  def test_is_greedy_property(self):
    self.assertTrue(SamplingParams(temperature=0.0).is_greedy)
    self.assertTrue(SamplingParams(temperature=1.0, top_k=1).is_greedy)
    self.assertTrue(SamplingParams(temperature=1.0, top_p=0.0).is_greedy)
    self.assertFalse(SamplingParams(temperature=0.7).is_greedy)
    self.assertFalse(SamplingParams(temperature=0.0, repetition_penalty=1.2).is_greedy)
    self.assertFalse(SamplingParams(temperature=0.0, presence_penalty=0.5).is_greedy)
    self.assertFalse(SamplingParams(temperature=0.0, frequency_penalty=0.5).is_greedy)
    self.assertFalse(SamplingParams(temperature=0.0, logit_bias={3: 5.0}).is_greedy)


# =============================================================================
# 2. Temperature Scaling & Numerical Stability Tests
# =============================================================================


class TestSamplerTemperature(unittest.TestCase):
  def test_temperature_statistical_distribution(self):
    logits = np.array([2.0, 1.0, 0.0, -1.0], dtype=np.float32)
    for temp in (0.5, 1.0, 2.0):
      scaled = logits.astype(np.float64) / temp
      expected = np.exp(scaled - scaled.max())
      expected /= expected.sum()

      ids, probs = sampling_probs(logits, SamplingParams(temperature=temp))
      np.testing.assert_array_equal(ids, np.arange(4))
      np.testing.assert_allclose(probs, expected, rtol=1e-12, atol=1e-12)

      rng = make_rng(1234 + int(temp * 100))
      n_samples = 20000
      counts = np.zeros(4, dtype=np.int64)
      params = SamplingParams(temperature=temp)
      for _ in range(n_samples):
        counts[sample_token(logits, params, rng=rng)] += 1
      empirical = counts / n_samples
      np.testing.assert_allclose(empirical, expected, atol=0.015)

  def test_extreme_logit_magnitudes_stable(self):
    for offset in (1e4, -1e4, 1e6, -1e6):
      logits = np.array([offset + 2.0, offset + 1.0, offset], dtype=np.float64)
      _, probs = sampling_probs(logits, SamplingParams(temperature=1.0))
      ref = np.exp(np.array([2.0, 1.0, 0.0]) - 2.0)
      ref /= ref.sum()
      np.testing.assert_allclose(probs, ref, rtol=1e-9, atol=1e-9)

  def test_tiny_temperature_no_overflow(self):
    logits = np.array([10.0, 9.5, 9.0], dtype=np.float32)
    for temp in (1e-6, 1e-30, 1e-100):
      tok = sample_token(logits, SamplingParams(temperature=temp), rng=make_rng(7))
      self.assertEqual(tok, 0)

  def test_huge_temperature_approaches_uniform(self):
    logits = np.array([5.0, 1.0, -3.0, -10.0], dtype=np.float32)
    _, probs = sampling_probs(logits, SamplingParams(temperature=1e6))
    np.testing.assert_allclose(probs, np.full(4, 0.25), atol=1e-4)


# =============================================================================
# 3. Repetition, Presence, and Frequency Penalty Tests
# =============================================================================


class TestSamplerPenalties(unittest.TestCase):
  def test_ctrl_repetition_penalty_positive_and_negative_logits(self):
    # Token 0: positive (+4.0) -> +4.0 / 2.0 = +2.0
    # Token 1: negative (-4.0) -> -4.0 * 2.0 = -8.0 (MUST multiply, NOT divide or subtract!)
    # Token 2: zero (0.0)      -> 0.0 * 2.0 = 0.0
    # Token 3: unpenalized (-5.0) stays -5.0 (now HIGHER than penalized token 1 at -8.0!)
    logits = np.array([4.0, -4.0, 0.0, -5.0], dtype=np.float32)
    params = SamplingParams(temperature=1.0, repetition_penalty=2.0)
    _, probs = sampling_probs(logits, params, history=[0, 1, 2, 1, 1])

    expected_logits = np.array([2.0, -8.0, 0.0, -5.0], dtype=np.float64)
    expected = np.exp(expected_logits - expected_logits.max())
    expected /= expected.sum()
    np.testing.assert_allclose(probs, expected, rtol=1e-12, atol=1e-12)

    # Specifically verify negative-logit flip under greedy:
    neg_logits = np.array([-2.0, -3.0], dtype=np.float32)
    # Penalizing token 0 with rp=2.0 moves -2.0 -> -4.0 < -3.0, so token 1 MUST win!
    self.assertEqual(sample_token(neg_logits, SamplingParams(temperature=0.0, repetition_penalty=2.0), history=[0]), 1)

  def test_ctrl_repetition_penalty_below_one_encourages_repetition(self):
    # rp = 0.5: +4.0 / 0.5 = +8.0; -4.0 * 0.5 = -2.0
    logits = np.array([4.0, -4.0, 5.0], dtype=np.float32)
    params = SamplingParams(temperature=1.0, repetition_penalty=0.5)
    _, probs = sampling_probs(logits, params, history=[0, 1])
    expected_logits = np.array([8.0, -2.0, 5.0], dtype=np.float64)
    expected = np.exp(expected_logits - expected_logits.max())
    expected /= expected.sum()
    np.testing.assert_allclose(probs, expected, rtol=1e-12, atol=1e-12)

  def test_presence_and_frequency_penalties(self):
    logits = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)
    # history: token 0 appears 3 times, token 1 appears 1 time, tokens 2 & 3 appear 0 times
    history = [0, 0, 0, 1]
    params = SamplingParams(temperature=1.0, presence_penalty=1.0, frequency_penalty=0.5)
    _, probs = sampling_probs(logits, params, history=history)
    # token 0: 5 - 1.0 - 3*0.5 = 2.5
    # token 1: 5 - 1.0 - 1*0.5 = 3.5
    # token 2, 3: 5.0
    expected_logits = np.array([2.5, 3.5, 5.0, 5.0], dtype=np.float64)
    expected = np.exp(expected_logits - expected_logits.max())
    expected /= expected.sum()
    np.testing.assert_allclose(probs, expected, rtol=1e-12, atol=1e-12)

  def test_penalties_applied_before_temperature(self):
    logits = np.array([4.0, 2.0], dtype=np.float32)
    params = SamplingParams(temperature=0.5, presence_penalty=2.0)
    # Before temperature: [4-2, 2] = [2, 2] -> after /0.5: [4, 4] -> probs [0.5, 0.5]
    # (If wrongly applied after temperature: [8-2, 4] = [6, 4] -> probs != [0.5, 0.5]!)
    _, probs = sampling_probs(logits, params, history=[0])
    np.testing.assert_allclose(probs, np.array([0.5, 0.5]), rtol=1e-12, atol=1e-12)

  def test_penalties_ignore_out_of_range_history_ids(self):
    logits = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    params = SamplingParams(temperature=0.0, repetition_penalty=2.0, presence_penalty=1.0, frequency_penalty=1.0)
    self.assertEqual(sample_token(logits, params, history=[-5, 999]), 2)

  def test_invalid_repetition_penalty_raises(self):
    logits = np.array([1.0, 2.0], dtype=np.float32)
    for bad_rp in (0.0, -1.0, float("nan"), float("inf")):
      with self.assertRaises(ValueError):
        sample_token(logits, SamplingParams(temperature=1.0, repetition_penalty=bad_rp), history=[0])


# =============================================================================
# 4. Logit Bias Tests
# =============================================================================


class TestSamplerLogitBias(unittest.TestCase):
  def test_logit_bias_greedy_and_stochastic(self):
    logits = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    # Force token 0 via positive bias in greedy mode
    self.assertEqual(sample_token(logits, SamplingParams(temperature=0.0, logit_bias={0: 10.0})), 0)
    # Ban token 2 via strong negative bias
    self.assertEqual(sample_token(logits, SamplingParams(temperature=0.0, logit_bias={2: -100.0})), 1)
    # Exact probability check with temperature
    _, probs = sampling_probs(logits, SamplingParams(temperature=2.0, logit_bias={0: 2.0, 99: 50.0, -1: 50.0}))
    expected = np.exp(np.array([3.0, 2.0, 3.0]) / 2.0 - 1.5)
    expected /= expected.sum()
    np.testing.assert_allclose(probs, expected, rtol=1e-12, atol=1e-12)

  def test_logit_bias_inf_and_nan(self):
    logits = np.array([-np.inf, 1.0, 2.0], dtype=np.float32)
    # +inf bias on -inf base logit must NOT produce NaN
    self.assertEqual(sample_token(logits, SamplingParams(temperature=1.0, logit_bias={0: float("inf")}), rng=make_rng(1)), 0)
    # -inf bias bans token 2
    ids, probs = sampling_probs(np.array([1.0, 2.0, 10.0], dtype=np.float32), SamplingParams(temperature=1.0, logit_bias={2: float("-inf")}))
    self.assertEqual(probs[2], 0.0)
    with self.assertRaises(ValueError):
      sample_token(logits, SamplingParams(temperature=1.0, logit_bias={1: float("nan")}))


# =============================================================================
# 5. Top-k, Top-p (Nucleus), and Min-p Filtering Tests
# =============================================================================


class TestSamplerFilters(unittest.TestCase):
  def test_top_k_exact_set_and_distribution(self):
    logits = np.array([0.0, 3.0, 1.0, 2.0, -5.0], dtype=np.float32)
    params = SamplingParams(temperature=1.0, top_k=2)
    ids, probs = sampling_probs(logits, params)
    self.assertEqual(set(ids.tolist()), {1, 3})
    exp_sub = np.exp(np.array([3.0, 2.0]) - 3.0)
    exp_sub /= exp_sub.sum()
    prob_map = dict(zip(ids.tolist(), probs.tolist()))
    self.assertAlmostEqual(prob_map[1], exp_sub[0], places=12)
    self.assertAlmostEqual(prob_map[3], exp_sub[1], places=12)

    rng = make_rng(42)
    counts = {1: 0, 3: 0}
    for _ in range(10000):
      t = sample_token(logits, params, rng=rng)
      self.assertIn(t, counts)
      counts[t] += 1
    self.assertAlmostEqual(counts[1] / 10000, exp_sub[0], delta=0.015)

  def test_top_k_tie_handling_and_disable(self):
    logits = np.array([1.0, 5.0, 3.0, 3.0, 3.0], dtype=np.float32)
    ids, _ = sampling_probs(logits, SamplingParams(temperature=1.0, top_k=3))
    # Highest is idx 1 (5.0), next two tied at 3.0 -> lowest indices 2 and 3 kept deterministically
    self.assertEqual(set(ids.tolist()), {1, 2, 3})

    # top_k <= 0 or >= vocab disables top_k
    for k in (0, -1, 5, 100):
      ids_all, _ = sampling_probs(logits, SamplingParams(temperature=1.0, top_k=k))
      self.assertEqual(len(ids_all), 5)

  def test_top_p_shifted_cumsum_exact_boundaries(self):
    # Case 1: probs = [0.5, 0.3, 0.2], top_p = 0.5 -> ONLY token 0 (exact boundary; old side="right"+1 kept 2 tokens!)
    logits1 = np.log(np.array([0.5, 0.3, 0.2], dtype=np.float64))
    ids1, probs1 = sampling_probs(logits1, SamplingParams(temperature=1.0, top_p=0.5))
    self.assertEqual(ids1.tolist(), [0])
    np.testing.assert_allclose(probs1, [1.0], atol=1e-12)

    # Case 2: probs = [0.5, 0.25, 0.25], top_p = 0.75 -> tokens 0 and 1 (exact binary sum 0.75)
    logits2 = np.log(np.array([0.5, 0.25, 0.25], dtype=np.float64))
    ids2, probs2 = sampling_probs(logits2, SamplingParams(temperature=1.0, top_p=0.75))
    self.assertEqual(ids2.tolist(), [0, 1])
    np.testing.assert_allclose(probs2, [2.0 / 3.0, 1.0 / 3.0], atol=1e-12)

    # Case 3: probs = [0.4, 0.3, 0.2, 0.1], top_p = 0.5 -> first token pushing cumsum >= 0.5 (token 1, csum=0.7) IS KEPT!
    logits3 = np.log(np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64))
    ids3, probs3 = sampling_probs(logits3, SamplingParams(temperature=1.0, top_p=0.5))
    self.assertEqual(ids3.tolist(), [0, 1])
    np.testing.assert_allclose(probs3, [4.0 / 7.0, 3.0 / 7.0], atol=1e-12)

    # Case 4: top token exceeds top_p alone -> top token MUST NEVER be dropped
    logits4 = np.log(np.array([0.95, 0.03, 0.02], dtype=np.float64))
    ids4, probs4 = sampling_probs(logits4, SamplingParams(temperature=1.0, top_p=0.1))
    self.assertEqual(ids4.tolist(), [0])
    np.testing.assert_allclose(probs4, [1.0], atol=1e-12)

    # Statistical check on Case 3
    rng = make_rng(99)
    counts = {0: 0, 1: 0}
    params3 = SamplingParams(temperature=1.0, top_p=0.5)
    for _ in range(15000):
      t = sample_token(logits3, params3, rng=rng)
      self.assertIn(t, counts)
      counts[t] += 1
    self.assertAlmostEqual(counts[0] / 15000, 4.0 / 7.0, delta=0.015)

  def test_min_p_filtering_and_boundary_one(self):
    # probs = [0.5, 0.3, 0.1, 0.06, 0.04], min_p = 0.2 -> threshold = 0.2 * 0.5 = 0.1 -> keeps {0, 1, 2}
    logits = np.log(np.array([0.5, 0.3, 0.1, 0.06, 0.04], dtype=np.float64))
    ids, probs = sampling_probs(logits, SamplingParams(temperature=1.0, min_p=0.2))
    self.assertEqual(ids.tolist(), [0, 1, 2])
    np.testing.assert_allclose(probs, np.array([0.5, 0.3, 0.1]) / 0.9, atol=1e-12)

    # min_p == 1.0 MUST NOT be ignored! Keeps only max-prob token(s)
    ids_one, probs_one = sampling_probs(logits, SamplingParams(temperature=1.0, min_p=1.0))
    self.assertEqual(ids_one.tolist(), [0])
    np.testing.assert_allclose(probs_one, [1.0], atol=1e-12)

    # min_p == 1.0 with tied max tokens keeps all tied max tokens uniformly
    tied = np.array([3.0, 3.0, 1.0], dtype=np.float32)
    ids_t, probs_t = sampling_probs(tied, SamplingParams(temperature=1.0, min_p=1.0))
    self.assertEqual(ids_t.tolist(), [0, 1])
    np.testing.assert_allclose(probs_t, [0.5, 0.5], atol=1e-12)

  def test_filter_ordering_top_k_then_top_p_then_min_p(self):
    # probs = [0.4, 0.25, 0.15, 0.10, 0.05, 0.05]
    # top_k=4 -> [0.4, 0.25, 0.15, 0.10] -> renormalized to sum=0.9: [0.4444, 0.2778, 0.1667, 0.1111]
    # top_p=0.7 -> csum = [0.4444, 0.7222, ...] -> keeps tokens {0, 1}
    # min_p=0.7 -> threshold = 0.7 * 0.4444 = 0.3111 -> drops token 1 (0.2778), keeps ONLY token 0!
    logits = np.log(np.array([0.4, 0.25, 0.15, 0.10, 0.05, 0.05], dtype=np.float64))
    ids, probs = sampling_probs(logits, SamplingParams(temperature=1.0, top_k=4, top_p=0.7, min_p=0.7))
    self.assertEqual(ids.tolist(), [0])
    np.testing.assert_allclose(probs, [1.0], atol=1e-12)

    # Also test top_p=0.55 with min_p=0.5 on [0.4, 0.3, 0.05, ... (6 tokens of 0.05)]:
    # If min_p wrongly ran BEFORE top_p without renormalizing, min_p keeps [0.4, 0.3] (sum=0.7),
    # and top_p=0.55 on un-renormalized [0.4, 0.3] still works differently than normalized.
    # With top_p BEFORE min_p:
    # top_p=0.65 on [0.4, 0.25, 0.2, 0.15]: csum=[0.4, 0.65, 0.85, 1.0] -> keeps {0, 1};
    # min_p=0.6 (thresh=0.24) keeps {0, 1}.
    logits_b = np.log(np.array([0.4, 0.25, 0.2, 0.15], dtype=np.float64))
    ids_b, probs_b = sampling_probs(logits_b, SamplingParams(temperature=1.0, top_p=0.65, min_p=0.6))
    self.assertEqual(ids_b.tolist(), [0, 1])
    np.testing.assert_allclose(probs_b, np.array([0.4, 0.25]) / 0.65, atol=1e-12)


# =============================================================================
# 6. NaN / +Inf / -Inf Resilience & Large-Vocab Float64 Normalization
# =============================================================================


class TestSamplerNanInfSafety(unittest.TestCase):
  def test_nan_never_selected_greedy_or_sampled(self):
    logits = np.array([np.nan, 1.0, 3.0, np.nan, 2.0], dtype=np.float32)
    self.assertEqual(sample_token(logits, SamplingParams(temperature=0.0)), 2)
    self.assertEqual(sample_token(logits, SamplingParams(temperature=1.0, top_k=1)), 2)

    rng = make_rng(11)
    for params in (
      SamplingParams(temperature=1.0),
      SamplingParams(temperature=1.0, top_k=2),
      SamplingParams(temperature=1.0, top_p=0.9),
      SamplingParams(temperature=1.0, min_p=0.1),
      SamplingParams(temperature=1.0, repetition_penalty=1.5),
    ):
      for _ in range(100):
        t = sample_token(logits, params, history=[0, 2], rng=rng)
        self.assertNotIn(t, (0, 3))

  def test_pos_inf_dominates_finite_and_nan(self):
    logits = np.array([np.nan, 100.0, np.inf, 50.0, np.inf], dtype=np.float32)
    # Greedy picks first +inf (index 2), NOT index 0 (NaN)
    self.assertEqual(sample_token(logits, SamplingParams(temperature=0.0)), 2)
    # Stochastic splits uniformly over +inf indices {2, 4}
    ids, probs = sampling_probs(logits, SamplingParams(temperature=1.0))
    prob_map = dict(zip(ids.tolist(), probs.tolist()))
    self.assertAlmostEqual(prob_map[2], 0.5, places=12)
    self.assertAlmostEqual(prob_map[4], 0.5, places=12)
    self.assertEqual(prob_map[0], 0.0)
    self.assertEqual(prob_map[1], 0.0)

    rng = make_rng(5)
    seen = {sample_token(logits, SamplingParams(temperature=1.0), rng=rng) for _ in range(100)}
    self.assertEqual(seen, {2, 4})

  def test_all_nan_or_all_neg_inf_no_crash(self):
    for arr in (
      np.array([np.nan, np.nan, np.nan], dtype=np.float32),
      np.array([-np.inf, -np.inf, -np.inf], dtype=np.float32),
    ):
      for params in (
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0),
        SamplingParams(temperature=1.0, top_k=2, top_p=0.9, min_p=0.1),
      ):
        tok = sample_token(arr, params, rng=make_rng(3))
        self.assertIn(tok, (0, 1, 2))

  def test_large_vocab_float64_normalization(self):
    # Full 200,058-token vocab (Inkling size) with flat-ish logits must never fail gen.choice sum check
    rng_data = make_rng(77)
    logits = rng_data.standard_normal(200058).astype(np.float32)
    rng = make_rng(88)
    for params in (
      SamplingParams(temperature=1.0),
      SamplingParams(temperature=0.8, top_p=0.95),
      SamplingParams(temperature=0.8, top_k=50, top_p=0.9, min_p=0.05),
    ):
      tok = sample_token(logits, params, rng=rng)
      self.assertTrue(0 <= tok < 200058)


# =============================================================================
# 7. Seeding & RNG Isolation Tests
# =============================================================================


class TestSamplerSeedingAndIsolation(unittest.TestCase):
  def test_reproducible_positive_zero_and_negative_seeds(self):
    logits = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5], dtype=np.float32)
    params = SamplingParams(temperature=1.0)
    for seed in (0, 42, -1, -999999999, 2**63 - 1):
      seq1 = [sample_token(logits, params, rng=r) for r in [make_rng(seed)] for _ in range(1)]
      r1, r2 = make_rng(seed), make_rng(seed)
      s1 = [sample_token(logits, params, rng=r1) for _ in range(30)]
      s2 = [sample_token(logits, params, rng=r2) for _ in range(30)]
      self.assertEqual(s1, s2)
      self.assertEqual(len(seq1), 1)

    # Negative and positive seeds produce distinct streams
    r_pos, r_neg = make_rng(42), make_rng(-42)
    self.assertNotEqual(
      [sample_token(logits, params, rng=r_pos) for _ in range(30)],
      [sample_token(logits, params, rng=r_neg) for _ in range(30)],
    )

  def test_standalone_params_seed_and_global_rng_isolation(self):
    logits = np.array([0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float32)
    np.random.seed(12345)
    before = np.random.get_state()[1].copy()

    # Calling sample_token without explicit rng uses params.seed deterministically
    p = SamplingParams(temperature=1.0, seed=777)
    t1 = sample_token(logits, p)
    t2 = sample_token(logits, p)
    self.assertEqual(t1, t2)

    after = np.random.get_state()[1]
    np.testing.assert_array_equal(before, after)


# =============================================================================
# 8. Engine Integration Tests (History Tracking, Concurrent Isolation, Cache)
# =============================================================================


class TestEngineSamplingIntegration(unittest.IsolatedAsyncioTestCase):
  async def test_engine_uses_device_sampling(self):
    class DeviceBackend(SyntheticLogitBackend):
      supports_device_sampling = True
      def sample_on_device(self, slot, params, history, rng):
        return 65 + len(history)

    backend = DeviceBackend(lambda slot, history: np.zeros(257, np.float32), slots=1)
    engine = Engine(backend, ram_cache_gb=0.0)
    try:
      params = SamplingParams(max_tokens=5, temperature=0.8, top_k=2, seed=42)
      async with asyncio.timeout(5):
        toks = [d.token_id async for d in engine.generate("req-1", backend.encode("hi"), params) if d.token_id is not None]
      self.assertEqual(toks, [67, 68, 69, 70, 71])
      self.assertEqual(backend.need_logits_calls, [False] * 5)
    finally:
      engine.close()

  async def test_engine_uses_fused_sampling(self):
    class FusedBackend(SyntheticLogitBackend):
      supports_device_sampling = True
      supports_fused_sampling = True
      def __init__(self):
        super().__init__(lambda slot, history: np.zeros(257, np.float32), slots=1)
        self.fused_calls = 0
      def head_step(self, slot, *, need_logits, sampling=None):
        self.need_logits_calls.append(need_logits)
        assert sampling is not None
        self.fused_calls += 1
        return 65 + len(sampling[1]), None
      def decode_step(self, slot_tokens, slot_positions, *, need_logits, run_head=True, sampling=None):
        if run_head:
          self.need_logits_calls.append(need_logits)
          assert sampling is not None and 0 in sampling
          self.fused_calls += 1
        for s, tok in slot_tokens.items(): self._slot_history[s].append(tok)
        return ({0: 65 + len(sampling[0][1])} if run_head else {}), None
      def sample_on_device(self, *args, **kwargs):
        raise AssertionError("fused backend must not trigger separate sample_on_device")

    backend = FusedBackend()
    engine = Engine(backend, ram_cache_gb=0.0)
    try:
      params = SamplingParams(max_tokens=5, temperature=0.8, top_k=2, seed=42)
      async with asyncio.timeout(5):
        toks = [d.token_id async for d in engine.generate("req-fused", backend.encode("hi"), params) if d.token_id is not None]
      self.assertEqual(toks, [67, 68, 69, 70, 71])
      self.assertEqual(backend.fused_calls, 5)
      self.assertEqual(backend.need_logits_calls, [False] * 5)
    finally:
      engine.close()


  async def test_prompt_and_generated_history_tracked_across_all_decode_steps(self):
    # Constant logits where 'A' (65) = 5.0, 'B' (66) = 4.0, 'C' (67) = 3.0, 'D' (68) = 2.0
    def constant_logits(slot: int, hist: list[int]) -> np.ndarray:
      l = np.full(257, -10.0, dtype=np.float32)
      l[65] = 5.0  # 'A'
      l[66] = 4.0  # 'B'
      l[67] = 3.0  # 'C'
      l[68] = 2.0  # 'D'
      return l

    backend = SyntheticLogitBackend(constant_logits, slots=2)
    engine = Engine(backend, ram_cache_gb=0.0)
    try:
      # Prompt contains 'A' (65). With presence_penalty=3.5 and temperature=0.0:
      # Step 0 (history=['A']): 'A' -> 1.5, 'B' -> 4.0 => picks 'B'
      # Step 1 (history=['A', 'B']): 'A' MUST STILL be penalized (1.5)! 'B' -> 0.5, 'C' -> 3.0 => picks 'C'!
      #   (OLD BUG: engine dropped prompt_ids on step 1, so 'A' became 5.0 and was wrongly picked!)
      # Step 2 (history=['A', 'B', 'C']): 'D' -> 2.0 > 'A'(1.5) > 'B'(0.5) > 'C'(-0.5) => picks 'D'!
      params = SamplingParams(max_tokens=3, temperature=0.0, presence_penalty=3.5)
      toks = []
      async for d in engine.generate("req-hist", [65], params):
        if d.token_id is not None:
          toks.append(d.token_id)
      self.assertEqual(toks, [66, 67, 68])
    finally:
      engine.close()

  async def test_prompt_history_preserved_across_prefix_cache_bridge_path(self):
    # Prompt length 20 (> block_size 16) saved to cache, then extended by 1 token (pos=20, mid-block -> bridge!)
    def constant_logits(slot: int, hist: list[int]) -> np.ndarray:
      l = np.full(257, -10.0, dtype=np.float32)
      l[65] = 5.0  # 'A' (in cached prefix)
      l[66] = 4.0  # 'B'
      l[67] = 3.0  # 'C'
      return l

    backend = SyntheticLogitBackend(constant_logits, slots=2)
    engine = Engine(backend, ram_cache_gb=0.1, min_cache_tokens=16)
    try:
      prompt1 = [65] + [90] * 19  # 20 tokens containing 'A' at index 0
      # Warm prefix cache
      async for _ in engine.generate("warm", prompt1, SamplingParams(max_tokens=1, temperature=0.0)):
        pass
      # Request 2 extends prompt1 by 1 token (hits cached 20-token prefix -> bridge at pos 20!)
      prompt2 = prompt1 + [91]
      toks = []
      async for d in engine.generate("hit", prompt2, SamplingParams(max_tokens=2, temperature=0.0, presence_penalty=3.5)):
        if d.token_id is not None:
          toks.append(d.token_id)
      # 'A' is in prompt2 -> penalized on step 0 AND step 1 -> generates 'B', 'C'
      self.assertEqual(toks, [66, 67])
    finally:
      engine.close()

  async def test_concurrent_requests_seed_and_history_isolation(self):
    # Flat-ish logits over 'a'..'j' (97..106)
    def flat_logits(slot: int, hist: list[int]) -> np.ndarray:
      l = np.full(257, -20.0, dtype=np.float32)
      for c in range(97, 107):
        l[c] = 1.0 + 0.05 * (c - 97)
      return l

    backend = SyntheticLogitBackend(flat_logits, slots=4)
    engine = Engine(backend, ram_cache_gb=0.0)
    try:
      async def run_one(rid: str, seed: int):
        out = []
        async for d in engine.generate(rid, [65, 66], SamplingParams(max_tokens=16, temperature=1.0, seed=seed)):
          if d.token_id is not None:
            out.append(d.token_id)
        return out

      # Run 4 concurrent requests: two with seed=42, one with seed=-42, one with seed=99
      r1, r2, r3, r4 = await asyncio.gather(
        run_one("c1", 42),
        run_one("c2", 42),
        run_one("c3", -42),
        run_one("c4", 99),
      )
      self.assertEqual(r1, r2)
      self.assertNotEqual(r1, r3)
      self.assertNotEqual(r1, r4)
    finally:
      engine.close()

  async def test_engine_logit_bias_overrides_greedy_argmax(self):
    def base_logits(slot: int, hist: list[int]) -> np.ndarray:
      l = np.full(257, -10.0, dtype=np.float32)
      l[65] = 5.0  # 'A' (raw argmax)
      l[66] = 1.0  # 'B'
      return l

    backend = SyntheticLogitBackend(base_logits, slots=2)
    engine = Engine(backend, ram_cache_gb=0.0)
    try:
      # Without bias: greedy fast path picks 'A' and need_logits=False
      toks_plain = [d.token_id async for d in engine.generate("p", [80], SamplingParams(max_tokens=2, temperature=0.0)) if d.token_id is not None]
      self.assertEqual(toks_plain, [65, 65])
      self.assertTrue(all(not nl for nl in backend.need_logits_calls))

      # With logit_bias={66: 10.0} and temperature=0.0: engine MUST request logits and emit 'B'
      backend.need_logits_calls.clear()
      toks_bias = [d.token_id async for d in engine.generate("b", [80], SamplingParams(max_tokens=2, temperature=0.0, logit_bias={66: 10.0})) if d.token_id is not None]
      self.assertEqual(toks_bias, [66, 66])
      self.assertTrue(all(backend.need_logits_calls))
    finally:
      engine.close()

  async def test_frequency_penalty_accumulates_prompt_and_generated_counts(self):
    # Logits: 'A'=6.0, 'B'=4.5
    def logits_fn(slot: int, hist: list[int]) -> np.ndarray:
      l = np.full(257, -10.0, dtype=np.float32)
      l[65] = 6.0  # 'A'
      l[66] = 4.5  # 'B'
      return l

    backend = SyntheticLogitBackend(logits_fn, slots=1)
    engine = Engine(backend, ram_cache_gb=0.0)
    try:
      # Prompt has 'A' once. frequency_penalty=1.0:
      # Step 0 (hist=[A]): A=5.0, B=4.5 -> picks A
      # Step 1 (hist=[A, A]): A=4.0, B=4.5 -> picks B
      # Step 2 (hist=[A, A, B]): A=4.0, B=3.5 -> picks A
      # Step 3 (hist=[A, A, B, A]): A=3.0, B=3.5 -> picks B
      toks = [
        d.token_id
        async for d in engine.generate("freq", [65], SamplingParams(max_tokens=4, temperature=0.0, frequency_penalty=1.0))
        if d.token_id is not None
      ]
      self.assertEqual(toks, [65, 66, 65, 66])
    finally:
      engine.close()

  async def test_mock_backend_smoke(self):
    backend = MockBackend(slots=2, reply_text="Hello!")
    engine = Engine(backend, ram_cache_gb=0.0)
    try:
      parts = [d.text async for d in engine.generate("m1", backend.encode("hi"), SamplingParams(max_tokens=16, temperature=0.0)) if d.text]
      self.assertEqual("".join(parts), "Hello!")
    finally:
      engine.close()


# =============================================================================
# 9. OpenAI HTTP Server Parameter Parsing, Validation, and Plumbing Tests
# =============================================================================


class TestServerSamplingPlumbing(unittest.IsolatedAsyncioTestCase):
  def test_parse_sampling_all_fields(self):
    body = {
      "max_tokens": 64,
      "temperature": 0.75,
      "top_p": 0.9,
      "top_k": 40,
      "min_p": 0.05,
      "repetition_penalty": 1.15,
      "presence_penalty": 0.4,
      "frequency_penalty": 0.2,
      "seed": -123,
      "stop": ["END", "STOP"],
      "stop_token_ids": [10, 20],
      "logit_bias": {"65": -100, "66": 12.5},
    }
    p = _parse_sampling(body)
    self.assertEqual(p.max_tokens, 64)
    self.assertAlmostEqual(p.temperature, 0.75)
    self.assertAlmostEqual(p.top_p, 0.9)
    self.assertEqual(p.top_k, 40)
    self.assertAlmostEqual(p.min_p, 0.05)
    self.assertAlmostEqual(p.repetition_penalty, 1.15)
    self.assertAlmostEqual(p.presence_penalty, 0.4)
    self.assertAlmostEqual(p.frequency_penalty, 0.2)
    self.assertEqual(p.seed, -123)
    self.assertEqual(p.stop, ["END", "STOP"])
    self.assertEqual(p.stop_token_ids, [10, 20])
    self.assertEqual(p.logit_bias, {65: -100.0, 66: 12.5})

  def test_parse_sampling_null_defaults_and_seed_zero(self):
    p = _parse_sampling({"max_tokens": None, "temperature": None, "top_p": None, "seed": 0, "stop": None, "logit_bias": None})
    self.assertEqual(p.max_tokens, 2048)
    self.assertEqual(p.temperature, 1.0)
    self.assertFalse(p.is_greedy)
    self.assertEqual(p.top_p, 1.0)
    self.assertEqual(p.seed, 0)
    self.assertEqual(p.stop, [])
    self.assertEqual(p.logit_bias, {})

  def test_parse_sampling_rejects_invalid_values(self):
    invalid_bodies = [
      {"repetition_penalty": 0.0},       # previously silently became 1.0!
      {"repetition_penalty": -1.0},      # previously flipped logit signs!
      {"temperature": -0.1},
      {"temperature": True},
      {"top_p": -0.01},
      {"top_p": 1.01},
      {"min_p": -0.1},
      {"min_p": 1.5},
      {"max_tokens": 0},
      {"max_tokens": -5},
      {"max_tokens": True},
      {"top_k": True},
      {"seed": False},
      {"stop": 123},
      {"stop": ["ok", 456]},
      {"logit_bias": "not-a-dict"},
      {"logit_bias": {"not_an_int": 1.0}},
      {"logit_bias": {"65": True}},
      {"presence_penalty": float("nan")},
      {"frequency_penalty": float("inf")},
    ]
    for bad in invalid_bodies:
      with self.subTest(body=bad):
        with self.assertRaises(ValueError):
          _parse_sampling(bad)

  async def _http_post(self, host: str, port: int, path: str, payload: Any) -> tuple[int, bytes]:
    raw = json.dumps(payload).encode("utf-8")
    reader, writer = await asyncio.open_connection(host, port)
    try:
      req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(raw)}\r\n"
        f"Connection: close\r\n\r\n"
      ).encode("ascii") + raw
      writer.write(req)
      await writer.drain()
      resp = await reader.read()
    finally:
      writer.close()
      await writer.wait_closed()
    head, _, body = resp.partition(b"\r\n\r\n")
    status = int(head.split(b" ", 2)[1])
    return status, body

  async def test_http_end_to_end_sampling_plumbing_and_validation(self):
    # Logits: 'A'=5, 'B'=4, 'C'=3, 'D'=2
    def logits_fn(slot: int, hist: list[int]) -> np.ndarray:
      l = np.full(257, -10.0, dtype=np.float32)
      l[65] = 5.0  # 'A'
      l[66] = 4.0  # 'B'
      l[67] = 3.0  # 'C'
      l[68] = 2.0  # 'D'
      return l

    backend = SyntheticLogitBackend(logits_fn, slots=2)
    engine = Engine(backend, ram_cache_gb=0.0)
    server = OpenAIServer(engine, host="127.0.0.1", port=0)
    host, port = await server.start()
    try:
      # 1. /v1/completions with logit_bias forcing 'D' (68)
      status, body = await self._http_post(host, port, "/v1/completions", {
        "prompt": "X",
        "max_tokens": 3,
        "temperature": 0.0,
        "logit_bias": {"68": 20.0},
      })
      self.assertEqual(status, 200)
      data = json.loads(body)
      self.assertEqual(data["choices"][0]["text"], "DDD")
      self.assertEqual(data["choices"][0]["finish_reason"], "length")

      # 2. /v1/completions with presence_penalty + prompt containing 'A' -> emits 'BCD'
      status, body = await self._http_post(host, port, "/v1/completions", {
        "prompt": "A",
        "max_tokens": 3,
        "temperature": 0.0,
        "presence_penalty": 3.5,
      })
      self.assertEqual(status, 200)
      self.assertEqual(json.loads(body)["choices"][0]["text"], "BCD")

      # 3. /v1/completions with stop sequence stopping after "BC" (when 'D' triggers stop)
      status, body = await self._http_post(host, port, "/v1/completions", {
        "prompt": "A",
        "max_tokens": 5,
        "temperature": 0.0,
        "presence_penalty": 3.5,
        "stop": "D",
      })
      self.assertEqual(status, 200)
      d_stop = json.loads(body)
      self.assertEqual(d_stop["choices"][0]["text"], "BC")
      self.assertEqual(d_stop["choices"][0]["finish_reason"], "stop")

      # 4. /v1/chat/completions with seed reproducibility & streaming SSE
      req_seeded = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 10,
        "temperature": 1.2,
        "top_k": 3,
        "top_p": 0.9,
        "min_p": 0.05,
        "seed": 314159,
      }
      st1, b1 = await self._http_post(host, port, "/v1/chat/completions", req_seeded)
      st2, b2 = await self._http_post(host, port, "/v1/chat/completions", req_seeded)
      self.assertEqual(st1, 200)
      self.assertEqual(st2, 200)
      txt1 = json.loads(b1)["choices"][0]["message"]["content"]
      txt2 = json.loads(b2)["choices"][0]["message"]["content"]
      self.assertEqual(txt1, txt2)
      self.assertEqual(len(txt1), 10)
      # top_k=3 on {A,B,C,D} must NEVER emit 'D'
      self.assertNotIn("D", txt1)

      # Streaming SSE with same seed produces exact same text
      st_s, b_s = await self._http_post(host, port, "/v1/chat/completions", {**req_seeded, "stream": True})
      self.assertEqual(st_s, 200)
      streamed = []
      for line in b_s.decode("utf-8").splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
          chunk = json.loads(line[6:])
          c = chunk["choices"][0]["delta"].get("content")
          if c:
            streamed.append(c)
      self.assertEqual("".join(streamed), txt1)

      # 5. Invalid repetition_penalty=0.0 returns HTTP 400 (not silently coerced to 1.0!)
      st_bad, b_bad = await self._http_post(host, port, "/v1/completions", {
        "prompt": "A",
        "repetition_penalty": 0.0,
      })
      self.assertEqual(st_bad, 400)
      self.assertIn("error", json.loads(b_bad))

      # 6. Invalid temperature=-1 returns HTTP 400
      st_bad2, _ = await self._http_post(host, port, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": -1.0,
      })
      self.assertEqual(st_bad2, 400)

      # 7. Streaming SSE validation errors return clean HTTP 400 (never 200 + appended 400!)
      st_empty, b_empty = await self._http_post(host, port, "/v1/completions", {
        "prompt": "",
        "stream": True,
      })
      self.assertEqual(st_empty, 400)
      self.assertNotIn(b"200 OK", b_empty)
      self.assertIn("error", json.loads(b_empty))

      st_over, b_over = await self._http_post(host, port, "/v1/completions", {
        "prompt": "A" * 600,
        "stream": True,
      })
      self.assertEqual(st_over, 400)
      self.assertIn("error", json.loads(b_over))

      # 8. Non-dict chat_template_kwargs / stream_options / non-list tools return 400 (not 500)
      for bad_chat in (
        {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": "bad"},
        {"messages": [{"role": "user", "content": "hi"}], "stream_options": ["bad"]},
        {"messages": [{"role": "user", "content": "hi"}], "tools": "bad"},
      ):
        st_b, _ = await self._http_post(host, port, "/v1/chat/completions", bad_chat)
        self.assertEqual(st_b, 400)

      # 9. Mixed-type token prompt list returns 400
      st_mix, _ = await self._http_post(host, port, "/v1/completions", {"prompt": [65, "bad"]})
      self.assertEqual(st_mix, 400)

      # 10. enable_thinking: null keeps thinking enabled (does not silently flip off)
      st_null_et, b_null_et = await self._http_post(host, port, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": None,
        "max_tokens": 3,
      })
      self.assertEqual(st_null_et, 200)
      self.assertIn("choices", json.loads(b_null_et))
    finally:
      await server.stop()
      engine.close()


# =============================================================================
# 10. Bug-Fix Regressions (Engine Close, U+FFFD, Final Stop Flush, SSD Cache, Parser)
# =============================================================================


class TestInfserverBugFixes(unittest.IsolatedAsyncioTestCase):
  async def test_engine_close_unblocks_waiting_generate(self):
    backend = MockBackend(slots=1, step_delay_s=0.05, reply_text="A" * 50)
    engine = Engine(backend, ram_cache_gb=0.0)

    async def consume():
      out = []
      async for d in engine.generate("c-close", backend.encode("hi"), SamplingParams(max_tokens=50)):
        out.append(d)
      return out

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.02)
    engine.close()
    with self.assertRaises(RuntimeError):
      await asyncio.wait_for(task, timeout=2.0)

  async def test_invalid_utf8_byte_does_not_stall_streaming(self):
    # Emit invalid UTF-8 byte 0x80 followed by 'H', 'i', '!', '!' (5 tokens)
    seq = [0x80, ord("H"), ord("i"), ord("!"), ord("!"), 256]

    def logits_fn(slot: int, hist: list[int]) -> np.ndarray:
      l = np.full(257, -10.0, dtype=np.float32)
      idx = max(0, len(hist) - 1)
      l[seq[min(idx, len(seq) - 1)]] = 10.0
      return l

    backend = SyntheticLogitBackend(logits_fn, slots=1)
    engine = Engine(backend, ram_cache_gb=0.0)
    try:
      chunks = [d.text async for d in engine.generate("utf8", [65], SamplingParams(max_tokens=10, temperature=0.0)) if d.text]
      self.assertGreaterEqual(len(chunks), 2)
      self.assertIn("Hi!!", "".join(chunks))
    finally:
      engine.close()

  async def test_final_flush_checks_stop_strings_on_length_limit(self):
    # Emits "AB" + "END" across 5 tokens; with max_tokens=5 and stop=["END"], must emit "AB" with finish_reason="stop"
    seq = list(b"ABEND")

    def logits_fn(slot: int, hist: list[int]) -> np.ndarray:
      l = np.full(257, -10.0, dtype=np.float32)
      idx = len(hist) - 1
      l[seq[min(idx, len(seq) - 1)]] = 10.0
      return l

    backend = SyntheticLogitBackend(logits_fn, slots=1)
    engine = Engine(backend, ram_cache_gb=0.0)
    try:
      parts = []
      finish = None
      async for d in engine.generate("stop-flush", [65], SamplingParams(max_tokens=5, temperature=0.0, stop=["END"])):
        if d.text: parts.append(d.text)
        if d.finish_reason is not None: finish = d.finish_reason
      self.assertEqual("".join(parts), "AB")
      self.assertEqual(finish, "stop")
    finally:
      engine.close()

  def test_ssd_corrupted_entry_size_mismatch_evicts_cleanly(self):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
      cache = TieredStateCache("test-tag", ram_bytes=0, ssd_dir=td, ssd_bytes=1 << 20)
      blob = StateBlob("test-tag", 16, (b"0123456789abcdef",))
      key = cache.put(list(range(16)), blob)
      self.assertEqual(cache.stats()["ssd_entries"], 1)
      # Corrupt the .bin file by truncating it
      (Path(td) / f"{key}.bin").write_bytes(b"short")
      res = cache.lookup_longest(list(range(20)))
      self.assertIsNone(res)
      st = cache.stats()
      self.assertEqual(st["ssd_entries"], 0)
      self.assertEqual(st["ssd_used_mb"], 0.0)
      self.assertFalse((Path(td) / f"{key}.bin").exists())

  def test_inkling_stream_parser_preserves_plain_text_with_tag_prefix(self):
    p = InklingStreamParser()
    c1, r1 = p.feed("hello <| world ")
    c2, r2 = p.feed("tail<")
    c3, r3, tc = p.finish()
    self.assertEqual(c1 + c2 + c3, "hello <| world tail<")
    self.assertEqual(r1 + r2 + r3, "")
    self.assertIsNone(tc)

    # Chat format with thinking + text still parses cleanly
    p2 = InklingStreamParser()
    ca, ra = p2.feed("<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>answer<|end_message|>")
    cb, rb, tc2 = p2.finish()
    self.assertEqual(ra + rb, "plan")
    self.assertEqual(ca + cb, "answer")
    self.assertIsNone(tc2)

  def test_chat_templates_qwen_and_inkling(self):
    q_think = format_qwen_chat([{"role": "user", "content": "hi"}], enable_thinking=True, add_generation_prompt=True)
    self.assertTrue(q_think.endswith("<|im_start|>assistant\n<think>\n"))
    q_nothink = format_qwen_chat([{"role": "user", "content": "hi"}], enable_thinking=False, add_generation_prompt=True)
    self.assertTrue(q_nothink.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
    q_nogen = format_qwen_chat([{"role": "user", "content": "hi"}], add_generation_prompt=False)
    self.assertNotIn("<|im_start|>assistant", q_nogen)

    ink = format_inkling_chat([{"role": "user", "content": "hi"}], enable_thinking=False)
    self.assertIn("Thinking effort level: 0", ink)
    self.assertIn("<|message_user|><|content_text|>hi<|end_message|>", ink)


# =============================================================================
# 11. Model Registry & Offline v4 Backend Lowering Tests
# =============================================================================


class TestInfserverModelsOffline(unittest.TestCase):
  def test_load_backend_mock_and_unknown(self):
    m = load_backend("mock", slots=2)
    self.assertEqual(m.model_id, "mock-bh")
    with self.assertRaises(ValueError):
      load_backend("does-not-exist")

  def test_qwen3_8_27b_backend_offline_emit_tp1_and_tp2(self):
    for tp in (1, 2):
      b = load_backend("qwen3.8-27b", tp=tp, max_ctx=128, layers=[0, 3], offline=True)
      self.assertEqual(b.model_id, "qwen3.8-27b")
      self.assertEqual(b.max_slots, 1)
      self.assertGreater(len(b._body_run.launches), 0)
      self.assertGreater(len(b._head_run.launches), 0)
      self.assertGreater(len(b._clear_run.launches), 0)
      self.assertEqual(b.plan_prefill_chunks(40), [16, 16, 8])
      b.close()

  def test_inkling_backend_offline_emit_tp1_and_tp2(self):
    for tp in (1, 2):
      b = load_backend("inkling-2-mini", tp=tp, max_ctx=128, offline=True)
      self.assertEqual(b.model_id, "inkling-2-mini")
      self.assertEqual(b.max_slots, 1)
      all_l = b._body_run.launches + b._head_run.launches + b._clear_run.launches
      peak = max(p.binary.l1_end for _, p in all_l)
      self.assertLessEqual(peak, b.model.l1_floor)
      self.assertEqual(b.plan_prefill_chunks(35), [16, 16, 3])
      b.close()

  def test_cli_parse_args(self):
    from infserver.__main__ import parse_args
    a1 = parse_args(["--model", "qwen3.8-27b", "--tp", "2", "--port", "8080"])
    self.assertEqual((a1.model, a1.tp, a1.port), ("qwen3.8-27b", 2, 8080))
    a2 = parse_args(["--model", "inkling-2-mini", "--tp", "2", "--bfp8"])
    self.assertTrue(a2.bfp8 and a2.tp == 2)


if __name__ == "__main__":
  unittest.main()
