"""Model backend contract and shared data types for infserver.

Adding a new model to infserver only requires subclassing `ModelBackend` and
registering it in `infserver/models/__init__.py`.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence
import numpy as np


@dataclass
class SamplingParams:
  max_tokens: int = 2048
  temperature: float = 1.0
  top_p: float = 1.0
  top_k: int = 0
  min_p: float = 0.0
  repetition_penalty: float = 1.0
  presence_penalty: float = 0.0
  frequency_penalty: float = 0.0
  seed: int | None = None
  stop: list[str] = field(default_factory=list)
  stop_token_ids: list[int] = field(default_factory=list)
  logit_bias: dict[int, float] = field(default_factory=dict)

  @property
  def is_greedy(self) -> bool:
    return (
      (self.temperature <= 0.0 or self.top_k == 1 or self.top_p <= 0.0)
      and self.repetition_penalty == 1.0
      and self.presence_penalty == 0.0
      and self.frequency_penalty == 0.0
      and not self.logit_bias
    )


@dataclass
class StateBlob:
  """Serialized per-slot model state (KV cache + any recurrent/conv state) across TP ranks."""
  model_tag: str
  n_tokens: int
  rank_blobs: tuple[bytes, ...]  # one raw byte buffer per TP rank

  @property
  def nbytes(self) -> int:
    return sum(len(b) for b in self.rank_blobs)


@dataclass
class TokenDelta:
  """Incremental output emitted by the engine for one streaming step."""
  token_id: int | None = None
  text: str = ""
  reasoning: str = ""
  tool_calls: list[dict[str, Any]] | None = None
  finish_reason: str | None = None
  prompt_tokens: int = 0
  cached_tokens: int = 0
  completion_tokens: int = 0


class StreamParser(ABC):
  """Optional incremental parser that splits raw decoded text into content / reasoning / tool_calls."""
  def feed(self, text: str) -> tuple[str, str]:
    """Return (content_delta, reasoning_delta) for newly decoded text."""
    return text, ""

  def finish(self) -> tuple[str, str, list[dict[str, Any]] | None]:
    """Flush any buffered text and return (content_delta, reasoning_delta, tool_calls)."""
    return "", "", None


class ModelBackend(ABC):
  """Minimal hardware backend interface shared by all Blackhole models.

  Models expose `max_slots` concurrent sequence slots (1 for single-slot models,
  up to 16 for batched models) and chunked prefill aligned to `block_size` tokens.
  """
  model_id: str
  model_tag: str          # unique cache namespace (model + quantization + tp)
  max_slots: int
  max_ctx: int
  block_size: int = 16
  eos_token_ids: tuple[int, ...] = ()
  supports_device_sampling: bool = False
  supports_fused_sampling: bool = False

  @abstractmethod
  def encode(self, text: str) -> list[int]: ...

  @abstractmethod
  def decode(self, token_ids: Sequence[int]) -> str: ...

  def format_chat(
    self,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
    reasoning_effort: str | float | None = None,
    add_generation_prompt: bool = True,
  ) -> str:
    """Render OpenAI chat messages into a prompt string."""
    parts = [f"{m.get('role', 'user')}: {m.get('content') or ''}\n" for m in messages]
    if add_generation_prompt: parts.append("assistant:")
    return "".join(parts)

  def make_stream_parser(self, *, enable_thinking: bool = True) -> StreamParser:
    return _PlainParser()

  def plan_prefill_chunks(self, n_tokens: int) -> list[int]:
    """Return chunk sizes summing to `n_tokens` for chunked prefill."""
    return [n_tokens] if n_tokens > 0 else []

  @abstractmethod
  def clear_slot(self, slot: int) -> None:
    """Reset recurrent/conv state for `slot` without disturbing other active slots."""

  @abstractmethod
  def prefill_chunk(self, slot: int, token_ids: Sequence[int], base: int) -> None:
    """Run one chunked prefill pass for `slot` at 16-aligned `base` (`len(token_ids) >= 1`).

    Must leave the final live token's hidden state ready for `head_step(slot, ...)`.
    """

  @abstractmethod
  def head_step(self, slot: int, *, need_logits: bool) -> tuple[int, np.ndarray | None]:
    """Run LM head on `slot`'s last prefill hidden state.

    Returns `(argmax_token, logits_f32_or_None)`.
    """

  @abstractmethod
  def decode_step(
    self,
    slot_tokens: dict[int, int],
    slot_positions: dict[int, int],
    *,
    need_logits: bool,
    run_head: bool = True,
  ) -> tuple[dict[int, int], dict[int, np.ndarray] | None]:
    """Run one batched decode step for all slots in `slot_tokens`.

    When `run_head=False` (used to bridge non-block-aligned prefix tails), skips LM head
    and returns `({}, None)`.
    """

  def sample_on_device(
    self,
    slot: int,
    params: SamplingParams,
    history: Sequence[int],
    rng: np.random.Generator,
  ) -> int | None:
    """Optional on-chip sampler (e.g., X280 L2CPU) avoiding host logits D2H copy."""
    return None

  @abstractmethod
  def save_slot(self, slot: int, n_tokens: int) -> StateBlob:
    """Snapshot `slot`'s device state (live KV blocks + recurrent/conv state) to host bytes."""

  @abstractmethod
  def load_slot(self, slot: int, blob: StateBlob) -> None:
    """Restore a previously saved `StateBlob` into device `slot`."""

  def close(self) -> None:
    pass


class _PlainParser(StreamParser):
  pass
