"""Deterministic multi-slot mock backend for offline testing of infserver (no hardware required)."""
from __future__ import annotations
import struct, time
from typing import Any, Sequence
import numpy as np
from infserver.backend import ModelBackend, StateBlob, StreamParser
from infserver.templates import QwenStreamParser, format_qwen38_chat


class MockBackend(ModelBackend):
  """Byte-level mock backend (vocab=259: 0..255 UTF-8 bytes, 256=EOS, 257=<think>, 258=</think>).

  Simulates multi-slot KV + recurrent hash state so continuous batching, chunked prefill,
  prefix-cache save/load/bridge, sampling, and HTTP/SSE streaming can be verified deterministically.
  """
  block_size = 16
  eos_token_ids = (256,)

  def __init__(self, *, slots: int = 4, max_ctx: int = 4096, step_delay_s: float = 0.0,
               reply_text: str = "Hello from Blackhole infserver!"):
    self.model_id = "mock-bh"
    self.model_tag = f"mock:slots{slots}"
    self.max_slots = slots
    self.max_ctx = max_ctx
    self.step_delay_s = step_delay_s
    self._reply_bytes = list(reply_text.encode("utf-8"))
    self._slot_history: list[list[int]] = [[] for _ in range(slots)]
    self._slot_step: list[int] = [0] * slots
    self.prefill_calls = 0
    self.decode_calls = 0
    self.save_calls = 0
    self.load_calls = 0

  def encode(self, text: str) -> list[int]:
    return list(text.encode("utf-8"))

  def decode(self, token_ids: Sequence[int]) -> str:
    raw = bytes(t for t in token_ids if 0 <= t < 256)
    return raw.decode("utf-8", errors="replace")

  def format_chat(
    self,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
    reasoning_effort: str | float | None = None,
    add_generation_prompt: bool = True,
  ) -> str:
    return format_qwen38_chat(
      messages,
      tools=tools,
      enable_thinking=enable_thinking,
      reasoning_effort=reasoning_effort,
      add_generation_prompt=add_generation_prompt,
    )

  def make_stream_parser(self, *, enable_thinking: bool = True) -> StreamParser:
    return QwenStreamParser(enable_thinking=enable_thinking)

  def plan_prefill_chunks(self, n_tokens: int) -> list[int]:
    chunks, rem = [], n_tokens
    while rem > 0:
      take = min(64, rem)
      chunks.append(take)
      rem -= take
    return chunks

  def _next_logits(self, slot: int) -> tuple[int, np.ndarray]:
    idx = self._slot_step[slot]
    self._slot_step[slot] += 1
    tok = self._reply_bytes[idx] if idx < len(self._reply_bytes) else 256
    logits = np.full(259, -10.0, dtype=np.float32)
    logits[tok] = 10.0
    logits[(tok + 1) % 256] = 2.0
    return tok, logits

  def clear_slot(self, slot: int) -> None:
    self._slot_history[slot] = []
    self._slot_step[slot] = 0

  def prefill_chunk(self, slot: int, token_ids: Sequence[int], base: int) -> None:
    assert base == len(self._slot_history[slot]), f"mock base mismatch: {base} != {len(self._slot_history[slot])}"
    self.prefill_calls += 1
    self._slot_history[slot].extend(token_ids)
    self._slot_step[slot] = 0
    if self.step_delay_s > 0: time.sleep(self.step_delay_s)

  def head_step(self, slot: int, *, need_logits: bool) -> tuple[int, np.ndarray | None]:
    tok, logits = self._next_logits(slot)
    return tok, (logits if need_logits else None)

  def decode_step(
    self,
    slot_tokens: dict[int, int],
    slot_positions: dict[int, int],
    *,
    need_logits: bool,
    run_head: bool = True,
  ) -> tuple[dict[int, int], dict[int, np.ndarray] | None]:
    self.decode_calls += 1
    if self.step_delay_s > 0: time.sleep(self.step_delay_s)
    am: dict[int, int] = {}
    lm: dict[int, np.ndarray] = {}
    for s, tok in slot_tokens.items():
      p = slot_positions[s]
      assert p == len(self._slot_history[s]), f"mock decode pos mismatch on slot {s}: {p} != {len(self._slot_history[s])}"
      self._slot_history[s].append(tok)
      if run_head:
        nxt, logits = self._next_logits(s)
        am[s] = nxt
        if need_logits: lm[s] = logits
    return am, (lm if (run_head and need_logits) else None)

  def save_slot(self, slot: int, n_tokens: int) -> StateBlob:
    self.save_calls += 1
    hist = self._slot_history[slot][:n_tokens]
    raw = struct.pack(f"<I{len(hist)}i", len(hist), *hist)
    return StateBlob(self.model_tag, n_tokens, (raw,))

  def load_slot(self, slot: int, blob: StateBlob) -> None:
    self.load_calls += 1
    raw = blob.rank_blobs[0]
    (n,) = struct.unpack_from("<I", raw, 0)
    self._slot_history[slot] = list(struct.unpack_from(f"<{n}i", raw, 4))
    self._slot_step[slot] = 0
