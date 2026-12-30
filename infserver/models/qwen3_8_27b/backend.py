"""Qwen 3.8 27B v4 `ModelBackend` adapter for `infserver`.

Uses pre-compiled zero-reallocation v4 `Queue`s for decode/prefill/head/reset,
token-by-token prefill (simple & exact until dedicated v4 prefill kernels land),
and `Card.copy_host` state snapshots for 3-tier RAM/SSD prefix caching across TP=1/2.
"""
from __future__ import annotations
import struct
from pathlib import Path
from typing import Any, Sequence
import numpy as np
from tinybh.runtime import Param, Queue
from infserver.x280 import X280Sampler
from infserver.backend import ModelBackend, SamplingParams, StateBlob, StreamParser
from infserver.models.common import (
  gather_d2h_ranks,
  plan_fixed_chunks,
  safe_argmax,
  scatter_h2d_ranks,
)
from infserver.models.qwen3_8_27b.kernels import DEFAULT_WEIGHTS, VOCAB, WEIGHTS_ROOT, is_full_attn
from infserver.models.qwen3_8_27b.model import Qwen3_8_27B
from infserver.templates import QwenStreamParser, format_qwen_chat

_BLOB_MAGIC = b"Q38V"  # magic(4) + n_tokens(I) + n_blk(I) + conv_bytes(I) + s_bytes(I) + kv_bytes(I)
_BLOB_HDR = struct.Struct("<4s5I")


class Qwen3_8_27BBackend(ModelBackend):
  """Qwen 3.8 27B backend wrapping v4 `Qwen3_8_27B`."""
  block_size = 16
  eos_token_ids = (248046, 248044)  # <|im_end|>, <|endoftext|>

  def __init__(
    self,
    *,
    tp: int = 2,
    max_ctx: int = 4096,
    weights_name: str = DEFAULT_WEIGHTS,
    tokenizer_path: str | Path | None = None,
    prefill_chunk_size: int = 16,
    offline: bool = False,
    layers: list[int] | None = None,
  ):
    self.model_id = "qwen3.8-27b"
    self.model_tag = f"qwen3.8-27b:{weights_name}:tp{tp}"
    self.max_slots = 1
    self.max_ctx = max_ctx
    self.prefill_chunk_size = max(1, int(prefill_chunk_size))
    self.offline = offline

    self._tok = self._load_tokenizer(tokenizer_path, offline=offline)
    self.model = Qwen3_8_27B(
      tp=tp,
      max_ctx=max_ctx,
      weights_name=weights_name,
      layers=layers,
      head=True,
      offline=offline,
    )
    self._gdn_layers = [i for i in self.model.layer_ids if not is_full_attn(i)]
    self._full_layers = [i for i in self.model.layer_ids if is_full_attn(i)]

    tok_p = Param("tok", "i", bounds=(0, VOCAB - 1))
    pos_p = Param("pos", "i", bounds=(0, max_ctx - 1))

    self._x280_sampler: X280Sampler | None = None
    self._decode_scratch: list[Any] = []
    self._decode_logits: list[Any] = []
    if offline:
      bg = Queue(stage="emit")
      self._body_scratch = self.model.build_decode_body(bg, tok_p, pos_p)
      self._body_run: Any = bg

      hg = Queue(stage="emit")
      self._logit_bufs, self._head_scratch = self.model.build_head(hg)
      self._head_run: Any = hg
      self._decode_run: Any = None

      cg = Queue(stage="emit")
      self.model.build_reset_caches(cg)
      self._clear_run: Any = cg
    else:
      self._x280_sampler = X280Sampler(self.model.ranks[0].dev)
      self.supports_device_sampling = True
      self.supports_fused_sampling = True

      bg = Queue(self.model.cluster)
      self._body_scratch = self.model.build_decode_body(bg, tok_p, pos_p)
      self._body_run = bg.compile()

      # Fused head + X280 sample (1-card or 2-card TP=2 via TT-link gather) in one graph.
      hg = Queue(self.model.cluster)
      self._logit_bufs, self._head_scratch = self.model.build_head(hg)
      self._x280_sampler.enqueue(hg, self._logit_bufs, vocab_size=VOCAB)
      self._head_run = hg.compile(outputs=self._logit_bufs)

      # Fused body + head + X280 sample in one single decode graph (zero extra host round-trips).
      dg = Queue(self.model.cluster)
      b_scr = self.model.build_decode_body(dg, tok_p, pos_p)
      d_logits, h_scr = self.model.build_head(dg)
      self._x280_sampler.enqueue(dg, d_logits, vocab_size=VOCAB)
      self._decode_logits, self._decode_scratch = d_logits, b_scr + h_scr
      self._decode_run = dg.compile(outputs=d_logits)

      cg = Queue(self.model.cluster)
      self.model.build_reset_caches(cg)
      self._clear_run = cg.compile()

  @staticmethod
  def _load_tokenizer(tokenizer_path: str | Path | None, *, offline: bool):
    tok_file = Path(tokenizer_path) if tokenizer_path else (WEIGHTS_ROOT / "bf16/tokenizer.json")
    if tok_file.exists():
      from tokenizers import Tokenizer
      return Tokenizer.from_file(str(tok_file))
    if offline:
      return None
    raise FileNotFoundError(f"Qwen 3.8 27B tokenizer not found: {tok_file}")

  def close(self) -> None:
    if self._x280_sampler is not None:
      self._x280_sampler.close()
      self._x280_sampler = None
    if self.offline: return
    for b in (*self._body_scratch, *self._head_scratch, *self._logit_bufs, *self._decode_scratch, *self._decode_logits):
      b.free()
    self._body_scratch = []
    self._head_scratch = []
    self._logit_bufs = []
    self._decode_scratch = []
    self._decode_logits = []

  # ---- Tokenization & Chat ----

  def encode(self, text: str) -> list[int]:
    assert self._tok is not None, "tokenizer unavailable in offline mode without tokenizer.json"
    return self._tok.encode(text, add_special_tokens=False).ids

  def decode(self, token_ids: Sequence[int]) -> str:
    assert self._tok is not None, "tokenizer unavailable in offline mode without tokenizer.json"
    return self._tok.decode(list(token_ids), skip_special_tokens=False)

  def format_chat(
    self,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
    reasoning_effort: str | float | None = None,
    add_generation_prompt: bool = True,
  ) -> str:
    return format_qwen_chat(
      messages,
      tools=tools,
      enable_thinking=enable_thinking,
      reasoning_effort=reasoning_effort,
      add_generation_prompt=add_generation_prompt,
    )

  def make_stream_parser(self, *, enable_thinking: bool = True) -> StreamParser:
    return QwenStreamParser(enable_thinking=enable_thinking)

  def plan_prefill_chunks(self, n_tokens: int) -> list[int]:
    return plan_fixed_chunks(n_tokens, self.prefill_chunk_size)

  # ---- Hardware execution ----

  def clear_slot(self, slot: int) -> None:
    assert slot == 0
    self._clear_run.run(wait=True)

  def prefill_chunk(self, slot: int, token_ids: Sequence[int], base: int) -> None:
    assert slot == 0
    for offset, tid in enumerate(token_ids):
      self._body_run.run({"tok": int(tid), "pos": base + offset}, wait=True)

  def sample_on_device(
    self,
    slot: int,
    params: SamplingParams,
    history: Sequence[int],
    rng: np.random.Generator,
  ) -> int | None:
    if self._x280_sampler is None:
      return None
    assert slot == 0
    return self._x280_sampler.sample_buffer(
      self._logit_bufs, params, history, rng, vocab_size=VOCAB, cluster=self.model.cluster
    )

  def _sample_patches(self, sampling: tuple[SamplingParams, Sequence[int], np.random.Generator] | None) -> dict[str, Any]:
    assert self._x280_sampler is not None
    if sampling is None:
      return self._x280_sampler.patches(SamplingParams(temperature=0.0))
    params, history, rng = sampling
    return self._x280_sampler.patches(params, history, rng)

  def head_step(
    self,
    slot: int,
    *,
    need_logits: bool,
    sampling: tuple[SamplingParams, Sequence[int], np.random.Generator] | None = None,
  ) -> tuple[int, np.ndarray | None]:
    assert slot == 0
    self._head_run.run(self._sample_patches(sampling), wait=True)
    tok = self._x280_sampler.token() if self._x280_sampler is not None else 0
    if not need_logits and self._x280_sampler is not None:
      return tok, None
    logits = self.model.read_logits(self._logit_bufs)[:VOCAB]
    return (tok if self._x280_sampler is not None else safe_argmax(logits)), (logits if need_logits else None)

  def decode_step(
    self,
    slot_tokens: dict[int, int],
    slot_positions: dict[int, int],
    *,
    need_logits: bool,
    run_head: bool = True,
    sampling: dict[int, tuple[SamplingParams, Sequence[int], np.random.Generator]] | None = None,
  ) -> tuple[dict[int, int], dict[int, np.ndarray] | None]:
    tok = slot_tokens[0]
    pos = slot_positions[0]
    if not run_head:
      self._body_run.run({"tok": int(tok), "pos": int(pos)}, wait=True)
      return {}, None
    # Single fused graph: embed -> 64 layers -> rmsnorm -> lm_head -> [TP=2 gather] -> X280 sample.
    patch = {"tok": int(tok), "pos": int(pos), **self._sample_patches(sampling.get(0) if sampling else None)}
    self._decode_run.run(patch, wait=True)
    out_tok = self._x280_sampler.token() if self._x280_sampler is not None else 0
    if not need_logits and self._x280_sampler is not None:
      return {0: out_tok}, None
    logits = self.model.read_logits(self._decode_logits)[:VOCAB]
    return {0: (out_tok if self._x280_sampler is not None else safe_argmax(logits))}, ({0: logits} if need_logits else None)

  # ---- Prefix/Session State Save & Restore ----

  def _state_slices(self, rank_idx: int, n_blk: int) -> tuple[list[tuple[Any, int, int]], int, int, int]:
    r = self.model.ranks[rank_idx]
    slices: list[tuple[Any, int, int]] = []

    conv_bytes = 0
    for i in self._gdn_layers:
      buf = r.caches[i].conv
      slices.append((buf.mem, 0, buf.nbytes))
      conv_bytes += buf.nbytes

    s_bytes = 0
    for i in self._gdn_layers:
      buf = r.caches[i].S
      slices.append((buf.mem, 0, buf.nbytes))
      s_bytes += buf.nbytes

    kv_bytes = 0
    if n_blk > 0:
      for i in self._full_layers:
        c = r.caches[i]
        take = n_blk * (c.k.nbytes // self.model.max_blk)
        slices.append((c.k.mem, 0, take))
        slices.append((c.v.mem, 0, take))
        kv_bytes += 2 * take

    return slices, conv_bytes, s_bytes, kv_bytes

  def save_slot(self, slot: int, n_tokens: int) -> StateBlob:
    assert slot == 0
    n_blk = (n_tokens + self.block_size - 1) // self.block_size
    per_rank_slices = []
    per_rank_bufs = []
    for r_idx in range(len(self.model.ranks)):
      slices, conv_b, s_b, kv_b = self._state_slices(r_idx, n_blk)
      buf = bytearray(_BLOB_HDR.size + conv_b + s_b + kv_b)
      _BLOB_HDR.pack_into(buf, 0, _BLOB_MAGIC, n_tokens, n_blk, conv_b, s_b, kv_b)
      per_rank_slices.append(slices)
      per_rank_bufs.append(buf)
    gather_d2h_ranks(
      [r.dev for r in self.model.ranks],
      per_rank_slices,
      [memoryview(b)[_BLOB_HDR.size:] for b in per_rank_bufs],
    )
    return StateBlob(self.model_tag, n_tokens, tuple(bytes(b) for b in per_rank_bufs))

  def load_slot(self, slot: int, blob: StateBlob) -> None:
    assert slot == 0
    if len(blob.rank_blobs) != len(self.model.ranks):
      raise ValueError(f"StateBlob rank count {len(blob.rank_blobs)} != tp {len(self.model.ranks)}")
    per_rank_slices = []
    per_rank_payloads = []
    for r_idx, raw in enumerate(blob.rank_blobs):
      magic, n_tokens, n_blk, conv_b, s_b, kv_b = _BLOB_HDR.unpack_from(raw, 0)
      if magic != _BLOB_MAGIC:
        raise ValueError("Invalid Qwen3.8-27B StateBlob magic")
      slices, e_conv, e_s, e_kv = self._state_slices(r_idx, n_blk)
      if (conv_b, s_b, kv_b) != (e_conv, e_s, e_kv):
        raise ValueError(f"StateBlob size mismatch: got {(conv_b, s_b, kv_b)} vs expected {(e_conv, e_s, e_kv)}")
      per_rank_slices.append(slices)
      per_rank_payloads.append(memoryview(raw)[_BLOB_HDR.size:])
    scatter_h2d_ranks([r.dev for r in self.model.ranks], per_rank_slices, per_rank_payloads)
