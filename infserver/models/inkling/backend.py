"""Inkling 2 Mini v4 `ModelBackend` adapter for `infserver`.

Uses pre-compiled v4 `Queue`s for decode/prefill/head/reset (supporting TP=1 and TP=2
and optional `--bfp8`), token-by-token prefill until v4 chunked prefill kernels land, and
`Card.copy_host` state snapshots for 3-tier RAM/SSD prefix caching.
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
from infserver.models.inkling.model import Inkling2Mini, load_tokenizer
from infserver.templates import InklingStreamParser, format_inkling_chat

_BLOB_MAGIC = b"INKV"  # magic(4) + n_tokens(I) + n_blk(I) + payload_bytes(I)
_BLOB_HDR = struct.Struct("<4s3I")


class InklingBackend(ModelBackend):
  """Inkling 2 Mini backend wrapping v4 `Inkling2Mini`."""
  block_size = 16
  eos_token_ids = (200006, 199999)  # <|content_model_end_sampling|>, <|endoftext|>

  def __init__(
    self,
    *,
    tp: int = 1,
    bfp8_dense: bool = False,
    max_ctx: int = 2048,
    prefill_chunk_size: int = 16,
    tokenizer_path: str | Path | None = None,
    offline: bool = False,
    layers: list[int] | None = None,
  ):
    self.model_id = "inkling-2-mini"
    self.model_tag = f"inkling-2-mini:{'bfp8' if bfp8_dense else 'bf16'}:tp{tp}"
    self.max_slots = 1
    self.max_ctx = max_ctx
    self.prefill_chunk_size = max(1, int(prefill_chunk_size))
    self.offline = offline

    self._tok = self._load_tok(tokenizer_path, offline=offline)
    self.model = Inkling2Mini(
      max_ctx=max_ctx,
      layers=layers,
      head=True,
      offline=offline,
      tp=tp,
      bfp8_dense=bfp8_dense,
    )
    self.unpadded_vocab = int(self.model.cfg.get("unpadded_vocab_size", 200058))
    self._last_pos = 0

    self._x280_sampler: X280Sampler | None = None
    pos_p = Param("pos", "i", bounds=(0, max_ctx - 1))
    if offline:
      bg = Queue(stage="emit", l1_floor=self.model.l1_floor)
      self.model.body(bg, pos_p)
      self._body_run: Any = bg

      hg = Queue(stage="emit", l1_floor=bg.l1_floor)
      self.model.head(hg, pos_p)
      self._head_run: Any = hg
      self._decode_run: Any = None

      cg = Queue(stage="emit", l1_floor=hg.l1_floor)
      self.model.build_reset_caches(cg)
      self._clear_run: Any = cg
      self.model.l1_floor = cg.l1_floor
    else:
      self._x280_sampler = X280Sampler(self.model.ranks[0].dev)
      self.supports_device_sampling = True
      self.supports_fused_sampling = True
      logit_shards = [r.s.logits for r in self.model.ranks]

      bg = Queue(self.model.cluster)
      self.model.body(bg, pos_p)
      self._body_run = bg.compile()

      # Fused head + X280 sample (1-card or 2-card TP=2 via TT-link gather) in one graph.
      hg = Queue(self.model.cluster)
      self.model.head(hg, pos_p)
      self._x280_sampler.enqueue(hg, logit_shards, vocab_size=self.unpadded_vocab)
      self._head_run = hg.compile()

      # Single fused decode graph: body + head + [TP=2 gather] + X280 sample.
      dg = Queue(self.model.cluster)
      self.model.body(dg, pos_p)
      self.model.head(dg, pos_p)
      self._x280_sampler.enqueue(dg, logit_shards, vocab_size=self.unpadded_vocab)
      self._decode_run = dg.compile()

      cg = Queue(self.model.cluster)
      self.model.build_reset_caches(cg)
      self._clear_run = cg.compile()

  def close(self) -> None:
    if self._x280_sampler is not None:
      self._x280_sampler.close()
      self._x280_sampler = None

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
      [r.s.logits for r in self.model.ranks], params, history, rng,
      vocab_size=self.unpadded_vocab, cluster=self.model.cluster,
    )

  def _sample_patches(self, sampling: tuple[SamplingParams, Sequence[int], np.random.Generator] | None) -> dict[str, Any]:
    assert self._x280_sampler is not None
    if sampling is None:
      return self._x280_sampler.patches(SamplingParams(temperature=0.0))
    params, history, rng = sampling
    return self._x280_sampler.patches(params, history, rng)

  @staticmethod
  def _load_tok(tokenizer_path: str | Path | None, *, offline: bool):
    try:
      return load_tokenizer(tokenizer_path)
    except FileNotFoundError:
      if offline:
        return None
      raise

  # ---- Tokenization & Chat ----

  def encode(self, text: str) -> list[int]:
    assert self._tok is not None, "tokenizer unavailable in offline mode without tokenizer files"
    kind, tok = self._tok
    if kind == "hf":
      return tok.encode(text, add_special_tokens=False).ids
    return tok.encode(text, allowed_special="all")

  def decode(self, token_ids: Sequence[int]) -> str:
    assert self._tok is not None, "tokenizer unavailable in offline mode without tokenizer files"
    kind, tok = self._tok
    if kind == "hf":
      return tok.decode(list(token_ids), skip_special_tokens=False)
    return tok.decode(list(token_ids))

  def format_chat(
    self,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
    reasoning_effort: str | float | None = None,
    add_generation_prompt: bool = True,
  ) -> str:
    return format_inkling_chat(
      messages,
      tools=tools,
      enable_thinking=enable_thinking,
      reasoning_effort=reasoning_effort,
      add_generation_prompt=add_generation_prompt,
    )

  def make_stream_parser(self, *, enable_thinking: bool = True) -> StreamParser:
    return InklingStreamParser()

  def plan_prefill_chunks(self, n_tokens: int) -> list[int]:
    return plan_fixed_chunks(n_tokens, self.prefill_chunk_size)

  # ---- Hardware execution ----

  def _read_head(self, *, need_logits: bool) -> tuple[int, np.ndarray | None]:
    if need_logits:
      logits = np.concatenate([r.s.logits.numpy(raw=True).ravel() for r in self.model.ranks])[:self.unpadded_vocab]
      return safe_argmax(logits), logits
    return int(self.model.ranks[0].s.out.numpy(raw=True).ravel()[0]), None

  def clear_slot(self, slot: int) -> None:
    assert slot == 0
    self._clear_run.run(wait=True)
    self._last_pos = 0

  def prefill_chunk(self, slot: int, token_ids: Sequence[int], base: int) -> None:
    assert slot == 0
    if not token_ids: return
    self.model.write_tokens_at(base, token_ids)
    for offset in range(len(token_ids)):
      self._body_run.run({"pos": base + offset}, wait=True)
    self._last_pos = base + len(token_ids) - 1

  def head_step(
    self,
    slot: int,
    *,
    need_logits: bool,
    sampling: tuple[SamplingParams, Sequence[int], np.random.Generator] | None = None,
  ) -> tuple[int, np.ndarray | None]:
    assert slot == 0
    self._head_run.run({"pos": self._last_pos, **self._sample_patches(sampling)}, wait=True)
    if not need_logits and self._x280_sampler is not None:
      return self._x280_sampler.token(), None
    return self._read_head(need_logits=need_logits)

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
    self.model.write_tokens_at(pos, (tok,))
    self._last_pos = pos
    if not run_head:
      self._body_run.run({"pos": pos}, wait=True)
      return {}, None
    # Single fused graph: body + head + [TP=2 gather] + X280 sample.
    patch = {"pos": pos, **self._sample_patches(sampling.get(0) if sampling else None)}
    self._decode_run.run(patch, wait=True)
    if not need_logits and self._x280_sampler is not None:
      return {0: self._x280_sampler.token()}, None
    am, logits = self._read_head(need_logits=need_logits)
    return {0: am}, ({0: logits} if logits is not None else None)

  # ---- Prefix/Session State Save & Restore ----

  def _state_slices(self, rank_idx: int, n_blk: int) -> tuple[list[tuple[Any, int, int]], int]:
    """Collect DRAM slices for all stages on one rank: live KV blocks + 4-tap conv rings."""
    r = self.model.ranks[rank_idx]
    slices: list[tuple[Any, int, int]] = []
    total = 0
    blk_bytes = 2 * 8 * 16 * 16 * 2  # 2 (K,V) * 8 tiles * 256 bf16 * 2B = 8 KiB/block per head
    for p, i in self.model.stages():
      if (i, p) not in r.caches: continue
      c = r.caches[i, p]
      ctx_blk = c.kv.shape[1]
      take_blk = min(n_blk, ctx_blk)
      take = take_blk * blk_bytes
      if take > 0:
        for h in range(self.model.hkv):
          off = h * ctx_blk * blk_bytes
          slices.append((c.kv.mem, off, take))
          total += take
      for ring in (c.kv_ring, c.attn_ring, c.mlp_ring):
        slices.append((ring.mem, 0, ring.nbytes))
        total += ring.nbytes
    return slices, total

  def save_slot(self, slot: int, n_tokens: int) -> StateBlob:
    assert slot == 0
    n_blk = (n_tokens + self.block_size - 1) // self.block_size
    per_rank_slices = []
    per_rank_bufs = []
    for r_idx in range(len(self.model.ranks)):
      slices, payload = self._state_slices(r_idx, n_blk)
      buf = bytearray(_BLOB_HDR.size + payload)
      _BLOB_HDR.pack_into(buf, 0, _BLOB_MAGIC, n_tokens, n_blk, payload)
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
      raise ValueError(f"Inkling StateBlob rank count {len(blob.rank_blobs)} != tp {len(self.model.ranks)}")
    per_rank_slices = []
    per_rank_payloads = []
    for r_idx, raw in enumerate(blob.rank_blobs):
      magic, n_tokens, n_blk, payload = _BLOB_HDR.unpack_from(raw, 0)
      if magic != _BLOB_MAGIC:
        raise ValueError("Invalid Inkling StateBlob magic")
      slices, expected = self._state_slices(r_idx, n_blk)
      if payload != expected:
        raise ValueError(f"Inkling StateBlob size mismatch: {payload} != {expected}")
      per_rank_slices.append(slices)
      per_rank_payloads.append(memoryview(raw)[_BLOB_HDR.size:])
    scatter_h2d_ranks([r.dev for r in self.model.ranks], per_rank_slices, per_rank_payloads)
