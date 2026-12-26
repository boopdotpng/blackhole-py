"""Inkling 2 Mini (looped MoE transformer) backend for infserver.

Features:
- Wires in chunked prefill (`examples.inkling_prefill.Prefill`) alongside decode (`examples.inkling.Inkling2Mini`)
- Greedy fast-path (`s.out`) + full FP32 logits (`s.logits`, already materialized by `unembed`) for sampling
- Reusable pinned DMA (`DMACopier`) for token inputs, logits, and prefix-trimmed KV + 4-tap sconv ring snapshots
- Ready for batched Inkling slots when multi-slot kernels land (`slots=1` today, scales transparently)
"""
from __future__ import annotations
import struct
from pathlib import Path
from typing import Any, Sequence
import numpy as np
from tinybh import CommandGraph, DMACopier, Mut, Param, Spec, Tensor, core, dst, kernel, noc, pack, shard
from examples.inkling import CORES, WEIGHTS, Inkling2Mini
from examples.inkling_prefill import Prefill
from infserver.backend import ModelBackend, StateBlob, StreamParser
from infserver.templates import InklingStreamParser, format_inkling_chat

_BLOB_MAGIC = b"INK2"  # magic(4) + n_tokens(I) + n_blk(I) + payload_bytes(I)
_BLOB_HDR = struct.Struct("<4s3I")


@kernel(cores=CORES)
def zero_buf_inkling(out:Mut[Spec]):
  """Zero any dense tiled FP32 tensor in place."""
  tiles = out.flatten().as_faces(rows=16).chunk(4)
  z = pack(dst.alloc(tiles[0].spec))
  for i in shard(tiles.tiles[0]): noc.write(z, to=tiles[i])


class InklingBackend(ModelBackend):
  """Inkling 2 Mini backend wrapping `Inkling2Mini` + `Prefill`."""
  block_size = 16
  eos_token_ids = (200006, 199999)  # <|content_model_end_sampling|>, <|endoftext|>

  def __init__(
    self,
    *,
    max_ctx: int = 8192,
    prefill_chunks: tuple[int, ...] = (64, 256),
    tokenizer_path: str | Path | None = None,
    bounce_mb: int = 64,
    offline: bool = False,
    layers: list[int] | None = None,
  ):
    self.model_id = "inkling-2-mini"
    self.model_tag = "inkling2mini:bfp4_8"
    self.max_slots = 1
    self.max_ctx = max_ctx
    self.offline = offline
    self.prefill_chunks = tuple(sorted(set(prefill_chunks)))
    assert all(c > 0 and c % 16 == 0 for c in self.prefill_chunks)

    self._tok = self._load_tokenizer(tokenizer_path)
    self.model = Inkling2Mini(max_ctx=max_ctx, layers=layers, head=True, offline=offline)
    self.unpadded_vocab = int(self.model.cfg.get("unpadded_vocab_size", 200058))

    # Build chunked Prefill graphs + decode body & head graphs once at startup
    self._prefills: dict[int, Prefill] = {}
    self._pre_runs: dict[int, Any] = {}
    for sz in self.prefill_chunks:
      pf = Prefill(self.model, sz)
      self._prefills[sz] = pf
      g = CommandGraph(l1_limit=self.model.l1_floor) if offline else CommandGraph()
      pf.body(g, Param("pos", "i"), Param("live", "i"))
      self._pre_runs[sz] = g if offline else g.compile()

    g_body = CommandGraph(l1_limit=self.model.l1_floor) if offline else CommandGraph()
    self.model.body(g_body, Param("pos", "i"))
    self._body_run = g_body if offline else g_body.compile()

    g_head = CommandGraph(l1_limit=self.model.l1_floor) if offline else CommandGraph()
    self.model.head(g_head, Param("pos", "i"))
    self._head_run = g_head if offline else g_head.compile()

    # Clear all 4-tap conv rings in place without reallocating DRAM
    g_clr = CommandGraph(l1_limit=self.model.l1_floor) if offline else CommandGraph()
    for p, i in self.model.stages():
      if (i, p) not in self.model.caches: continue
      c = self.model.caches[i, p]
      g_clr.launch(zero_buf_inkling, c.kv_ring)
      g_clr.launch(zero_buf_inkling, c.attn_ring)
      g_clr.launch(zero_buf_inkling, c.mlp_ring)
    self._clear_run = g_clr if offline else g_clr.compile()

    self._copier = None if offline else DMACopier(self.model.s.tokens.card, bounce_bytes=bounce_mb << 20)
    self._out_np = np.empty((1, 1, 1, 16), dtype=np.int32)
    self._logits_np = np.empty(self.model.s.logits.shape, dtype=np.float32)
    self._last_pos = 0

  @staticmethod
  def _load_tokenizer(tokenizer_path: str | Path | None):
    tok_json = Path(tokenizer_path) if tokenizer_path else (WEIGHTS / "nvfp4/tokenizer.json")
    if tok_json.exists():
      from tokenizers import Tokenizer
      return ("hf", Tokenizer.from_file(str(tok_json)))
    from examples.inkling import load_tokenizer
    return ("tiktoken", load_tokenizer())

  def close(self):
    if self._copier is not None:
      self._copier.close()
      self._copier = None

  # ---- Tokenization & Chat ----

  def encode(self, text: str) -> list[int]:
    kind, tok = self._tok
    if kind == "hf": return tok.encode(text, add_special_tokens=False).ids
    return tok.encode(text, allowed_special="all")

  def decode(self, token_ids: Sequence[int]) -> str:
    kind, tok = self._tok
    if kind == "hf": return tok.decode(list(token_ids), skip_special_tokens=False)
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
    chunks, rem = [], n_tokens
    desc = sorted(self.prefill_chunks, reverse=True)
    while rem > 0:
      b = self.prefill_chunks[0]
      for cand in desc:
        if rem >= cand // 2:
          b = cand
          break
      live = min(b, rem)
      chunks.append(live)
      rem -= live
    return chunks

  # ---- Hardware execution ----

  def _pick_chunk_size(self, live: int) -> int:
    for b in self.prefill_chunks:
      if b >= live: return b
    return self.prefill_chunks[-1]

  def _write_tokens_at(self, base: int, token_ids: Sequence[int]):
    assert self._copier is not None
    arr = np.repeat(np.asarray(token_ids, dtype=np.int32)[:, None], 16, axis=1)
    self._copier.h2d(self.model.s.tokens.mem, memoryview(arr).cast("B"), offset=base * 64, wait=True)

  def _read_head(self, *, need_logits: bool) -> tuple[int, np.ndarray | None]:
    assert self._copier is not None
    if need_logits:
      self._copier.d2h(self.model.s.logits.mem, memoryview(self._logits_np))
      logits = self._logits_np.ravel()[:self.unpadded_vocab].copy()
      am = int(np.argmax(logits))
      if np.isnan(logits[am]):
        am = int(np.argmax(np.where(np.isnan(logits), -np.inf, logits)))
      return am, logits
    self._copier.d2h(self.model.s.out.mem, memoryview(self._out_np))
    return int(self._out_np.ravel()[0]), None

  def clear_slot(self, slot: int) -> None:
    assert slot == 0
    self._clear_run.run(wait=True)

  def prefill_chunk(self, slot: int, token_ids: Sequence[int], base: int) -> None:
    assert slot == 0
    live = len(token_ids)
    sz = self._pick_chunk_size(live)
    self._write_tokens_at(base, token_ids)
    self._pre_runs[sz].run({"pos": base, "live": live}, wait=True)
    self._last_pos = base + live - 1

  def head_step(self, slot: int, *, need_logits: bool) -> tuple[int, np.ndarray | None]:
    assert slot == 0
    self._head_run.run({"pos": self._last_pos}, wait=True)
    return self._read_head(need_logits=need_logits)

  def decode_step(
    self,
    slot_tokens: dict[int, int],
    slot_positions: dict[int, int],
    *,
    need_logits: bool,
    run_head: bool = True,
  ) -> tuple[dict[int, int], dict[int, np.ndarray] | None]:
    tok = slot_tokens[0]
    pos = slot_positions[0]
    self._write_tokens_at(pos, (tok,))
    self._body_run.run({"pos": pos}, wait=True)
    self._last_pos = pos
    if not run_head: return {}, None
    self._head_run.run({"pos": pos}, wait=True)
    am, logits = self._read_head(need_logits=need_logits)
    return {0: am}, ({0: logits} if logits is not None else None)

  # ---- Prefix/Session State Save & Restore ----

  def _state_slices(self, n_blk: int) -> tuple[list[tuple[Any, int, int]], int]:
    """Collect DRAM slices for all 48 passes: live KV blocks (prefix-trimmed for global layers) + 4-tap conv rings."""
    slices: list[tuple[Any, int, int]] = []
    total = 0
    blk_bytes = 2 * 8 * 16 * 16 * 2  # 2 (K,V) * 8 tiles * 256 bf16 * 2B = 8 KiB/block per head
    for p, i in self.model.stages():
      if (i, p) not in self.model.caches: continue
      c = self.model.caches[i, p]
      ctx_blk = c.kv.shape[1]
      take_blk = min(n_blk, ctx_blk)
      take = take_blk * blk_bytes
      if take > 0:
        for h in range(8):
          off = h * ctx_blk * blk_bytes
          slices.append((c.kv.mem, off, take))
          total += take
      for ring in (c.kv_ring, c.attn_ring, c.mlp_ring):
        slices.append((ring.mem, 0, ring.nbytes))
        total += ring.nbytes
    return slices, total

  def save_slot(self, slot: int, n_tokens: int) -> StateBlob:
    assert slot == 0 and self._copier is not None
    n_blk = (n_tokens + self.block_size - 1) // self.block_size
    slices, payload = self._state_slices(n_blk)
    buf = bytearray(_BLOB_HDR.size + payload)
    _BLOB_HDR.pack_into(buf, 0, _BLOB_MAGIC, n_tokens, n_blk, payload)
    self._copier.gather_d2h(slices, memoryview(buf)[_BLOB_HDR.size:])
    return StateBlob(self.model_tag, n_tokens, (bytes(buf),))

  def load_slot(self, slot: int, blob: StateBlob) -> None:
    assert slot == 0 and self._copier is not None
    if len(blob.rank_blobs) != 1: raise ValueError("Inkling StateBlob expects 1 rank")
    raw = blob.rank_blobs[0]
    magic, n_tokens, n_blk, payload = _BLOB_HDR.unpack_from(raw, 0)
    if magic != _BLOB_MAGIC: raise ValueError("Invalid Inkling StateBlob magic")
    slices, expected = self._state_slices(n_blk)
    if payload != expected:
      raise ValueError(f"Inkling StateBlob size mismatch: {payload} != {expected}")
    self._copier.scatter_h2d(slices, memoryview(raw)[_BLOB_HDR.size:], wait=True)
