"""Qwen 3.8 27B (Qwen3.5 hybrid Gated DeltaNet + Full Attention) backend for infserver.

Features:
- Multi-slot continuous batching (up to 16 concurrent slots) on TP=1 or TP=2 (2x400G Ethernet)
- Bucketed 2D-multicast chunked prefill (64/256/640/1280) with all graphs pre-compiled once
- Greedy fast-path (on-chip argmax) + full BF16 logits head for temperature/top-p/top-k/min-p sampling
- Zero-recompilation pinned DMA (`DMACopier`) for token/pos inputs, logits, and parallel TP=2
  prefix-trimmed KV + GDN state snapshots (`save_slot` / `load_slot`)
"""
from __future__ import annotations
import struct
from pathlib import Path
from typing import Any, Sequence
import numpy as np
from tinybh import (CommandGraph, DMACopier, Mut, Param, Row, Tensor, Tile, all_cores, bf16, blocks, core, dst, f32, fpu,
                    kernel, loop, noc, pack, shard, unpack, zip_tiles)
from examples.qwen38 import (CORES, DEFAULT_WEIGHTS, DT, HD_T, KD_T, PREFILL_BUCKETS, VD_T, VOCAB, WEIGHTS_ROOT, Qwen38,
                             is_full_attn, rmsnorm_kernel)
from infserver.backend import ModelBackend, StateBlob, StreamParser
from infserver.templates import QwenStreamParser, format_qwen38_chat

_BLOB_MAGIC = b"Q38S"  # magic(4) + n_tokens(I) + n_blk(I) + conv_bytes(I) + s_bytes(I) + kv_bytes(I)
_BLOB_HDR = struct.Struct("<4s5I")


# =============================================================================
# Server-only DSL helper kernels (logits head + per-slot GDN/conv management)
# =============================================================================

@kernel(cores=CORES)
def lm_head_logits(x:Tile[bf16, 1, DT], W:Tile[bf16, "nb", DT, 4],
                   logits:Mut[Tile[bf16, "nb", 4]], *, slab=8):
  """Write full BF16 logits [nb, 4, 16(batch), 16(vocab)] for host-side sampling."""
  nb = W.tiles[0]
  x_l1 = noc.read(x[0], multicast=all_cores())
  for job in shard(nb):
    acc = dst.alloc(Tile[f32, 4])
    for span in blocks(DT, slab):
      ws = noc.read(W[job, span], stages=3)
      for xi, wi in zip_tiles(x_l1[span], ws):
        fpu.mvmul(acc, unpack.b(xi), unpack.a(wi), fidelity=2)
    noc.write(pack(acc, dtype=bf16), to=logits[job])


@kernel(cores=CORES)
def zero_gdn_slot(S:Mut[Tile[f32, "slots", "vh", VD_T, KD_T]], slot:int):
  """Zero recurrent GDN matrix S[slot] without disturbing any other active slot."""
  slot = slot.clamp(0, S.tiles[0] - 1)
  z = pack(dst.alloc(Tile[f32, KD_T]))
  for h, vi in shard(S.tiles[1], VD_T):
    noc.write(z, to=S[slot, h, vi])


@kernel(cores=CORES)
def zero_conv_slot(conv:Mut[Tile[f32, 3, "conv_t"]], slot:int):
  """Zero depthwise conv state for row `slot` without touching other slots."""
  slot = slot.clamp(0, 15)
  z = pack(dst.alloc(Row[f32]))
  for k, c in shard(3, conv.tiles[1]):
    noc.write(z, to=conv[k, c].row[slot])


@kernel(cores=CORES)
def extract_conv_slot(conv:Tile[f32, 3, "conv_t"], dst_buf:Mut[Row[f32, 3, "conv_t"]], slot:int):
  """Pack one slot's conv row (3 x conv_t x 16 floats) into a contiguous staging buffer."""
  slot = slot.clamp(0, 15)
  for k, c in shard(3, conv.tiles[1]):
    noc.write(noc.read(conv[k, c].row[slot]), to=dst_buf[k, c])


@kernel(cores=CORES)
def insert_conv_slot(src_buf:Row[f32, 3, "conv_t"], conv:Mut[Tile[f32, 3, "conv_t"]], slot:int):
  """Restore one slot's conv row from staging buffer without disturbing other slots."""
  slot = slot.clamp(0, 15)
  for k, c in shard(3, conv.tiles[1]):
    noc.write(noc.read(src_buf[k, c]), to=conv[k, c].row[slot])


class Qwen38Backend(ModelBackend):
  """Production Qwen 3.8 27B backend wrapping `examples.qwen38.Qwen38`."""
  block_size = 16
  eos_token_ids = (248046, 248044)  # <|im_end|>, <|endoftext|>

  def __init__(
    self,
    *,
    tp: int = 2,
    slots: int = 4,
    max_ctx: int = 32768,
    prefill_buckets: tuple[int, ...] = PREFILL_BUCKETS,
    weights_name: str = DEFAULT_WEIGHTS,
    tokenizer_path: str | Path | None = None,
    bounce_mb: int = 64,
    offline: bool = False,
    layers: list[int] | None = None,
  ):
    self.model_id = "qwen3.8-27b"
    self.model_tag = f"qwen38:{weights_name}:tp{tp}"
    self.max_slots = slots
    self.max_ctx = max_ctx
    self.offline = offline

    from tokenizers import Tokenizer
    tok_file = Path(tokenizer_path) if tokenizer_path else (WEIGHTS_ROOT / "bf16/tokenizer.json")
    self._tok = Tokenizer.from_file(str(tok_file))

    self.model = Qwen38(
      tp=tp,
      slots=slots,
      max_ctx=max_ctx,
      prefill_buckets=prefill_buckets,
      weights_name=weights_name,
      layers=layers,
      head=True,
      offline=offline,
    )
    self._gdn_layers = [i for i in self.model.layer_ids if not is_full_attn(i)]
    self._full_layers = [i for i in self.model.layer_ids if is_full_attn(i)]

    # Per-rank extra buffers: BF16 logits + packed conv staging across all GDN layers
    self._logits_bufs: list[Tensor] = []
    self._conv_stage: list[list[Tensor]] = []
    for r in self.model.ranks:
      alloc = (lambda shp, dt, nm: Tensor.abstract(shp, dtype=dt, name=f"r{r.rank}.{nm}")) if offline else (
        lambda shp, dt, nm: Tensor.zeros(shp, dtype=dt, device=r.dev)
      )
      self._logits_bufs.append(alloc((self.model.vocab_blk, 4, 16, 16), bf16, "logits"))
      self._conv_stage.append([
        alloc((3, self.model.conv_t, 1, 16), f32, f"conv_stage_{i}") for i in self._gdn_layers
      ])

    # Pre-compile all graphs once at startup
    self._pre_runs: dict[int, Any] = {}
    for b in self.model.prefill_buckets:
      g = CommandGraph(self.model.cluster)
      self.model.build_prefill_chunk(g, b, Param("base", "i"), Param("live", "i"), Param("slot", "i"))
      self._pre_runs[b] = g if offline else g.compile()

    g = CommandGraph(self.model.cluster)
    self.model.build_decode_body(g, Param("max_pos", "i"))
    self._dec_body = g if offline else g.compile()

    g = CommandGraph(self.model.cluster)
    self.model.build_decode_body(g, Param("max_pos", "i"))
    self.model.build_head(g)
    self._dec_argmax = g if offline else g.compile()

    g = CommandGraph(self.model.cluster)
    self.model.build_decode_body(g, Param("max_pos", "i"))
    self._build_logits_head(g)
    self._dec_logits = g if offline else g.compile()

    g = CommandGraph(self.model.cluster)
    self.model.build_head(g)
    self._head_argmax = g if offline else g.compile()

    g = CommandGraph(self.model.cluster)
    self._build_logits_head(g)
    self._head_logits = g if offline else g.compile()

    g = CommandGraph(self.model.cluster)
    slot_p = Param("slot", "i")
    for r in self.model.ranks:
      for i in self._gdn_layers:
        g.launch(zero_gdn_slot, r.caches[i].S, slot_p)
        g.launch(zero_conv_slot, r.caches[i].conv, slot_p)
    self._clear_slot_run = g if offline else g.compile()

    g_ext = CommandGraph(self.model.cluster)
    g_ins = CommandGraph(self.model.cluster)
    for r_idx, r in enumerate(self.model.ranks):
      for k_idx, i in enumerate(self._gdn_layers):
        g_ext.launch(extract_conv_slot, r.caches[i].conv, self._conv_stage[r_idx][k_idx], slot_p)
        g_ins.launch(insert_conv_slot, self._conv_stage[r_idx][k_idx], r.caches[i].conv, slot_p)
    self._extract_conv_run = g_ext if offline else g_ext.compile()
    self._insert_conv_run = g_ins if offline else g_ins.compile()

    # Reusable zero-recompilation DMA channels + host scratch arrays
    self._copiers = [] if offline else [DMACopier(r.dev, bounce_bytes=bounce_mb << 20) for r in self.model.ranks]
    self._tok_dec_np = np.zeros((16, 1, 16), dtype=np.int32)
    self._pos_np = np.zeros((slots, 1, 16), dtype=np.int32)
    self._out_v_np = [np.empty((1, 16, 16), dtype=np.float32) for _ in self.model.ranks]
    self._out_i_np = [np.empty((1, 16, 16), dtype=np.int32) for _ in self.model.ranks]
    self._logits_u16 = [np.empty((self.model.vocab_blk, 4, 16, 16), dtype=np.uint16) for _ in self.model.ranks]

  def _build_logits_head(self, g: CommandGraph):
    rms = rmsnorm_kernel(1)
    for r_idx, r in enumerate(self.model.ranks):
      g.launch(rms, r.s.h, r.norm, r.s.xn)
      g.launch(lm_head_logits, r.s.xn, r.lm_head, self._logits_bufs[r_idx])

  def close(self):
    for c in self._copiers: c.close()
    self._copiers.clear()

  # ---- Tokenization & Chat ----

  def encode(self, text: str) -> list[int]:
    return self._tok.encode(text, add_special_tokens=False).ids

  def decode(self, token_ids: Sequence[int]) -> str:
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
    return [live for _, _, live in self.model._plan_chunks(n_tokens)]

  # ---- Hardware execution ----

  def _pick_bucket(self, live: int) -> int:
    for b in self.model.prefill_buckets:
      if b >= live: return b
    return self.model.prefill_buckets[-1]

  def _write_tokens_pre(self, bucket: int, token_ids: Sequence[int]):
    arr = np.zeros((bucket, 1, 16), dtype=np.int32)
    arr[:len(token_ids), 0, :] = np.asarray(token_ids, dtype=np.int32)[:, None]
    mv = memoryview(arr).cast("B")
    for c, r in zip(self._copiers, self.model.ranks):
      c.h2d(r.s.tokens_pre.mem, mv, wait=False)
    for c in self._copiers: c.card.sync()

  def _read_argmax_slots(self, slots: Sequence[int]) -> dict[int, int]:
    for c, r, ov, oi in zip(self._copiers, self.model.ranks, self._out_v_np, self._out_i_np):
      c.d2h(r.s.out_v.mem, memoryview(ov))
      c.d2h(r.s.out_i.mem, memoryview(oi))
    out: dict[int, int] = {}
    half = VOCAB // 2
    for s in slots:
      if self.model.tp == 1:
        out[s] = int(self._out_i_np[0][0, s, 0])
      else:
        v0 = float(self._out_v_np[0][0, s, 0])
        v1 = float(self._out_v_np[1][0, s, 0])
        if np.isnan(v1) or (not np.isnan(v0) and v0 >= v1):
          out[s] = int(self._out_i_np[0][0, s, 0])
        else:
          out[s] = int(self._out_i_np[1][0, s, 0]) + half
    return out

  def _read_logits_slots(self, slots: Sequence[int]) -> tuple[dict[int, int], dict[int, np.ndarray]]:
    slices = [[(buf.mem, 0, buf.nbytes)] for buf in self._logits_bufs]
    DMACopier.gather_d2h_multi(self._copiers, slices, [memoryview(a) for a in self._logits_u16])
    per_rank = [a.transpose(2, 0, 1, 3).reshape(16, -1) for a in self._logits_u16]
    argmax_map: dict[int, int] = {}
    logits_map: dict[int, np.ndarray] = {}
    for s in slots:
      if self.model.tp == 1:
        row_f32 = (per_rank[0][s].astype(np.uint32) << 16).view(np.float32)[:VOCAB]
      else:
        r0 = (per_rank[0][s].astype(np.uint32) << 16).view(np.float32)
        r1 = (per_rank[1][s].astype(np.uint32) << 16).view(np.float32)
        row_f32 = np.concatenate((r0, r1))[:VOCAB]
      logits_map[s] = row_f32
      am = int(np.argmax(row_f32))
      if np.isnan(row_f32[am]):
        am = int(np.argmax(np.where(np.isnan(row_f32), -np.inf, row_f32)))
      argmax_map[s] = am
    return argmax_map, logits_map

  def clear_slot(self, slot: int) -> None:
    self._clear_slot_run.run({"slot": slot}, wait=True)

  def prefill_chunk(self, slot: int, token_ids: Sequence[int], base: int) -> None:
    live = len(token_ids)
    bucket = self._pick_bucket(live)
    self._write_tokens_pre(bucket, token_ids)
    self._pre_runs[bucket].run({"base": base, "live": live, "slot": slot}, wait=True)

  def head_step(self, slot: int, *, need_logits: bool) -> tuple[int, np.ndarray | None]:
    if need_logits:
      self._head_logits.run(wait=True)
      am, lm = self._read_logits_slots((slot,))
      return am[slot], lm[slot]
    self._head_argmax.run(wait=True)
    return self._read_argmax_slots((slot,))[slot], None

  def decode_step(
    self,
    slot_tokens: dict[int, int],
    slot_positions: dict[int, int],
    *,
    need_logits: bool,
    run_head: bool = True,
  ) -> tuple[dict[int, int], dict[int, np.ndarray] | None]:
    self._tok_dec_np.fill(0)
    self._pos_np.fill(0)
    max_pos = 0
    for s, tok in slot_tokens.items():
      p = slot_positions[s]
      self._tok_dec_np[s, 0, :] = tok
      self._pos_np[s, 0, :] = p
      if p > max_pos: max_pos = p

    tok_mv = memoryview(self._tok_dec_np).cast("B")
    pos_mv = memoryview(self._pos_np).cast("B")
    for c, r in zip(self._copiers, self.model.ranks):
      c.h2d(r.s.tokens_dec.mem, tok_mv, wait=False)
      c.h2d(r.s.pos.mem, pos_mv, wait=False)
    for c in self._copiers: c.card.sync()

    if not run_head:
      self._dec_body.run({"max_pos": max_pos}, wait=True)
      return {}, None

    active = list(slot_tokens.keys())
    if need_logits:
      self._dec_logits.run({"max_pos": max_pos}, wait=True)
      return self._read_logits_slots(active)
    self._dec_argmax.run({"max_pos": max_pos}, wait=True)
    return self._read_argmax_slots(active), None

  # ---- Prefix/Session State Save & Restore (Parallel TP=2 DMA) ----

  def _state_slices(self, rank_idx: int, slot: int, n_blk: int) -> tuple[list[tuple[Any, int, int]], int, int, int]:
    r = self.model.ranks[rank_idx]
    slices: list[tuple[Any, int, int]] = []

    # 1. Packed conv state for `slot` across all GDN layers
    conv_bytes = 0
    for buf in self._conv_stage[rank_idx]:
      slices.append((buf.mem, 0, buf.nbytes))
      conv_bytes += buf.nbytes

    # 2. GDN recurrent state S[slot] across all GDN layers
    s_bytes = 0
    for i in self._gdn_layers:
      S = r.caches[i].S
      per_slot = S.nbytes // self.model.slots
      slices.append((S.mem, slot * per_slot, per_slot))
      s_bytes += per_slot

    # 3. Prefix-trimmed Full Attention KV blocks [0..n_blk-1] for (slot, kv_h)
    kv_bytes = 0
    blk_bytes = 2 * HD_T * 16 * 16 * 2  # 2 (K,V) * 16 tiles * 256 bf16 * 2B = 16 KiB/block
    take = n_blk * blk_bytes
    if take > 0:
      for i in self._full_layers:
        kv = r.caches[i].kv
        for kh in range(self.model.h_kv):
          off = (slot * self.model.h_kv + kh) * self.model.max_blk * blk_bytes
          slices.append((kv.mem, off, take))
          kv_bytes += take

    return slices, conv_bytes, s_bytes, kv_bytes

  def save_slot(self, slot: int, n_tokens: int) -> StateBlob:
    n_blk = (n_tokens + self.block_size - 1) // self.block_size
    self._extract_conv_run.run({"slot": slot}, wait=True)
    per_card_slices = []
    per_card_bufs = []
    for r_idx in range(len(self.model.ranks)):
      slices, conv_b, s_b, kv_b = self._state_slices(r_idx, slot, n_blk)
      total = _BLOB_HDR.size + conv_b + s_b + kv_b
      buf = bytearray(total)
      _BLOB_HDR.pack_into(buf, 0, _BLOB_MAGIC, n_tokens, n_blk, conv_b, s_b, kv_b)
      per_card_slices.append(slices)
      per_card_bufs.append(buf)
    DMACopier.gather_d2h_multi(
      self._copiers,
      per_card_slices,
      [memoryview(b)[_BLOB_HDR.size:] for b in per_card_bufs],
    )
    return StateBlob(self.model_tag, n_tokens, tuple(bytes(b) for b in per_card_bufs))

  def load_slot(self, slot: int, blob: StateBlob) -> None:
    if len(blob.rank_blobs) != len(self.model.ranks):
      raise ValueError(f"StateBlob rank count {len(blob.rank_blobs)} != tp {len(self.model.ranks)}")
    per_card_slices = []
    per_card_payloads = []
    for r_idx, raw in enumerate(blob.rank_blobs):
      magic, n_tokens, n_blk, conv_b, s_b, kv_b = _BLOB_HDR.unpack_from(raw, 0)
      if magic != _BLOB_MAGIC: raise ValueError("Invalid Qwen38 StateBlob magic")
      slices, e_conv, e_s, e_kv = self._state_slices(r_idx, slot, n_blk)
      if (conv_b, s_b, kv_b) != (e_conv, e_s, e_kv):
        raise ValueError(f"StateBlob size mismatch: got {(conv_b, s_b, kv_b)} vs expected {(e_conv, e_s, e_kv)}")
      per_card_slices.append(slices)
      per_card_payloads.append(memoryview(raw)[_BLOB_HDR.size:])
    DMACopier.scatter_h2d_multi(self._copiers, per_card_slices, per_card_payloads, wait=True)
    self._insert_conv_run.run({"slot": slot}, wait=True)
