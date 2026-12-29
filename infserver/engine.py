"""Continuous-batching inference engine with 3-tier (DRAM/RAM/SSD) prefix/session caching.

Runs all Blackhole hardware operations on a single dedicated worker thread so an asyncio
HTTP/SSE server can accept, stream, and cancel concurrent connections with zero blocking.
"""
from __future__ import annotations
import asyncio, collections, threading, time
from dataclasses import dataclass, field
from typing import Any, Sequence, AsyncIterator
import numpy as np
from infserver.backend import ModelBackend, SamplingParams, StreamParser, TokenDelta
from infserver.kvcache import TieredStateCache
from infserver.sampler import make_rng, sample_token, validate_sampling_params


@dataclass
class _Request:
  req_id: str
  prompt_ids: list[int]
  params: SamplingParams
  loop: asyncio.AbstractEventLoop
  out_q: asyncio.Queue[TokenDelta | Exception | None]
  parser: StreamParser
  rng: np.random.Generator
  created_at: float = field(default_factory=time.perf_counter)
  cancelled: bool = False

  # Runtime state (owned exclusively by worker thread)
  slot: int = -1
  phase: str = "queued"  # "queued" | "prefill" | "bridge" | "decode" | "done"
  pos: int = 0
  cached_tokens: int = 0
  cache_tier: str = "miss"
  last_checkpoint: int = 0
  pending_token: int | None = None
  generated_ids: list[int] = field(default_factory=list)
  history_ids: list[int] = field(default_factory=list)
  decode_anchor: int = 0
  emitted_from_anchor: str = ""
  utf8_hold_tokens: int = 0
  stop_hold: str = ""
  stop_ids: set[int] = field(default_factory=set)
  max_stop_len: int = 0


class Engine:
  """Model-agnostic continuous-batching scheduler + 3-tier state cache."""
  def __init__(
    self,
    backend: ModelBackend,
    *,
    ram_cache_gb: float = 24.0,
    ssd_cache_dir: str | None = None,
    ssd_cache_gb: float = 64.0,
    min_cache_tokens: int = 64,
    checkpoint_interval: int = 4096,
  ):
    self.backend = backend
    self.min_cache_tokens = max(backend.block_size, int(min_cache_tokens))
    self.checkpoint_interval = int(checkpoint_interval)
    self.cache = TieredStateCache(
      backend.model_tag,
      ram_bytes=int(ram_cache_gb * (1 << 30)),
      ssd_dir=ssd_cache_dir,
      ssd_bytes=int(ssd_cache_gb * (1 << 30)),
    )

    self._pending_lock = threading.Lock()
    self._waiting: collections.deque[_Request] = collections.deque()
    self._wake = threading.Event()
    self._stop_flag = False

    # Slot table (owned by worker thread)
    self._slot_req: list[_Request | None] = [None] * backend.max_slots
    self._slot_tokens: list[list[int]] = [[] for _ in range(backend.max_slots)]
    self._slot_last_used: list[float] = [0.0] * backend.max_slots
    self._slot_saved_len: list[int] = [0] * backend.max_slots

    # Telemetry (thread-safe snapshot dict)
    self._metrics_lock = threading.Lock()
    self._dram_hits = 0
    self._total_requests = 0
    self._total_prompt_tokens = 0
    self._total_cached_tokens = 0
    self._total_gen_tokens = 0
    self._prefill_toks_s = 0.0
    self._decode_toks_s = 0.0
    self._active_slots = 0

    self._thread = threading.Thread(target=self._run_loop, name="infserver-worker", daemon=True)
    self._thread.start()

  def close(self):
    with self._pending_lock:
      self._stop_flag = True
    self._wake.set()
    if self._thread.is_alive():
      self._thread.join(timeout=10.0)
    self._fail_pending(RuntimeError("Engine closed"))
    self.backend.close()

  def _fail_pending(self, exc: Exception):
    with self._pending_lock:
      waiting = list(self._waiting)
      self._waiting.clear()
    for r in waiting:
      if not r.cancelled:
        self._push(r, exc)
    for slot, r in enumerate(list(self._slot_req)):
      if r is not None:
        if not r.cancelled:
          self._push(r, exc)
        self._slot_req[slot] = None

  def validate_request(self, prompt_ids: Sequence[int], params: SamplingParams) -> None:
    if self._stop_flag:
      raise RuntimeError("Engine is closed")
    if not prompt_ids:
      raise ValueError("Prompt must contain at least 1 token")
    if len(prompt_ids) >= self.backend.max_ctx:
      raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_ctx {self.backend.max_ctx}")
    if params.max_tokens < 1:
      raise ValueError(f"max_tokens must be >= 1, got {params.max_tokens}")
    validate_sampling_params(params)

  def stats(self) -> dict[str, Any]:
    with self._metrics_lock:
      m = {
        "model": self.backend.model_id,
        "model_tag": self.backend.model_tag,
        "max_slots": self.backend.max_slots,
        "active_slots": self._active_slots,
        "queued_requests": len(self._waiting),
        "max_ctx": self.backend.max_ctx,
        "total_requests": self._total_requests,
        "total_prompt_tokens": self._total_prompt_tokens,
        "total_cached_tokens": self._total_cached_tokens,
        "total_generated_tokens": self._total_gen_tokens,
        "dram_hits": self._dram_hits,
        "last_prefill_tok_s": round(self._prefill_toks_s, 1),
        "last_decode_tok_s": round(self._decode_toks_s, 1),
      }
    m["cache"] = self.cache.stats()
    return m

  async def generate(
    self,
    req_id: str,
    prompt_ids: list[int],
    params: SamplingParams,
    *,
    parser: StreamParser | None = None,
  ) -> AsyncIterator[TokenDelta]:
    self.validate_request(prompt_ids, params)
    max_new = max(1, min(params.max_tokens, self.backend.max_ctx - len(prompt_ids)))
    eff_params = SamplingParams(
      max_tokens=max_new,
      temperature=params.temperature,
      top_p=params.top_p,
      top_k=params.top_k,
      min_p=params.min_p,
      repetition_penalty=params.repetition_penalty,
      presence_penalty=params.presence_penalty,
      frequency_penalty=params.frequency_penalty,
      seed=params.seed,
      stop=[s for s in params.stop if s],
      stop_token_ids=list(params.stop_token_ids),
      logit_bias=dict(params.logit_bias),
    )
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[TokenDelta | Exception | None] = asyncio.Queue()
    prompt_copy = list(prompt_ids)
    req = _Request(
      req_id=req_id,
      prompt_ids=prompt_copy,
      params=eff_params,
      loop=loop,
      out_q=q,
      parser=parser if parser is not None else self.backend.make_stream_parser(enable_thinking=False),
      rng=make_rng(eff_params.seed),
      history_ids=list(prompt_copy),
      stop_ids=set(self.backend.eos_token_ids) | set(eff_params.stop_token_ids),
      max_stop_len=max((len(s) for s in eff_params.stop), default=0),
    )
    with self._pending_lock:
      if self._stop_flag:
        raise RuntimeError("Engine is closed")
      self._waiting.append(req)
    self._wake.set()

    try:
      while True:
        item = await q.get()
        if item is None: break
        if isinstance(item, Exception): raise item
        yield item
    finally:
      req.cancelled = True
      self._wake.set()

  def _push(self, req: _Request, item: TokenDelta | Exception | None):
    try:
      req.loop.call_soon_threadsafe(req.out_q.put_nowait, item)
    except RuntimeError:
      pass

  # ---- Worker thread main loop ----

  def _run_loop(self):
    try:
      while not self._stop_flag:
        self._reap_cancelled()
        self._admit_waiting()

        active = [r for r in self._slot_req if r is not None]
        with self._metrics_lock:
          self._active_slots = len(active)

        if not active:
          self._wake.wait(timeout=0.05)
          self._wake.clear()
          continue

        try:
          # 1. Run one prefill chunk (if any slot is in prefill) to keep TTFT responsive
          prefill_reqs = [r for r in active if r.phase == "prefill"]
          if prefill_reqs:
            self._step_prefill(prefill_reqs[0])

          # 2. Run one batched decode step across all decoding + bridging slots
          step_reqs = [r for r in self._slot_req if r is not None and r.phase in ("decode", "bridge") and not r.cancelled]
          if step_reqs:
            self._step_decode(step_reqs)
        except Exception as exc:
          # Fail any active requests cleanly rather than crashing the worker thread
          for slot, r in enumerate(list(self._slot_req)):
            if r is not None:
              self._push(r, exc)
              self._slot_req[slot] = None
              self._slot_tokens[slot] = []
              self._slot_saved_len[slot] = 0
    finally:
      self._fail_pending(RuntimeError("Engine closed"))

  def _reap_cancelled(self):
    for slot, r in enumerate(self._slot_req):
      if r is not None and r.cancelled:
        self._release_slot(slot, save_checkpoint=True)

  def _maybe_save_slot(self, slot: int):
    toks = self._slot_tokens[slot]
    if len(toks) < self.min_cache_tokens or len(toks) <= self._slot_saved_len[slot]:
      return
    if self.cache.ram_limit <= 0 and (not self.cache.ssd_dir or self.cache.ssd_limit <= 0):
      return
    blob = self.backend.save_slot(slot, len(toks))
    self.cache.put(toks, blob)
    self._slot_saved_len[slot] = len(toks)

  def _release_slot(self, slot: int, *, save_checkpoint: bool):
    if save_checkpoint:
      self._maybe_save_slot(slot)
    self._slot_req[slot] = None
    self._slot_last_used[slot] = time.perf_counter()

  def _admit_waiting(self):
    while True:
      idle_slots = [s for s, r in enumerate(self._slot_req) if r is None]
      if not idle_slots: return
      with self._pending_lock:
        while self._waiting and self._waiting[0].cancelled:
          self._waiting.popleft()
        if not self._waiting: return
        req = self._waiting.popleft()
      self._assign_slot(req, idle_slots)

  def _assign_slot(self, req: _Request, idle_slots: list[int]):
    prompt = req.prompt_ids
    plen = len(prompt)

    # Tier 0: check idle DRAM slots for an exact strict prefix match
    best_dram_slot, best_dram_len = -1, 0
    for s in idle_slots:
      res = self._slot_tokens[s]
      rl = len(res)
      if 0 < rl < plen and rl > best_dram_len and prompt[:rl] == res:
        best_dram_slot, best_dram_len = s, rl

    # Tier 1/2: check Host RAM & SSD cache for a longer prefix match
    offload = self.cache.lookup_longest(prompt, max_length=plen - 1)
    offload_len = offload[1].n_tokens if offload is not None else 0

    if best_dram_slot != -1 and best_dram_len >= offload_len:
      slot = best_dram_slot
      req.pos = best_dram_len
      req.cached_tokens = best_dram_len
      req.cache_tier = "dram"
      req.last_checkpoint = self._slot_saved_len[slot]
      with self._metrics_lock:
        self._dram_hits += 1
    else:
      # Pick least-recently-used idle slot (prefer empty slots first)
      slot = min(idle_slots, key=lambda s: (len(self._slot_tokens[s]) > 0, self._slot_last_used[s]))
      self._maybe_save_slot(slot)
      if offload is not None and offload_len > 0:
        tier, blob = offload
        self.backend.load_slot(slot, blob)
        self._slot_tokens[slot] = list(prompt[:offload_len])
        self._slot_saved_len[slot] = offload_len
        req.pos = offload_len
        req.cached_tokens = offload_len
        req.cache_tier = tier
        req.last_checkpoint = offload_len
      else:
        self.backend.clear_slot(slot)
        self._slot_tokens[slot] = []
        self._slot_saved_len[slot] = 0
        req.pos = 0
        req.cached_tokens = 0
        req.cache_tier = "miss"
        req.last_checkpoint = 0

    req.slot = slot
    self._slot_req[slot] = req
    self._slot_last_used[slot] = time.perf_counter()
    with self._metrics_lock:
      self._total_requests += 1
      self._total_prompt_tokens += plen
      self._total_cached_tokens += req.cached_tokens

    # Choose initial phase: bridge to block boundary if resuming mid-block, else chunked prefill
    if req.pos % self.backend.block_size != 0:
      req.phase = "bridge"
    else:
      req.phase = "prefill"

  def _step_prefill(self, req: _Request):
    slot = req.slot
    rem = len(req.prompt_ids) - req.pos
    if rem <= 0:
      req.phase = "decode"
      return
    chunks = self.backend.plan_prefill_chunks(rem)
    take = chunks[0]
    chunk_toks = req.prompt_ids[req.pos : req.pos + take]

    t0 = time.perf_counter()
    self.backend.prefill_chunk(slot, chunk_toks, base=req.pos)
    dt = time.perf_counter() - t0
    with self._metrics_lock:
      self._prefill_toks_s = take / max(dt, 1e-9)

    req.pos += take
    self._slot_tokens[slot].extend(chunk_toks)

    if req.pos < len(req.prompt_ids):
      # Optional mid-prefill checkpoint for very long prompts
      if (
        self.checkpoint_interval > 0
        and req.pos % self.backend.block_size == 0
        and req.pos - req.last_checkpoint >= self.checkpoint_interval
      ):
        self._maybe_save_slot(slot)
        req.last_checkpoint = req.pos
      return

    # Finished prompt prefill -> checkpoint prompt prefix if large enough, then sample first token
    if req.pos - req.last_checkpoint >= self.min_cache_tokens:
      self._maybe_save_slot(slot)
      req.last_checkpoint = req.pos

    dev_sample = self.backend.supports_device_sampling
    fused_sample = self.backend.supports_fused_sampling
    need_logits = (not req.params.is_greedy) and (not dev_sample)
    if fused_sample:
      tok, _ = self.backend.head_step(slot, need_logits=False, sampling=(req.params, req.history_ids, req.rng))
    else:
      argmax_tok, logits = self.backend.head_step(slot, need_logits=need_logits)
      if not req.params.is_greedy and dev_sample:
        dev_tok = self.backend.sample_on_device(slot, req.params, req.history_ids, req.rng)
        tok = dev_tok if dev_tok is not None else argmax_tok
      elif need_logits and logits is not None:
        tok = sample_token(logits, req.params, req.history_ids, req.rng)
      else:
        tok = argmax_tok
    self._on_sampled_token(req, tok)

  def _step_decode(self, reqs: list[_Request]):
    slot_tokens: dict[int, int] = {}
    slot_positions: dict[int, int] = {}
    slot_sampling: dict[int, tuple[SamplingParams, Sequence[int], np.random.Generator]] = {}
    need_logits = False
    need_head = False

    dev_sample = self.backend.supports_device_sampling
    fused_sample = self.backend.supports_fused_sampling
    for r in reqs:
      if r.phase == "bridge":
        slot_tokens[r.slot] = r.prompt_ids[r.pos]
        slot_positions[r.slot] = r.pos
        # We only need head if this bridge token is the very last prompt token
        if r.pos + 1 == len(r.prompt_ids):
          need_head = True
          if fused_sample: slot_sampling[r.slot] = (r.params, r.history_ids, r.rng)
          elif not r.params.is_greedy and not dev_sample: need_logits = True
      else:
        assert r.pending_token is not None
        slot_tokens[r.slot] = r.pending_token
        slot_positions[r.slot] = r.pos
        need_head = True
        if fused_sample: slot_sampling[r.slot] = (r.params, r.history_ids, r.rng)
        elif not r.params.is_greedy and not dev_sample: need_logits = True

    t0 = time.perf_counter()
    if fused_sample and need_head:
      argmax_map, logits_map = self.backend.decode_step(
        slot_tokens, slot_positions, need_logits=False, run_head=True, sampling=slot_sampling
      )
    else:
      argmax_map, logits_map = self.backend.decode_step(
        slot_tokens, slot_positions, need_logits=need_logits, run_head=need_head
      )
    dt = time.perf_counter() - t0
    with self._metrics_lock:
      self._decode_toks_s = len(reqs) / max(dt, 1e-9)

    for r in reqs:
      fed_tok = slot_tokens[r.slot]
      r.pos += 1
      self._slot_tokens[r.slot].append(fed_tok)

      if r.phase == "bridge":
        if r.pos < len(r.prompt_ids):
          if r.pos % self.backend.block_size == 0:
            r.phase = "prefill"
          continue
        # Bridge finished the entire prompt -> emit first sampled token!
        if r.pos - r.last_checkpoint >= self.min_cache_tokens:
          self._maybe_save_slot(r.slot)
          r.last_checkpoint = r.pos
        if fused_sample:
          tok = argmax_map[r.slot]
        elif not r.params.is_greedy and dev_sample:
          dev_tok = self.backend.sample_on_device(r.slot, r.params, r.history_ids, r.rng)
          tok = dev_tok if dev_tok is not None else argmax_map[r.slot]
        elif not r.params.is_greedy and logits_map is not None and r.slot in logits_map:
          tok = sample_token(logits_map[r.slot], r.params, r.history_ids, r.rng)
        else:
          tok = argmax_map[r.slot]
        self._on_sampled_token(r, tok)
      else:
        if fused_sample:
          tok = argmax_map[r.slot]
        elif not r.params.is_greedy and dev_sample:
          dev_tok = self.backend.sample_on_device(r.slot, r.params, r.history_ids, r.rng)
          tok = dev_tok if dev_tok is not None else argmax_map[r.slot]
        elif not r.params.is_greedy and logits_map is not None and r.slot in logits_map:
          tok = sample_token(logits_map[r.slot], r.params, r.history_ids, r.rng)
        else:
          tok = argmax_map[r.slot]
        self._on_sampled_token(r, tok)

  def _decode_incremental(self, req: _Request) -> str:
    tail = req.generated_ids[req.decode_anchor:]
    full = self.backend.decode(tail)
    delta = full[len(req.emitted_from_anchor):]
    if not delta: return ""
    # Wait up to 3 tokens for complete UTF-8 sequence if the last token ended mid-codepoint
    if delta.endswith("\ufffd") and req.utf8_hold_tokens < 3:
      req.utf8_hold_tokens += 1
      return ""
    req.utf8_hold_tokens = 0
    req.emitted_from_anchor = full
    if len(tail) >= 32:
      req.decode_anchor = len(req.generated_ids)
      req.emitted_from_anchor = ""
    return delta

  def _on_sampled_token(self, req: _Request, tok: int):
    with self._metrics_lock:
      self._total_gen_tokens += 1

    # EOS / stop token id
    if tok in req.stop_ids:
      self._finish_request(req, "stop")
      return

    req.generated_ids.append(tok)
    req.history_ids.append(tok)
    req.pending_token = tok
    req.phase = "decode"

    raw_delta = self._decode_incremental(req)
    emit_raw = ""
    stop_hit = False

    if req.max_stop_len > 0:
      buf = req.stop_hold + raw_delta
      earliest = -1
      for s in req.params.stop:
        idx = buf.find(s)
        if idx != -1 and (earliest == -1 or idx < earliest):
          earliest = idx
      if earliest != -1:
        emit_raw = buf[:earliest]
        req.stop_hold = ""
        stop_hit = True
      else:
        hold = req.max_stop_len - 1
        if len(buf) > hold:
          emit_raw = buf[:-hold]
          req.stop_hold = buf[-hold:]
        else:
          req.stop_hold = buf
    else:
      emit_raw = raw_delta

    if emit_raw:
      c_delta, r_delta = req.parser.feed(emit_raw)
      if c_delta or r_delta:
        self._push(req, TokenDelta(
          token_id=tok,
          text=c_delta,
          reasoning=r_delta,
          prompt_tokens=len(req.prompt_ids),
          cached_tokens=req.cached_tokens,
          completion_tokens=len(req.generated_ids),
        ))

    if stop_hit:
      self._finish_request(req, "stop")
    elif len(req.generated_ids) >= req.params.max_tokens:
      self._finish_request(req, "length")

  def _finish_request(self, req: _Request, reason: str):
    # Flush any remaining undecoded bytes (e.g., trailing incomplete UTF-8 sequence)
    tail_ids = req.generated_ids[req.decode_anchor:]
    tail_str = self.backend.decode(tail_ids)[len(req.emitted_from_anchor):] if tail_ids else ""
    pending = req.stop_hold + tail_str
    req.stop_hold = ""
    if pending and req.max_stop_len > 0:
      earliest = -1
      for s in req.params.stop:
        idx = pending.find(s)
        if idx != -1 and (earliest == -1 or idx < earliest):
          earliest = idx
      if earliest != -1:
        pending = pending[:earliest]
        reason = "stop"
    if pending:
      c0, r0 = req.parser.feed(pending)
    else:
      c0, r0 = "", ""
    c1, r1, tool_calls = req.parser.finish()
    final_reason = "tool_calls" if tool_calls else reason
    self._push(req, TokenDelta(
      text=c0 + c1,
      reasoning=r0 + r1,
      tool_calls=tool_calls,
      finish_reason=final_reason,
      prompt_tokens=len(req.prompt_ids),
      cached_tokens=req.cached_tokens,
      completion_tokens=len(req.generated_ids),
    ))
    self._push(req, None)
    req.phase = "done"
    self._release_slot(req.slot, save_checkpoint=True)
