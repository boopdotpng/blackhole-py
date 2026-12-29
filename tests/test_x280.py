"""Tests for X280 L2CPU Command Processor, DMA, Profiler, and On-Chip Sampling."""
from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import numpy as np
import pytest

import tinybh as bh
from infserver.backend import ModelBackend, SamplingParams, StateBlob
from infserver.engine import Engine
from infserver.sampler import sample_token
from tinybh import dtypes
from tinybh.runtime import Cluster, Queue

HAVE_DEVICE = bool(int(os.getenv("TT_TEST_DEVICE") or 0) or os.getenv("TT_DEVICES"))
hw = pytest.mark.skipif(not HAVE_DEVICE, reason="set TT_TEST_DEVICE=1 or TT_DEVICES=<id> for Blackhole hardware")


class _MockDeviceSamplingBackend(ModelBackend):
  """Offline backend verifying Engine routes non-greedy sampling through `sample_on_device` with `need_logits=False`."""
  block_size = 16
  eos_token_ids = (256,)
  supports_device_sampling = True

  def __init__(self):
    self.model_id = "mock-x280-sample"
    self.model_tag = "mock-x280-sample:v1"
    self.max_slots = 1
    self.max_ctx = 256
    self.need_logits_seen: list[bool] = []
    self.device_sample_calls: int = 0
    self._step = 0

  def encode(self, text: str) -> list[int]: return list(text.encode("utf-8"))
  def decode(self, token_ids) -> str: return bytes(t for t in token_ids if 0 <= t < 256).decode("utf-8", errors="replace")
  def clear_slot(self, slot: int) -> None: self._step = 0
  def prefill_chunk(self, slot: int, token_ids, base: int) -> None: self._step += len(token_ids)

  def _logits(self) -> np.ndarray:
    arr = np.full(257, -10.0, dtype=np.float32)
    arr[65 + (self._step % 4)] = 5.0
    arr[65 + ((self._step + 1) % 4)] = 4.5
    return arr

  def head_step(self, slot: int, *, need_logits: bool):
    self.need_logits_seen.append(need_logits)
    logits = self._logits()
    return int(np.argmax(logits)), (logits if need_logits else None)

  def decode_step(self, slot_tokens, slot_positions, *, need_logits: bool, run_head: bool = True):
    self._step += 1
    if run_head:
      self.need_logits_seen.append(need_logits)
      logits = self._logits()
      return {0: int(np.argmax(logits))}, ({0: logits} if need_logits else None)
    return {}, None

  def sample_on_device(self, slot: int, params: SamplingParams, history, rng: np.random.Generator) -> int | None:
    self.device_sample_calls += 1
    return sample_token(self._logits(), params, history, rng)

  def save_slot(self, slot: int, n_tokens: int) -> StateBlob: return StateBlob(self.model_tag, n_tokens, (b"",))
  def load_slot(self, slot: int, blob: StateBlob) -> None: pass


def test_infserver_engine_uses_device_sampling():
  backend = _MockDeviceSamplingBackend()
  engine = Engine(backend, ram_cache_gb=0.0)
  try:
    async def _run():
      params = SamplingParams(max_tokens=5, temperature=0.8, top_k=2, seed=42)
      out = []
      async for delta in engine.generate("req-1", backend.encode("hi"), params):
        if delta.token_id is not None:
          out.append(delta.token_id)
      return out
    toks = asyncio.run(_run())
    assert len(toks) == 5
    assert backend.device_sample_calls == 5
    assert backend.need_logits_seen == [False] * 5
  finally:
    engine.close()


@pytest.fixture(scope="module")
def card():
  if not HAVE_DEVICE: pytest.skip("requires a locked Blackhole card")
  return Cluster([0], eth=False)[0]


@hw
def test_x280_full_grid_and_stats(card):
  assert card.grid.reserved == 0
  assert len(card.workers) == card.grid.cols * card.grid.rows
  assert card.cp == (8, 3) and card.dma == (8, 3)
  st = bh.x280.stats(card)
  assert st["khz"] > 1_500_000  # 1750 MHz PLL4
  assert st["n_workers"] == len(card.workers)
  assert all(t == (0, 0, 0) for t in st["traps"])


@hw
@pytest.mark.parametrize("dtype_name", ["bf16", "f32"])
def test_x280_sampler_parity(card, dtype_name):
  V = 32768
  rng = np.random.default_rng(123)
  logits_f32 = rng.standard_normal(V).astype(np.float32) * 3.0
  logits_f32[17] = np.nan
  logits_f32[100] = logits_f32[200] = 9.5  # exact tie test (must pick lowest idx 100)
  if dtype_name == "bf16":
    raw_u16 = (logits_f32.view(np.uint32) >> 16).astype(np.uint16)
    ref_logits = (raw_u16.astype(np.uint32) << 16).view(np.float32)
    raw_bytes = raw_u16.tobytes()
    dt = dtypes.bf16
  else:
    ref_logits = logits_f32.copy()
    raw_bytes = logits_f32.tobytes()
    dt = dtypes.f32

  mem = card.alloc_dram(len(raw_bytes))
  card.copy_host(True, mem.addr, raw_bytes)
  buf = SimpleNamespace(mem=mem, shape=(V,), dtype=dt, face=None, valid=None)
  sampler = bh.x280.X280Sampler(card)
  try:
    cases = [
      (SamplingParams(temperature=0.0), []),
      (SamplingParams(temperature=0.0, repetition_penalty=1.3), [100, 100, 200, 5]),
      (SamplingParams(temperature=0.0, presence_penalty=0.5, frequency_penalty=0.2), [100, 100, 200]),
      (SamplingParams(temperature=0.0, logit_bias={100: -20.0, 200: -20.0, 777: 25.0}), []),
      (SamplingParams(temperature=0.8, top_k=50, top_p=0.9), []),
      (SamplingParams(temperature=0.7, top_k=0, top_p=0.9), []),
      (SamplingParams(temperature=0.9, top_k=0, top_p=1.0, min_p=0.05), []),
      (SamplingParams(temperature=0.85, top_k=0, top_p=0.9, min_p=0.02, repetition_penalty=1.15), [100, 200, 300]),
    ]
    for params, hist in cases:
      ref_tok = sample_token(ref_logits, params, hist, np.random.default_rng(999))
      got_tok = sampler.sample_buffer(buf, params, hist, np.random.default_rng(999))
      assert got_tok == ref_tok, f"{dtype_name} {params}: got {got_tok} != ref {ref_tok}"
  finally:
    sampler.close()
    mem.free()


@hw
def test_x280_jit_fused_kernel_and_sample(card):
  nw = len(card.workers)
  V = nw * 16  # 2240 elements = 140 workers x 16 floats

  @bh.kernel(cores=nw)
  def add_bias(g, x, b):
    out = g.dram(x)
    out[g.core.id] = (x[g.core.id].read() + b[g.core.id].read()).pack()
    return out

  rng = np.random.default_rng(7)
  x_np = rng.standard_normal((nw, 1, 16)).astype(np.float32)
  b_np = rng.standard_normal((nw, 1, 16)).astype(np.float32)
  bx = bh.Buffer.from_numpy(x_np, layout=bh.TILED, device=card)
  bb = bh.Buffer.from_numpy(b_np, layout=bh.TILED, device=card)
  try:
    @bh.jit
    def fused(x, b):
      y = add_bias(x, b)
      return y, bh.x280.sample(y, temperature=0.0, timed=True)

    y, tok_mem = fused(bx, bb)
    got_tok = int(tok_mem.host.view(0, 4, fmt="I").mv[0])
    ref_tok = int(np.argmax((x_np + b_np).ravel()))
    assert got_tok == ref_tok
    prof = bh.x280.profile(card, limit=16)
    assert any(ev["opcode"] == 9 for ev in prof)
    tok_mem.free()
    y.free()
  finally:
    bx.free(); bb.free()


@hw
def test_x280_oob_profiler_and_symbolization(card):
  from examples.matmul_peak import CONFIGS, RM, RN, KT
  cols, rows = card.grid.shape
  cfg = CONFIGS[0]  # fp16 HiFi4
  a = bh.Buffer.empty((rows, RM, KT, 64, 16), cfg.in_dtype, device=card, layout=bh.TILED)
  b = bh.Buffer.empty((cols, RN, KT, 16, 64), cfg.in_dtype, device=card, layout=bh.TILED)
  g = Queue()
  out = cfg.kernel().enqueue(g, a, b, timed=True)
  cg = g.compile()
  try:
    cg.run(wait=True)
    with bh.x280.oob_profile(card, mode="full", n_harts=3) as prof:
      cg.run(wait=True)
    tr = prof.trace
    assert tr is not None
    sm = tr.summary()
    assert sm["samples_total"] > 1000
    assert sm["rate_khz"] > 5000.0  # > 5M samples/s across all 140 tiles
    assert sm["fpu_pct"] > 90.0
    assert sm["unpack_pct"] > 50.0
    assert "pack_pct" in sm and "sfpu_pct" in sm
    assert sm["noc0_rd_kib"] > 10000.0
    assert sm["noc1_wr_kib"] > 10000.0
    prog = g.launches[0][1]
    hs = tr.pc_hotspots(prog=prog)
    assert hs["TRISC1"] and any("0x" in h["asm"] and len(h["asm"]) > 8 for h in hs["TRISC1"])
    pp = tr.pc_profile(prog=prog)
    assert pp["TRISC1"]["cats"].get("compute", 0.0) > 80.0
    assert pp["TRISC1"]["pcs"] and pp["TRISC1"]["loops"]
    assert any(f["sym"] == "fw_wait" for f in pp["BRISC"]["fw"])
    ts = tr.timeseries(tile_id=0, buckets=4)
    assert len(ts) >= 2 and any(row["fpu_pct"] > 90.0 for row in ts)
  finally:
    out.free(); a.free(); b.free()
