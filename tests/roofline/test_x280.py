"""X280 command dispatch latency, program-cache hit/miss, and on-chip sampler rooflines."""
from __future__ import annotations

import struct
from statistics import median
from types import SimpleNamespace

import numpy as np
import pytest

import tinybh as bh
import infserver.x280 as bh_x280
from tinybh import dtypes
from tinybh.asm import assemble_rv32
from tinybh.runtime import Queue, abi
from tinybh.runtime.abi import Program
from tinybh.runtime.abi import WALL_CLOCK_HZ
from .harness import Steady, hw


def _measure_us(cg, *, samples: int = 9) -> float:
  cg.run(wait=True)
  ts = []
  for _ in range(samples):
    cg.run(wait=True)
    ts.append(max(t for _, t in cg.timings_us()))
  return median(ts)


def _batch_span_us(card, progs: list[Program], *, samples: int = 9) -> float:
  """Measure total on-device X280 wall time from start of progs[0] to end of progs[-1]."""
  g = Queue()
  last = len(progs) - 1
  for i, p in enumerate(progs): g.exec(card, p, [], timed=(i == 0 or i == last))
  cg = g.compile()
  cg.run(wait=True)
  stamps = cg.stamps
  q0, q1 = stamps[0][2], stamps[-1][2]
  mv = cg.slots[card].host.view(fmt="Q").mv
  dts = []
  for _ in range(samples):
    cg.run(wait=True)
    dts.append((int(mv[q1 + 1]) - int(mv[q0])) / WALL_CLOCK_HZ)
  return median(dts)


@hw
def test_x280_dispatch_latency(card):
  """Measure steady-state X280 empty-kernel dispatch latency (1c, 140c, cache hit vs cold eviction miss)."""
  nw = len(card.workers)
  ret = assemble_rv32([])[0]

  for label, cores, hi, lo, bound in (
    ("X280 dispatch 1c noop", 1, 128, 32, Steady(0.3, 6.0)),
    (f"X280 dispatch {nw}c noop", nw, 128, 32, Steady(0.5, 10.0)),
  ):
    prog = Program.pack((ret,) * 5, active=cores, flags=abi.PROG_DMA_ONLY)
    us_per = (_batch_span_us(card, [prog] * hi) - _batch_span_us(card, [prog] * lo)) / (hi - lo)
    print(f"{card.name:8s} latency   {label:28s} {us_per:8.3f} us/launch "
          f"(floor {bound.floor:5.2f} us, limit {bound.limit:5.2f} us)", flush=True)
    assert bound.floor * 0.5 <= us_per <= bound.limit, f"{label}: {us_per:.3f} us/launch outside [{bound.floor}, {bound.limit}]"

  # Program cache hit vs cold eviction miss (257 distinct image IDs exceed 256-entry cache)
  base_img = Program.pack((ret,) * 5, active=1, flags=abi.PROG_DMA_ONLY).image
  progs = [Program(base_img[:40] + struct.pack("<I", i) + base_img[44:]) for i in range(1, 258)]
  hit_us = _batch_span_us(card, [progs[0]] * 64, samples=5) / 64
  miss_us = _batch_span_us(card, progs, samples=5) / len(progs)
  print(f"{card.name:8s} latency   {'X280 prog cache hit/miss':28s} {hit_us:8.3f} / {miss_us:8.3f} us/launch", flush=True)
  assert hit_us <= 6.0 and miss_us <= 40.0


@hw
@pytest.mark.parametrize("vocab,dt,temp,max_us", [
  (32768, dtypes.bf16, 0.0, 200.0),
  (128256, dtypes.bf16, 0.0, 500.0),
  (128256, dtypes.f32, 0.0, 800.0),
  (128256, dtypes.bf16, 0.8, 1200.0),
], ids=["32k-bf16-greedy", "128k-bf16-greedy", "128k-f32-greedy", "128k-bf16-topp"])
def test_x280_sampler_latency(card, vocab, dt, temp, max_us):
  """Measure steady-state X280 PKT_CPU_CALL(CPU_OP_SAMPLE) latency & throughput across vocab sizes."""
  rng = np.random.default_rng(17 + vocab)
  logits = rng.standard_normal((1, vocab)).astype(np.float32) * 2.0
  peak_idx = vocab - 7
  logits[0, peak_idx] = 25.0
  buf = bh.Buffer.from_numpy(logits, dt, device=card, layout=bh.ROW_MAJOR)
  out_mem = card.alloc_host(4)
  try:
    g = Queue()
    g._with_capture(lambda: bh_x280.sample(
      buf, vocab_size=vocab, temperature=temp, top_k=50 if temp > 0 else 0,
      top_p=0.9 if temp > 0 else 1.0, seed=42, out=out_mem, timed=True,
    ))
    cg = g.compile()
    us = _measure_us(cg, samples=9)
    tok = int(out_mem.host.view(0, 4, fmt="I").mv[0])
    if temp == 0.0: assert tok == peak_idx
    else: assert 0 <= tok < vocab
    gbps = (vocab * dt.itemsize) / (us * 1e3)
    print(f"{card.name:8s} sampler   {f'{vocab} {dt.name} T={temp}':28s} {us:8.1f} us ({gbps:5.2f} GB/s, limit {max_us:.0f} us)", flush=True)
    assert us <= max_us, f"X280 sampler {vocab} {dt.name} T={temp}: {us:.1f} us > {max_us:.0f} us"
  finally:
    out_mem.free()
    buf.free()


@hw
def test_x280_two_card_sampler_latency(cluster):
  """Measure 2-card (TP=2) TT-link gather + X280 PKT_CPU_CALL(CPU_OP_SAMPLE) latency."""
  c0, c1 = cluster[0], cluster[1]
  vocab, half = 128256, 64128
  rng = np.random.default_rng(19)
  logits = rng.standard_normal(vocab).astype(np.float32) * 2.0
  peak_idx = vocab - 7
  logits[peak_idx] = 25.0
  b0 = bh.Buffer.from_numpy(logits[:half], dtypes.bf16, device=c0, tilize=True)
  b1 = bh.Buffer.from_numpy(logits[half:], dtypes.bf16, device=c1, tilize=True)
  sampler = bh_x280.X280Sampler(c0)
  try:
    for label, temp, top_k, top_p, max_us in (
      ("128k bf16 TP=2 greedy", 0.0, 0, 1.0, 600.0),
      ("128k bf16 TP=2 top-p",  0.8, 50, 0.9, 1200.0),
    ):
      g = Queue(cluster)
      sampler.enqueue(g, [b0, b1], vocab_size=vocab, timed=True)
      cg = g.compile()
      p = sampler.patches(SimpleNamespace(
        temperature=temp, top_k=top_k, top_p=top_p, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
        logit_bias={}, seed=42,
      ))
      cg.run(p, wait=True)
      ts = []
      for _ in range(9):
        cg.run(p, wait=True)
        ts.append(max(t for _, t in cg.timings_us()))
      us = median(ts)
      tok = sampler.token()
      if temp == 0.0: assert tok == peak_idx
      else: assert 0 <= tok < vocab
      print(f"TP=2     sampler   {label:28s} {us:8.1f} us (limit {max_us:.0f} us)", flush=True)
      assert us <= max_us
  finally:
    sampler.close()
    b0.free()
    b1.free()


# ---- Offline X280 ABI / encoding checks ----

def test_x280_sample_args_encoding():
  raw = bh_x280.pack_sample_args(0x100000, 128256, logits_addr1=0x300000, split_vocab=64128, dtype=0, temperature=0.8, top_k=50, top_p=0.9)
  assert len(raw) == abi.SAMPLE_ARG_BYTES
  vals = struct.unpack(bh_x280._SAMPLE_FMT, raw)
  assert (vals[0], vals[1], vals[5], vals[6], vals[7], vals[8]) == (0x100000, 0x300000, 128256, 64128, 0, 50)
