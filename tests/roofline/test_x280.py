"""X280 command dispatch latency and program-cache hit/miss rooflines."""
from __future__ import annotations

import struct
from statistics import median

from tinybh.asm import assemble_rv32
from tinybh.runtime import Queue, abi
from tinybh.runtime.abi import Program
from .harness import Steady, hw, samples_us, slopes


def _batch_span_us(card, progs: list[Program], *, samples: int = 9) -> list[float]:
  """Measure total on-device X280 wall time from start of progs[0] to end of progs[-1]."""
  g = Queue()
  last = len(progs) - 1
  for i, p in enumerate(progs): g.exec(card, p, [], timed=(i == 0 or i == last))
  return samples_us(g.compile(), samples)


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
    us_per, best, _ = slopes(lambda n: _batch_span_us(card, [prog] * n), hi, lo)
    print(f"{card.name:8s} latency   {label:28s} median {us_per:8.3f} min-fit {best:.3f} us/launch "
          f"(model {bound.floor:5.2f} us, limit {bound.limit:5.2f} us)", flush=True)
    assert bound.floor * 0.5 <= us_per <= bound.limit, f"{label}: {us_per:.3f} us/launch outside [{bound.floor}, {bound.limit}]"

  # Program cache hit vs cold eviction miss (257 distinct image IDs exceed 256-entry cache)
  base_img = Program.pack((ret,) * 5, active=1, flags=abi.PROG_DMA_ONLY).image
  progs = [Program(base_img[:40] + struct.pack("<I", i) + base_img[44:]) for i in range(1, 258)]
  hit = _batch_span_us(card, [progs[0]] * 64, samples=5)
  miss = _batch_span_us(card, progs, samples=5)
  hit_us, miss_us = median(hit) / 64, median(miss) / len(progs)
  print(f"{card.name:8s} latency   {'X280 prog cache hit/miss':28s} {hit_us:8.3f} / {miss_us:8.3f} us/launch "
        f"(min {min(hit)/64:.3f} / {min(miss)/len(progs):.3f})", flush=True)
  assert hit_us <= 6.0 and miss_us <= 40.0
