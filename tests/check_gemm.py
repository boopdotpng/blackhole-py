"""Replay a 4096² GEMM across an ARC throttle broadcast. Run under the device lock."""
import time
import numpy as np
from tinybh import CommandGraph, Tensor, bf16, get_card
from tinybh.hw import cfg
from tinybh.hw.program import GRID_ROWS
from examples.train_llama3 import gemm_4x4, gemm_plans

def main():
  card = get_card()
  rng = np.random.default_rng(42)
  def random_bf16(*shape):
    bits = rng.standard_normal(shape, dtype=np.float32).view(np.uint32)
    return Tensor.from_numpy((bits >> 16).astype(np.uint16), dtype=bf16)

  x = random_bf16(256, 256, 16, 16)
  w = random_bf16(64, 256, 4, 16, 16)
  y = Tensor.empty(x.shape, bf16)
  rm, rn, slab, folded = gemm_plans(64, 64, 256, card.grid.cols)[0]
  g = CommandGraph()
  for _ in range(12):
    g(gemm_4x4, x, w, y, mb=64, nb=64, kt=256, rm=rm, rn=rn, slab=slab, folded=folded,
      add_out=False, tilized_out=False, phases=3)
  run = g.compile().run
  run(wait=True)
  reference = y.numpy()

  # ARC writes the same word to all columns. Never synthesize a throttle event.
  before = card.read32(card.workers[0], 0x10)
  end = time.monotonic() + 4
  while time.monotonic() < end:
    run(wait=True)
    if card.read32(card.workers[0], 0x10) != before: break
  after = card.read32(card.workers[0], 0x10)
  for i, core in enumerate(card.workers):
    assert card.read32(core, cfg.CORE_X) == i // GRID_ROWS, core
  # Poison the destination so a skipped write can't look like a matching result.
  clear = CommandGraph()
  clear.copy(y.mem, memoryview(~reference))
  clear.compile().run(wait=True)
  run(wait=True)
  np.testing.assert_array_equal(y.numpy(), reference)
  print(f"GEMM replay passed, ARC throttle counter {before} -> {after}" if before != after
        else "GEMM replay passed, no ARC throttle transition observed")

if __name__ == "__main__": main()
