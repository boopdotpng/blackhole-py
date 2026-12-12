"""Blackhole DRISC GDDR to worker L1 benchmark. Run under the card lock."""

import struct
import time
from contextlib import contextmanager, ExitStack, closing
from pathlib import Path
import numpy as np
from tinybh import fw
from tinybh.device import Device

TAG, PC, RESET, CFG = 0x2000000000, 0xFFB14000, fw.SOFT_RESET, 0xFFB20100
MAIL, CODE = TAG + 0x400, 0x1000
PORTS = [
  [(17 + b // 4, y) for y in ys]
  for b, ys in enumerate((
    (14, 13, 12),
    (15, 16, 17),
    (18, 19, 20),
    (21, 22, 23),
    (14, 13, 12),
    (17, 16, 15),
    (20, 19, 18),
    (23, 22, 21),
  ))
]


@contextmanager
def idle(c, core):
  reset, pc, cfg = (c.read32(core, a) for a in (RESET, PC, CFG))
  if not reset & 0x800 or cfg != 0xE005:
    raise RuntimeError(f"{core} already active or non-default NIU")
  saved = c.read(core, TAG, 128 << 10)
  try:
    yield
  finally:
    c.write32(core, RESET, reset)
    c.write32(core, CFG, cfg)
    c.write32(core, PC, pc)
    c.write(core, TAG, saved)
    assert [c.read32(core, a) for a in (RESET, PC, CFG)] == [reset, pc, cfg]
    assert c.read(core, TAG, len(saved)) == saved


def run(c, senders, image, size, depth, push):
  for core, base, workers in senders:
    args = (
      [0] * 4 + [base, len(workers) * size // 16384, len(workers), push, 16384, depth] + [0] * 6 + [x + 64 * y for x, y in workers]
    )
    c.write(core, MAIL, struct.pack(f"<{len(args)}I", *args))
    c.write(core, TAG + CODE, image)
    c.write32(core, PC, CODE)
    c.write32(core, RESET, c.read32(core, RESET) & ~0x800)

  def wait(value):
    deadline = time.monotonic() + 1
    for core, _, _ in senders:
      while (v := c.read32(core, MAIL)) != value:
        if v == 0xDEAD or time.monotonic() > deadline:
          raise TimeoutError((core, v, value))

  wait(1)
  target = (c.read32(senders[0][0], fw.WALL_CLOCK_L) + 2000000) & 0xFFFFFFFF
  for core, _, _ in senders:
    c.write32(core, MAIL + 4, target)
  wait(2)
  stamps = [[(c.read32(core, MAIL + a) - target) & 0xFFFFFFFF for a in (8, 12)] for core, _, _ in senders]
  cycles = max(t[1] for t in stamps) - min(t[0] for t in stamps)
  return cycles, max(t[0] for t in stamps), sum(len(w) * size for _, _, w in senders) * c.telemetry(14) / cycles / 1000


def main():
  image = fw.compile([Path(__file__).with_suffix(".c").resolve()], CODE, 0x2000, ("-O3",))
  if not __debug__:
    raise RuntimeError("This benchmark requires assertions")
  with closing(Device(0)) as d:
    if d.cols != 14:
      raise RuntimeError("requires a 140-core P150")
    c = d.card
    cases = [(1, 1, 0, 256, "stripe"), (1, 1, 1, 256, "stripe")]
    cases += [
      (8, roles, mode, 256, route)
      for roles in (1, 2)
      for mode in (0, 2, 1)
      for route in (["stripe"] if not mode else ["stripe", "local", "block"])
    ]
    cases += [(8, 2, mode, kib, "stripe") for kib in (64, 1024) for mode in (0, 2, 1)]
    for banks, roles, push, kib, route in cases:
      size = kib << 10
      workers = d.workers[:128]
      rng = np.random.default_rng(23)
      with ExitStack() as stack:
        senders = []
        for b in range(banks):
          for r in range(roles):
            core = PORTS[b][r + 1]
            stack.enter_context(idle(c, core))
            group = workers[b + 8 * r :: 8 * roles]
            if route == "local":
              half = workers[b // 4 * 64 : b // 4 * 64 + 64]
              group = half[b % 4 + 4 * r :: 4 * roles]
            if route == "block":
              offset = (b * roles + r) * len(group)
              group = workers[offset : offset + len(group)]
            buf = rng.bytes(len(group) * size)
            base = d.alloc_dram(len(buf), bank=b) & 0xFFFFFFFF
            if push == 2:
              c.write(core, TAG + 0x4000, buf[: 6 * 16384])
            else:
              c.write(PORTS[b][0], base, buf)
            senders.append((core, base, group))
        rates = []
        for _ in range(6):
          cycles, skew, rate = run(c, senders, image, size, 6, push)
          if skew > 1000:
            raise RuntimeError(f"missed coordinated start by {skew} cycles")
          rates.append(rate)
          for core, _, _ in senders:
            c.write32(core, RESET, c.read32(core, RESET) | 0x800)
            c.write32(core, CFG, 0xE005)
        label = ["DMA", "DMA + NoC", "NoC"][push]
        print(
          f"{banks} banks, {roles} senders/bank, {kib} KiB/worker, {route}, {label}: {np.median(rates[1:]):.1f} GB/s, median of 5",
          flush=True,
        )
        if push:
          rng = np.random.default_rng(23)
          for _, _, group in senders:
            data = np.frombuffer(rng.bytes(len(group) * size), np.uint8).reshape(-1, 16384)
            if push == 2:
              data = data[np.arange(len(data)) % 6]
            data = data.reshape(-1, len(group), 16384)
            for i, w in enumerate(group):
              assert c.read(w, 0x40000, size) == data[:, i].tobytes(), w


if __name__ == "__main__":
  main()
