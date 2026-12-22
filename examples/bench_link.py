"""One-way multi-card copy benchmark (multi-link Ethernet or autonomous PCIe SharedRing).

Run: TT_LINK=auto /usr/bin/python3 -m examples.bench_link
"""
import argparse, time
import numpy as np
from tinybh import Cluster, CommandGraph

def bench(size:int, reps:int, via:str|None):
  cl = Cluster()
  try:
    c0, c1 = cl.cards[0], cl.cards[1]
    data = np.random.default_rng(42).integers(256, size=size, dtype=np.uint8)
    out = np.empty_like(data)
    m0, m1 = c0.alloc_dram(size), c1.alloc_dram(size)
    g_in = CommandGraph(cl); g_in.copy(m0, memoryview(data)); g_in.compile().run(wait=True)
    g = CommandGraph(cl); g.copy(m1, m0, via=via)
    cg = g.compile()
    for _ in range(4): cg.run(wait=True)
    t0 = time.perf_counter()
    for _ in range(reps): cg.run()
    c1.sync()
    seconds = (time.perf_counter() - t0) / reps
    g_out = CommandGraph(cl); g_out.copy(memoryview(out), m1); g_out.compile().run(wait=True)
    np.testing.assert_array_equal(out, data)
    mode, info = cl.transport(c0, c1, via=via)
    desc = f"{mode}({len(info)}x)" if mode == "eth" else mode
    print(f"TT -> TT:1 [{desc}]  {size / 2**20:g} MiB  {seconds * 1e6:.1f} us  {size / seconds / 1e9:.2f} GB/s")
  finally:
    cl.close()
    for c in cl.cards: c.close()

if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--mib", type=int, default=128)
  p.add_argument("--reps", type=int, default=20)
  p.add_argument("--via", type=str, default=None, choices=("eth", "pcie"))
  args = p.parse_args()
  bench(args.mib << 20, args.reps, args.via)
