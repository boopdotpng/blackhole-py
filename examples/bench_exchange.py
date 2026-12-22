"""Duplex Tensix L1 FW_EXCHANGE benchmark (multi-link striped 400G Ethernet).

Run: TT_LINK=auto /usr/bin/python3 -m examples.bench_exchange
"""
import argparse, time
import numpy as np
from tinybh import ArgSpec, Cluster, CommandGraph, cores, dtypes, exchange, kernel, l1, loop, tiles

@kernel
def swap(x, y, *, workers, count, rounds):
  c = cores(workers)
  a = l1(tiles(x, workers, count)[c])
  for _ in loop(rounds): a[:] = exchange(a)
  tiles(y, workers, count)[c] = a

def bench(workers:int, count:int, rounds:int, reps:int):
  cl = Cluster()
  try:
    c0, c1 = cl.cards[0], cl.cards[1]
    n = workers * count * 256
    spec = ArgSpec((n,), dtypes.float32)
    prog = swap.compile(spec, spec, workers=workers, count=count, rounds=rounds)
    data = np.random.default_rng(42).integers(2**32, size=(2, n), dtype=np.uint32).view(np.float32)
    x0, y0 = c0.alloc_dram(data[0].nbytes), c0.alloc_dram(data[0].nbytes)
    x1, y1 = c1.alloc_dram(data[1].nbytes), c1.alloc_dram(data[1].nbytes)
    g_in = CommandGraph(cl); g_in.copy(x0, memoryview(data[0])); g_in.copy(x1, memoryview(data[1])); g_in.compile().run(wait=True)
    g = CommandGraph(cl)
    g.exec(c0, prog, [x0, y0])
    g.exec(c1, prog, [x1, y1])
    cg = g.compile()
    for _ in range(4): cg.run(wait=True)
    t0 = time.perf_counter()
    for _ in range(reps): cg.run()
    c0.sync(); c1.sync()
    seconds = (time.perf_counter() - t0) / reps
    out0, out1 = np.empty_like(data[0]), np.empty_like(data[1])
    g_out = CommandGraph(cl); g_out.copy(memoryview(out0), y0); g_out.copy(memoryview(out1), y1); g_out.compile().run(wait=True)
    np.testing.assert_array_equal(out0, data[rounds & 1])
    np.testing.assert_array_equal(out1, data[1 ^ (rounds & 1)])
    size = 2 * rounds * n * 4
    print(f"exchange {workers}w x {count}t x {rounds}r  {size / 2**20:g} MiB duplex  {seconds * 1e6:.1f} us  {size / seconds / 1e9:.2f} GB/s")
  finally:
    cl.close()
    for c in cl.cards: c.close()

if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--workers", type=int, default=138)
  p.add_argument("--count", type=int, default=64)
  p.add_argument("--rounds", type=int, default=8)
  p.add_argument("--reps", type=int, default=20)
  args = p.parse_args()
  bench(args.workers, args.count, args.rounds, args.reps)
