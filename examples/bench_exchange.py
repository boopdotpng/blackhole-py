"""Duplex Tensix L1 exchange. TT_LINK=11 python3 -m examples.bench_exchange"""
import argparse, time
import numpy as np
from tinybh import Device, Tensor, TinyJit, cores, exchange, kernel, l1, loop, tiles
from tinybh.helpers import TT_LINK

@kernel
def swap(x, y, *, workers, count, rounds):
  c = cores(workers)
  a = l1(tiles(x, workers, count)[c])
  for _ in loop(rounds): a[:] = exchange(a)
  tiles(y, workers, count)[c] = a

def bench(workers:int, count:int, rounds:int, reps:int):
  @TinyJit
  def run(x,y):
    a,b = (Tensor.empty(t.numel(), dtype=t.dtype, device=t.device) for t in (x,y))
    for src,dst in ((x,a), (y,b)): swap(src, dst, workers=workers, count=count, rounds=rounds)
    a.realize(b)
    return a,b

  data = np.random.default_rng(42).integers(2**32, size=(2, workers*count*256), dtype=np.uint32).view(np.float32)
  devs = ("TT", "TT:1")
  args = [Tensor(x, device=d).realize() for x,d in zip(data, devs)]
  for _ in range(4): a,b = run(*args)
  for d in devs: Device[d].synchronize()
  start = time.perf_counter()
  for _ in range(reps): a,b = run(*args)
  for d in devs: Device[d].synchronize()
  seconds = (time.perf_counter() - start) / reps
  for out,expected in zip((a,b), data[::-1] if rounds % 2 else data): np.testing.assert_array_equal(out.numpy().view(np.uint32), expected.view(np.uint32))
  size = data[0].nbytes * rounds
  rate = size / seconds / 1e9
  nlinks = max(1, len(Device["TT"].links))
  print(f"{workers} workers x {count} KiB x {rounds} rounds = {size/2**20:g} MiB each way in {seconds*1e3:.3f} ms"
        f"  {rate:.2f} GB/s per direction  {2*rate:.2f} GB/s duplex  {rate/(50*nlinks):.1%} of {nlinks}x400G line rate")

if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--workers", type=int, default=64)
  p.add_argument("--kib", type=int, default=1024)
  p.add_argument("--rounds", type=int, default=65)
  p.add_argument("--reps", type=int, default=5)
  args = p.parse_args()
  if TT_LINK < 0: p.error("set TT_LINK to an Ethernet channel (e.g. 11, 11,13, or auto)")
  if min(vars(args).values()) <= 0: p.error("all arguments must be positive")
  bench(args.workers, args.kib, args.rounds, args.reps)
