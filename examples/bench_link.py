"""One-way TinyJit peer copies. Run with TT_LINK=11 python3 -m examples.bench_link."""
import argparse, time
import numpy as np
from tinybh import Device, Tensor, TinyJit
from tinybh.helpers import TT_LINK

def bench(src:str, dst:str, size:int, reps:int):
  @TinyJit
  def copy(x): return x.to(dst).realize()

  data = np.random.default_rng(42).integers(256, size=size, dtype=np.uint8)
  x = Tensor(data, device=src).realize()
  for _ in range(4): y = copy(x)
  Device[dst].synchronize()
  start = time.perf_counter()
  for _ in range(reps): y = copy(x)
  Device[dst].synchronize()
  seconds = (time.perf_counter() - start) / reps
  np.testing.assert_array_equal(y.numpy(), data)
  print(f"{src} -> {dst}  {size/2**20:g} MiB  {seconds*1e6:.1f} us  {size/seconds/1e9:.2f} GB/s")

if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--mib", type=int, default=128)
  p.add_argument("--reps", type=int, default=20)
  args = p.parse_args()
  if TT_LINK < 0: p.error("set TT_LINK to an Ethernet channel (e.g. 11, 11,13, or auto)")
  if min(args.mib, args.reps) <= 0: p.error("size and repetitions must be positive")
  for src,dst in (("TT", "TT:1"), ("TT:1", "TT")): bench(src, dst, args.mib << 20, args.reps)
