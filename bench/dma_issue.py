"""Cost of issuing DMAs from a kernel through the firmware (KAPI) calls, on one core: N iterations of each variant,
timed from the CP; reported per iteration in cycles, minus the empty loop."""
import io, contextlib
import tinybh as bh
from tinybh import dtypes
from tinybh.device import raw_zeros

N, T = 4096, 12   # iterations, transaction ids in rotation (one transfer each in flight)

@bh.kernel(grid=1)
def issue(k, src, *, variant: str, nbytes: int):
  buf = k.l1(16384, grid=True)
  flag = k.sflag(grid=True)
  tid = k.alloc_tids(T)
  with k.core("brisc"):
    for i in range(N):
      if variant == "loop": k.sync_set(flag, i)
      elif variant == "wait": k.dma_wait(tid + i % T)
      elif variant == "read":
        k.dma_wait(tid + i % T)
        k.dma_read(buf, src, nbytes, ext_off=(i % 64) * 16384, tid=tid + i % T)
      elif variant == "read_sync": k.dma_read(buf, src, nbytes, ext_off=(i % 64) * 16384)
    for t in bh.unroll(T): k.dma_wait(tid + t)
  if variant.startswith("write"):   # NCRISC drives NoC1: the same loop there
    with k.core("ncrisc"):
      for i in range(N):
        k._emit(bh.compiler.ir.DmaWait(tid + i % T, 1, (), (), True, sent_only=variant == "write"))
        k.dma_write(src, buf, nbytes, ext_off=(i % 64) * 16384, tid=tid + i % T, noc=1)
      for t in bh.unroll(T): k._emit(bh.compiler.ir.DmaWait(tid + t, 1, (), (), True))

def cycles(variant, nbytes=64):
  src = raw_zeros(64 * 16384 // 2, dtypes.bf16)
  issue(src, variant=variant, nbytes=nbytes).wait()
  best = 1e18
  for _ in range(3):
    with contextlib.redirect_stdout(io.StringIO()): issue(src, variant=variant, nbytes=nbytes, profile=True)
    best = min(best, src.device.last_profile.us)
  return best * 1350 / N

base = cycles("loop")
print(f"empty loop (+1 L1 store):         {base:7.1f} cycles/iter")
print(f"dma_wait call, nothing pending:   {cycles('wait') - base:7.1f}")
for nb in (64, 2048, 4096, 8192, 16384):
  c = cycles("read", nb) - base
  print(f"async read {nb:5d} B + wait old:   {c:7.1f}   ({nb / (c + base):5.1f} B/cycle)")
for nb in (64, 4096, 16384):
  for v in ("write", "write_acked"):
    c = cycles(v, nb) - base
    print(f"async {v:11s} {nb:5d} B + wait old: {c:7.1f}   ({nb / (c + base):5.1f} B/cycle)")
print(f"sync read 64 B (round trip):      {cycles('read_sync') - base:7.1f}")
