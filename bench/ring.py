"""Streaming the same bytes through a ring buffer on every core of a group: the CB byte FIFO with a multicasting
producer. The group's first core reads chunk c from DRAM into ring slot c % R (BRISC, D reads in flight); its NCRISC
multicasts the slot to the group on NoC1, followed by the producer count (the flag) every F chunks; consumers wait
for the count, use the chunk, and return a credit to the producer: an atomic +1 on credit[slot] (per-slot counters:
the producer refills slot s for its k-th reuse once credit[s] >= (G - 1) * k, which a fast consumer can't fake).
Launch 13 x 10 = 130 workers. Groups: col (13 rings of 10, concurrently) or all (one ring of 130)."""
import sys, io, contextlib, itertools
import tinybh as bh
from tinybh import dtypes
from tinybh.compiler.ir import Rect

GX, GY, C = 13, 10, 16384

@bh.kernel(grid=(GX, GY))
def ring(k, src, *, S: int, R: int, F: int, group: str, work: int):
  n, D = S // C, max(1, min(4, R - F))   # in-flight reads + flag batch <= slots, or a credit waits on its own flag
  buf = k.l1(R * C, grid=True)
  x, y = k.core_x, k.core_y
  G, lead, rect, home = {"col": (GY, y.eq(0), Rect(x, 0, x, GY - 1), (x, 0)),
                         "all": (GX * GY, k.core_id.eq(0), Rect(0, 0, GX - 1, GY - 1), (0, 0))}[group]
  prod = k.sflag(grid=True)        # consumers: chunks multicast so far (the producer count)
  landed = k.sflag(grid=True)      # producer: chunks read (BRISC -> NCRISC)
  credit = k.sflag(R, grid=True)   # producer: consumers done with slot s, summed over its reuses
  tid = k.alloc_tids(D)
  with k.core("brisc"):
    if lead:
      for i in range(n):
        if i >= D:   # publish the oldest read before anything that can block on the consumers
          k.dma_wait(tid + (i - D) % D)
          k.sync_set(landed, i - D + 1)
        if i >= R: k.wait(credit, (G - 1) * (i // R), idx=i % R, role="brisc")   # slot i % R free again
        k.dma_read(buf, src, C, l1_off=(i % R) * C, ext_off=i * C, tid=tid + i % D)
      for t in bh.unroll(D):
        j = n - D + t
        if j >= 0:
          k.dma_wait(tid + j % D)
          k.sync_set(landed, j + 1)
      for s in bh.unroll(R):   # every credit back before the kernel ends (they are atomics into this core)
        k.wait(credit, (G - 1) * ((n - s + R - 1) // R), idx=s, role="brisc")
    else:
      for c in range(n):
        k.wait(prod, c + 1, role="brisc")
        if work:
          for _ in range(work): k.sync_set(landed, c)   # stand-in for using the chunk: `work` L1 stores
        k.sync_add(credit, 1, idx=c % R, remote=home, noc=0)
  with k.core("ncrisc"):
    if lead:
      for c in range(n):
        k.wait(landed, c + 1, role="ncrisc")
        if (c + 1) % F == 0 or c == n - 1:
          k.dma_mcast(buf, buf, rect, C, prod, c + 1, noc=1, off=(c % R) * C, include_self=False)
        else:
          k.dma_mcast(buf, buf, rect, C, None, 0, noc=1, off=(c % R) * C, include_self=False)

def run(S, R, F, group, work=0, reps=3):
  src = bh.Buffer(bh.Device(0), (S // 2,), dtypes.bf16)
  kw = dict(S=S, R=R, F=F, group=group, work=work)
  ring(src, **kw).wait()
  best = 1e18
  for _ in range(reps):
    with contextlib.redirect_stdout(io.StringIO()): ring(src, profile=True, **kw)
    best = min(best, src.device.last_profile.us)
  return best

if __name__ == "__main__":
  S = 4 << 20
  for group, R, F in itertools.product(("col", "all"), (2, 4, 8), (1, 2)):
    if F > 1 and R < 4: continue
    us = run(S, R, F, group)
    print(f"{group:3s} ring {R} x 16K, flag every {F}: {us:7.1f} us  {S / us / 1e3:6.2f} GB/s into each core", flush=True)
