"""The matmul of extra/tt/matmul.py on random BF16 data: checked against numpy on some of the cores, and timed.
DEV=:1+TT python3 -m extra.tt.bench_matmul"""
import contextlib, io
import numpy as np
from tinybh import Device, Tensor
from tinybh.helpers import Context, GlobalCounters
from examples.matmul import Plan, matmul

def bf16(a:np.ndarray) -> np.ndarray: return (a.astype(np.float32).view(np.uint32) + 0x7fff >> 16).astype(np.uint16)
def f32(a:np.ndarray) -> np.ndarray: return (a.astype(np.uint32) << 16).view(np.float32)

def bench(p:Plan, runs:int=12, check:tuple[int, ...]|None=None) -> tuple[float, float, float]:
  """(median us, share of the FPU's peak, worst error against numpy)"""
  rng, data = np.random.default_rng(42), {}
  for n,s in p.shapes.items():
    if n != "C": data[n] = bf16(rng.standard_normal((*s, 16, 16), dtype=np.float32) / (p.k*16)**0.5)
  ts, fxn = [Tensor(v.reshape(-1)).realize() for v in data.values()], matmul(p)
  size, us = int(np.prod(p.shapes["C"])) * 256, []
  out = Tensor(np.zeros(size, np.uint16)).realize()
  for i in range(runs + 1):
    out = Tensor.custom_kernel(out, *ts, fxn=fxn)[0]
    t = GlobalCounters.time_sum_s
    with contextlib.redirect_stdout(io.StringIO()), Context(DEBUG=2): out.realize()
    Device[Device.DEFAULT].synchronize()
    if i: us.append((GlobalCounters.time_sum_s - t) * 1e6)
  got, err = f32(out.numpy()).reshape(*p.shapes["C"][:3], 4, 4, 16, 16), 0.0
  for c in check if check is not None else sorted({0, 9 % p.cores, 64 % p.cores, p.cores-8 if p.cores > 8 else 0, p.cores-1}):
    A = np.concatenate([f32(data["A0"][c % 10]).transpose(1, 0, 2, 3, 4, 5).reshape(p.bm, -1, 4, 16, 16),
                        f32(data["A1"][c % 10]).reshape(p.bm, -1, 4, 16, 16)], 1)
    B = np.concatenate([f32(data[n][c // 10]).transpose(1, 0, 2, 3, 4, 5).reshape(p.bn, -1, 4, 16, 16) for n in ("B0", "B1")], 1)
    # A's faces are m x k, B's k x n
    l, r = A.transpose(0, 2, 3, 1, 4).reshape(p.bm*64, -1), B.transpose(1, 3, 0, 2, 4).reshape(p.k*16, p.bn*64)
    ref = (l @ r).reshape(p.bm, 4, 16, p.bn, 4, 16).transpose(0, 3, 1, 4, 2, 5)
    err = max(err, float(np.abs(got[c] - ref).max()))
  med = sorted(us)[len(us)//2]
  # an MVMUL is 8 x 16 x 16 multiplies and adds a cycle, a phase each
  return med, p.bm*p.bn*32*p.k*p.phases / (med * 1350), err

if __name__ == "__main__":
  for p in (Plan(), Plan(cores=130)):
    us, share, err = bench(p)
    print(f"{p.cores} cores {p.bm*64}x{p.bn*64}x{p.k*16} each, {p.phases} phases: {us:.1f} us, {share:.1%} of peak, "
          f"{2*p.cores*p.bm*p.bn*4096*p.k*16/us/1e6:.1f} TF/s, max error {err:.4f}", flush=True)
