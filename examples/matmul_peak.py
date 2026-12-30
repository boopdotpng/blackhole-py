"""P150 GEMM throughput with 2D multicast, including the full DRAM result.

Inspect with python3 -m examples.matmul_peak --offline --explain.
Run with flock /tmp/tt-device.lock python3 -m examples.matmul_peak --device 0.
"""
import argparse
import statistics
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import groupby

import ml_dtypes
import numpy as np

import tinybh as bh
from tinybh import dtypes
from tinygrad.dtype import DType
from tinybh.runtime import P150, Queue, get_card
from tinybh.runtime.abi import WALL_CLOCK_HZ

RM, RN, KT = 10, 3, 256  # 30 blocks of 64x64 per core, K = 4096
FORMATS = (dtypes.f16, dtypes.bf16, dtypes.bfp8, dtypes.fp8e4m3, dtypes.bfp4)


def matmul_peak(g, a, b, *, slab=8, slab_first=None, slab_last=80, b_stages=5, a_stages=6, fidelity=4):
  rows, rm, kt = a.shape[:-2]
  cols, rn, bk = b.shape[:-2]
  c = g.core
  if (cols, rows) != c.grid.shape: raise ValueError(f"input grid {cols}x{rows} does not match {c.grid.shape}")
  if a.dtype not in FORMATS or b.dtype not in FORMATS: raise TypeError("unsupported matmul input dtype")
  if kt != bk or a.shape[-2:] != (64, 16) or b.shape[-2:] != (16, 64): raise ValueError("expected matching K and 64x16 by 16x64 blocks")
  main = kt - slab_last - (slab_first or 0)
  if main <= 0 or slab <= 0 or main % slab: raise ValueError("full slabs must cover K between the peeled ends")
  row_root = (c.y % c.row.size, c.y)
  col_root = (c.x, (c.x + 1) % c.col.size)
  partial = g.l1((rm, rn, 64, 64), dtypes.bf16)
  out = g.dram((c.count, rm, rn, 64, 64), dtypes.bf16)

  # A short first slab avoids intermittent startup stalls in 16-bit HiFi2 on P150.
  # The longer final slab overlaps computation and output writes.
  def run_slab(start, length, *, first=False, last=False):
    peeled = last or (slab_first is not None and first)
    sl = slice(start, start + length)
    right = b[c.x, :, sl].mcast(to=c.col, root=col_root, depth=1 if peeled else b_stages)
    for r in g.loop(rm):
      left = a[c.y, r, sl].mcast(to=c.row, root=row_root, depth=2 if peeled else a_stages)
      for j in g.loop(rn):
        for k, s in g.loop(length, carry=dict(acc=bh.zeros((64, 64)))):
          s.next(acc=s.acc + left[k].matmul(right[j, k], fidelity=fidelity))
        s.acc.pack(to=partial[r, j], add=False if first else (True if last or slab_first else start > 0))
        if last: out[c.id, r, j] = partial[r, j]

  lo = slab_first or 0
  if slab_first: run_slab(0, slab_first, first=True)
  for bi in g.loop(main // slab): run_slab(lo + bi * slab, slab)
  run_slab(kt - slab_last, slab_last, last=True)
  return out


def convert(g, x, *, dtype):
  out = g.dram(x.shape, dtype)
  for i in g.shard(x.shape[0]): out[i] = x[i].read(depth=2).pack(dtype)
  return out


@dataclass(frozen=True)
class RooflineConfig:
  name: str
  in_dtype: DType
  fidelity: int
  slab: int
  slab_last: int
  b_stages: int
  a_stages: int
  ref_us: float
  slab_first: int | None = None

  def kernel(self):
    return bh.kernel(matmul_peak, slab=self.slab, slab_first=self.slab_first, slab_last=self.slab_last,
                     b_stages=self.b_stages, a_stages=self.a_stages, fidelity=self.fidelity)


# Use BF16 for the 33.9 MB output. FP16 Pack_L1_Acc can turn small sums into NaNs.
CONFIGS: tuple[RooflineConfig, ...] = (
  RooflineConfig("fp16 HiFi4",      dtypes.f16, 4, 10,  76, 4, 8, 747.1),
  RooflineConfig("fp16 HiFi3",      dtypes.f16, 3, 10,  76, 4, 8, 569.3),
  RooflineConfig("fp16 HiFi2",      dtypes.f16, 2, 10,  74, 4, 8, 393.1, slab_first=2),
  RooflineConfig("bf16 HiFi3",      dtypes.bf16, 3, 10,  76, 4, 8, 569.8),
  RooflineConfig("bf16 HiFi2",      dtypes.bf16, 2, 10,  74, 4, 8, 394.1, slab_first=2),
  RooflineConfig("bfp8 (HiFi2)",    dtypes.bfp8, 2, 18, 148, 4, 8, 380.2),
  RooflineConfig("fp8_e4m3 (LoFi)", dtypes.fp8e4m3, 1, 16, 160, 5, 8, 204.8),
  RooflineConfig("bfp4 (LoFi)",     dtypes.bfp4, 1, 16, 208, 3, 8, 192.3),
)


def _decode(x):
  if x.dtype is dtypes.bf16:
    return x.numpy(raw=True).view(ml_dtypes.bfloat16).astype(np.float32)
  if x.dtype is dtypes.f16:
    return x.numpy(raw=True).astype(np.float32)
  decoded = bh.kernel(convert, dtype=dtypes.f32)(x.view(-1, 4, 16, 16))
  try:
    return decoded.numpy(raw=True).reshape(*x.tiles, 16, 16)
  finally:
    decoded.free()


def _reference(left, right):
  rows, cols = left.shape[0], right.shape[0]
  left = left.view(rows, RM, KT, 4, 16, 16)
  right = right.view(cols, RN, KT, 4, 16, 16)
  a = _decode(left).transpose(0, 1, 3, 4, 2, 5).reshape(rows * RM * 64, KT * 16)
  b = _decode(right).transpose(2, 4, 0, 1, 3, 5).reshape(KT * 16, cols * RN * 64)
  ref = (a @ b).reshape(rows, RM * 64, cols, RN * 64)
  x, y = divmod(np.arange(len(left.card.all)), rows)
  return ref[y, :, x, :]


def _verify_all(ref, out):
  got = _decode(out).transpose(0, 1, 3, 5, 2, 4, 6).reshape(ref.shape)
  def dot(x, y):
    return np.einsum("wij,wij->w", x, y, dtype=np.float64)
  cos = dot(got, ref) / np.sqrt(dot(got, got) * dot(ref, ref))
  return np.abs(got - ref).mean(), cos.min()


def run_silicon(selected, device, reps, verify):
  card = get_card(device)
  cols, rows = card.grid.shape
  workers = len(card.all)
  flops = workers * RM * RN * KT * 2 * 64 * 64 * 16
  peak = workers * 4096 * WALL_CLOCK_HZ / 1e6
  rng = np.random.default_rng(42)

  def make(n):
    x = rng.standard_normal((n * KT, 4, 16, 16), dtype=np.float32) / np.float32(np.sqrt(KT * 16))
    return bh.Buffer.from_numpy(x, layout=bh.TILED, device=card)

  print(f"Card {device}, {workers} workers, K={KT * 16}, full DRAM read and write")
  print("Format             Median us   Min us    TF/s   FPU peak    v3 us   Accuracy")
  with ExitStack() as buffers:
    def keep(x):
      buffers.callback(x.free)
      return x

    a, b = keep(make(rows * RM)), keep(make(cols * RN))
    for dt, configs in groupby(selected, key=lambda cfg: cfg.in_dtype):
      encode = bh.kernel(convert, dtype=dt)
      left = keep(encode(a)).view(rows, RM, KT, 64, 16)
      right = keep(encode(b)).view(cols, RN, KT, 16, 64)
      if verify: ref = _reference(left, right)
      for cfg in configs:
        graph = Queue()
        out = keep(cfg.kernel().enqueue(graph, left, right, timed=True))
        run = graph.compile()
        run.run(wait=True)
        samples = []
        for _ in range(reps):
          run.run(wait=True)
          samples.append(run.timings_us()[0][1])
        med = statistics.median(samples)
        tfs = flops / (med * 1e6)
        accuracy = "skipped"
        if verify:
          err, cos = _verify_all(ref, out)
          accuracy = f"MAE={err:.6f}, min cos={cos:.6f}"
        print(f"{cfg.name:<17s} {med:10.1f} {min(samples):8.1f} {tfs:7.1f} {tfs * cfg.fidelity / peak:9.1%}"
              f" {cfg.ref_us:8.1f}   {accuracy}", flush=True)
        if verify and not cos > 0.9999:
          raise AssertionError(f"{cfg.name} accuracy failed with {accuracy}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", type=int, default=0)
  parser.add_argument("--reps", type=int, default=12)
  parser.add_argument("--only", default="", help="comma-separated substrings of config names")
  parser.add_argument("--no-verify", action="store_true")
  parser.add_argument("--offline", action="store_true", help="compile the P150 schedules without opening a device")
  parser.add_argument("--explain", action="store_true", help="show the offline schedules and resource assignments")
  args = parser.parse_args()
  selected = [cfg for cfg in CONFIGS if any(s.strip().lower() in cfg.name.lower() for s in args.only.split(","))]
  if not selected or args.reps < 1:
    parser.error("select at least one config and a positive repetition count")
  if args.offline or args.explain:
    for cfg in selected:
      a = bh.Buffer((P150.rows, RM, KT, 64, 16), cfg.in_dtype)
      b = bh.Buffer((P150.cols, RN, KT, 16, 64), cfg.in_dtype)
      p = cfg.kernel().lower(a, b, grid=P150)
      print(f"{cfg.name:<17s} {len(p.binary.image)} B image, L1 through {p.binary.l1_end:#x}")
      if args.explain: print(p.summary())
  else:
    run_silicon(selected, args.device, args.reps, not args.no_verify)


if __name__ == "__main__":
  main()
