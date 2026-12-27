"""P150 GEMM throughput with 2D multicast, including the full DRAM result.

Run under the device lock with python3 -m examples.matmul_peak --device 0.
"""
import argparse
import statistics
from contextlib import ExitStack
from dataclasses import dataclass

import ml_dtypes
import numpy as np

import tinybh as bh
from tinybh.compiler import dsl
from tinybh import dtypes
from tinybh.runtime.abi import WALL_CLOCK_HZ

RM, RN, KT = 10, 3, 256  # 30 blocks of 64x64 per core, K = 4096
FORMATS = dtypes.f16 | dtypes.bf16 | dtypes.bfp8 | dtypes.fp8e4m3 | dtypes.bfp4


@dsl.kernel
def matmul_peak(a: bh.dram(("rows", "rm", "kt", 64, 16), FORMATS), b: bh.dram(("cols", "rn", "kt", 16, 64), FORMATS),
                *, slab=8, slab_last=80, b_stages=5, a_stages=6, fidelity=4):
  rows, rm, kt = a.shape[:-2]
  cols, rn = b.shape[:2]
  grid = bh.core.grid
  if (cols, rows) != grid.shape:
    raise ValueError(f"input grid {cols}x{rows} does not match {grid.label}")
  main = kt - slab_last
  if not 0 < main < kt or slab <= 0 or main % slab:
    raise ValueError("the initial slabs must exactly cover K before the final slab")
  row, col = bh.core.row, bh.core.col
  row_root = (bh.core.y % row.size, bh.core.y)
  col_root = (bh.core.x, (bh.core.x + 1) % col.size)
  partial = bh.l1.empty((rm, rn, 64, 64), dtypes.bf16)
  out = bh.dram.empty((bh.core.count, rm, rn, 64, 64), dtypes.bf16)

  def product(start, size, *, last=False):
    right = b[bh.core.x, :, start:start + size].multicast(to=col, root=col_root, depth=1 if last else b_stages)
    for r in bh.loop(rm):
      left = a[bh.core.y, r, start:start + size].multicast(to=row, root=row_root, depth=2 if last else a_stages)
      for j in bh.loop(rn):
        acc = bh.zeros((64, 64))
        for k in bh.loop(size):
          acc.mvmul(left[k].unpack_b(), right[j, k].unpack_a(), fidelity=fidelity)
        acc.pack(to=partial[r, j], add=start > 0)
        if last: out[bh.core.id, r, j] = partial[r, j]

  # Short initial slabs reduce startup. The longer final slab hides output writes.
  for span in bh.blocks(main, slab):
    product(span.start, span.length)
  product(main, slab_last, last=True)
  return out


@dsl.kernel
def convert(x, *, dtype):
  out = bh.dram.empty(x.shape, dtype)
  for i in bh.shard(x.shape[0]):
    out[i] = x[i].read().unpack_dst().pack(dtype)
  return out


@dataclass(frozen=True)
class RooflineConfig:
  name: str
  in_dtype: bh.DType
  fidelity: int
  slab: int
  slab_last: int
  b_stages: int
  a_stages: int
  ref_us: float

# Use BF16 for the 33.9 MB output. FP16 Pack_L1_Acc can turn small sums into NaNs.
CONFIGS: tuple[RooflineConfig, ...] = (
  RooflineConfig("fp16 HiFi4",      dtypes.f16, 4,  8,  80, 5, 6, 747.1),
  RooflineConfig("fp16 HiFi3",      dtypes.f16, 3,  8,  64, 5, 8, 569.3),
  RooflineConfig("fp16 HiFi2",      dtypes.f16, 2,  8,  80, 5, 6, 393.1),
  RooflineConfig("bf16 HiFi3",      dtypes.bf16, 3,  8,  64, 5, 8, 569.8),
  RooflineConfig("bf16 HiFi2",      dtypes.bf16, 2,  8,  80, 5, 6, 394.1),
  RooflineConfig("bfp8 (HiFi2)",    dtypes.bfp8, 2, 12,  88, 6, 8, 380.2),
  RooflineConfig("fp8_e4m3 (LoFi)", dtypes.fp8e4m3, 1, 16, 160, 5, 8, 204.8),
  RooflineConfig("bfp4 (LoFi)",     dtypes.bfp4, 1, 20, 196, 3, 8, 192.3),
)


def _decode(x):
  if x.dtype is dtypes.bf16:
    return x.numpy(raw=True).view(ml_dtypes.bfloat16).astype(np.float32)
  if x.dtype is dtypes.f16:
    return x.numpy(raw=True).astype(np.float32)
  decoded = convert(x.view(-1, 4, 16, 16), dtype=dtypes.f32)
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
  card = bh.device(device)
  cols, rows = card.grid.shape
  workers = len(card.all)
  flops = workers * RM * RN * KT * 2 * 64 * 64 * 16
  peak = workers * 4096 * WALL_CLOCK_HZ / 1e6
  rng = np.random.default_rng(42)

  def make(n):
    x = rng.standard_normal((n * KT, 4, 16, 16), dtype=np.float32) / np.float32(np.sqrt(KT * 16))
    return bh.Buffer.from_numpy(x, layout=bh.TILED, device=card)

  print(f"Card {device}, {workers} workers, K={KT * 16}, full DRAM read and write")
  print("Format             Median us   Min us    TF/s   FPU peak   Ref us   Accuracy")
  with ExitStack() as buffers:
    def keep(x):
      buffers.callback(x.free)
      return x

    a, b = keep(make(rows * RM)), keep(make(cols * RN))
    for dt in dict.fromkeys(cfg.in_dtype for cfg in selected):
      left = keep(convert(a, dtype=dt)).view(rows, RM, KT, 64, 16)
      right = keep(convert(b, dtype=dt)).view(cols, RN, KT, 16, 64)
      if verify:
        ref = _reference(left, right)
      for cfg in selected:
        if cfg.in_dtype is not dt:
          continue
        graph = bh.CommandGraph()
        out = matmul_peak.enqueue(graph, left, right, slab=cfg.slab, slab_last=cfg.slab_last, b_stages=cfg.b_stages,
                                  a_stages=cfg.a_stages, fidelity=cfg.fidelity, timed=True)
        keep(out)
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
  args = parser.parse_args()
  selected = [cfg for cfg in CONFIGS if any(s.strip().lower() in cfg.name.lower() for s in args.only.split(","))]
  if not selected or args.reps < 1:
    parser.error("select at least one config and a positive repetition count")
  run_silicon(selected, args.device, args.reps, not args.no_verify)


if __name__ == "__main__":
  main()
