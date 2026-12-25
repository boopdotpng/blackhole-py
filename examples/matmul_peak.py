"""Verified 138-core 4096^3 FPU peak roofline GEMM across fp16, bf16, bfp8, fp8_e4m3, and bfp4.

Uses all 138 P150 workers (14x10 grid minus CP/DMA at (13,8) and (13,9)) with 2D NoC0/NoC1 multicast
and a two-stage K-slab schedule: small initial slabs minimize cold-start prologue and keep the
double-buffered weight ring inside the unpacker's 256 KiB SETADC window, while a disjoint pinned
final slab prefetches behind the main loop and streams all 33.9 MB of C writes to DRAM behind compute.

Offline compile check:  python3 -m examples.matmul_peak --offline
Explain all kernels:    python3 -m examples.matmul_peak --offline --explain
Live silicon roofline:  flock /tmp/tt-device.lock python3 -m examples.matmul_peak --device 1
"""
from __future__ import annotations
import argparse, statistics
from dataclasses import dataclass
import numpy as np
from tinybh import (CommandGraph, Mut, Tensor, Tile, bf16, bfp4, bfp8, coord, core, dram, dst, f16, f32,
                    fp8e4m3, fpu, get_card, grid, kernel, l1, loop, noc, pack, rect, shard, unpack, where)
from tinybh.card import WALL_CLOCK_HZ
from tinybh.dtype import DType
from tinybh.hw.program import GRID_ROWS, L1_END

COLS, ROWS, WORKERS = grid().cols, GRID_ROWS, grid().workers
RM, RN, KT = 10, 3, 256  # 30 blocks of 4x4 (64x64) = 480 faces per core, K = 4096

@kernel(cores=WORKERS)
def matmul_peak(a: Tile[f16 | bf16 | bfp8 | fp8e4m3 | bfp4, "rows", "rm", "kt", 4],
                b: Tile[f16 | bf16 | bfp8 | fp8e4m3 | bfp4, "cols", "rn", "kt", 4],
                c: Mut[Tile[f16 | bf16, "workers", "rm", "rn", 4, 4]],
                *, slab: int = 8, slab_last: int = 80, b_stages: int = 5, a_stages: int = 6,
                la_last_stages: int = 2, fidelity: int = 4, write_c: bool = True):
  rows, rm, kt = a.tiles[:3]
  cols, rn = b.tiles[:2]
  kt_main = kt - slab_last
  n_slabs = kt_main // slab
  if kt_main <= 0 or kt_main % slab:
    raise ValueError(f"invalid slab schedule: slab={slab}, slab_last={slab_last}, kt={kt}")

  # Irregular 14x10 minus (13,8)/(13,9) 2D multicast: NoC0 rows share A, NoC1 cols share B.
  row_w = where(core.y < rows - 2, cols, cols - 1)
  col_h = where(core.x < cols - 1, rows, rows - 2)
  share_x = rect(0, core.y, row_w, 1, root=coord(core.y % cols, core.y), noc=0)
  share_w = rect(core.x, 0, 1, col_h, root=coord(core.x, (core.x + 1) % col_h), noc=1)

  buf = l1.alloc(Tile[c.dtype, rm, rn, 4, 4])

  # Pin the epilogue A/B buffers at the top of L1 so they never alias Stage 1's rings;
  # BRISC and NCRISC prefetch them while TRISC0/1 finish the final main slabs.
  lb_last_spec = Tile[b.dtype, rn, slab_last, 4]
  la_last_spec = Tile[a.dtype, slab_last, 4]
  lb_last_at = (L1_END - lb_last_spec.nbytes) & ~63
  la_last_at = (lb_last_at - la_last_spec.nbytes * la_last_stages) & ~63
  lb_last = l1.alloc(lb_last_spec, at=lb_last_at)
  la_last_buf = l1.alloc(la_last_spec, stages=la_last_stages, at=la_last_at)

  # Stage 1: small slabs keep cold start tiny and lb within the 256 KiB SETADC window.
  for s in loop(n_slabs):
    k0 = s * slab
    lb = noc.read(b[core.x, :, k0:k0 + slab], multicast=share_w, stages=b_stages)
    for r in loop(rm):
      la = noc.read(a[core.y, r, k0:k0 + slab], multicast=share_x, stages=a_stages)
      for j in loop(rn):
        acc = dst.alloc(Tile[f32, 4, 4], stages=2)
        for k in loop(slab):
          fpu.mvmul(acc, unpack.b(la[k]), unpack.a(lb[j, k]), fidelity=fidelity)
        pack(acc, to=buf[r, j], add=s > 0)

  # Stage 2: large final slab gives NCRISC a full ~100+ us window to drain all 33.9 MB of C to DRAM.
  noc.read(b[core.x, :, kt_main:kt], to=lb_last, multicast=share_w)
  for r in loop(rm):
    noc.read(a[core.y, r, kt_main:kt], to=la_last_buf, multicast=share_x)
    for j in loop(rn):
      acc = dst.alloc(Tile[f32, 4, 4], stages=2)
      for k in loop(slab_last):
        fpu.mvmul(acc, unpack.b(la_last_buf[k]), unpack.a(lb_last[j, k]), fidelity=fidelity)
      pack(acc, to=buf[r, j], add=True)
      if write_c:
        noc.write(buf[r, j], to=c[core.id, r, j])

@kernel(cores=WORKERS)
def _encode(x: Tile[f32 | f16, "n", 4], *, dtype: DType):
  out = dram.alloc(Tile[dtype, x.tiles[0], 4])
  for i in shard(x.tiles[0]):
    noc.write(pack(unpack.dst(noc.read(x[i], stages=2)), dtype=dtype), to=out[i])
  return out

@kernel(cores=WORKERS)
def _decode(x: Tile[bfp8 | bfp4 | fp8e4m3, "n", 4], *, out_dtype: DType):
  out = dram.alloc(Tile[out_dtype, x.tiles[0], 4])
  for i in shard(x.tiles[0]):
    noc.write(pack(unpack.dst(unpack.a(noc.read(x[i], stages=2))), dtype=out_dtype), to=out[i])
  return out

@dataclass(frozen=True)
class RooflineConfig:
  name: str
  in_dtype: DType
  out_dtype: DType
  fidelity: int
  slab: int
  slab_last: int
  b_stages: int
  a_stages: int
  ref_us: float

# All configs pack into bf16 L1/DRAM C (33.9 MB) because Blackhole's FP16 Pack_L1_Acc hardware
# turns subnormal sums (< 2^-15) into 0x7fff (NaN), whereas BF16 Pack_L1_Acc is exact RNE.
CONFIGS: tuple[RooflineConfig, ...] = (
  RooflineConfig("fp16 HiFi4",      f16,     bf16, 4,  8,  80, 5, 6, 747.1),
  RooflineConfig("fp16 HiFi3",      f16,     bf16, 3,  8,  64, 5, 8, 569.3),
  RooflineConfig("fp16 HiFi2",      f16,     bf16, 2,  8,  80, 5, 6, 393.1),
  RooflineConfig("bf16 HiFi3",      bf16,    bf16, 3,  8,  64, 5, 8, 569.8),
  RooflineConfig("bf16 HiFi2",      bf16,    bf16, 2,  8,  80, 5, 6, 394.1),
  RooflineConfig("bfp8 (HiFi2)",    bfp8,    bf16, 2, 12,  88, 6, 8, 380.2),
  RooflineConfig("fp8_e4m3 (LoFi)", fp8e4m3, bf16, 1, 16, 160, 5, 8, 204.8),
  RooflineConfig("bfp4 (LoFi)",     bfp4,    bf16, 1, 16, 208, 3, 8, 192.3),
)

def _to_f32(t: Tensor) -> np.ndarray:
  raw = t.numpy()
  if t.dtype is f16: return raw.astype(np.float32)
  if t.dtype is bf16: return (raw.astype(np.uint32) << 16).view(np.float32)
  return raw

def _encode_inputs(a_f32: Tensor, b_f32: Tensor, dt: DType, card):
  if dt is fp8e4m3:
    a_h, b_h = _encode(a_f32, dtype=f16), _encode(b_f32, dtype=f16)
    a_q, b_q = _encode(a_h, dtype=fp8e4m3), _encode(b_h, dtype=fp8e4m3)
    a_h.free(); b_h.free()
  else:
    a_q, b_q = _encode(a_f32, dtype=dt), _encode(b_f32, dtype=dt)
  return a_q.view(ROWS, RM, KT, 4, 16, 16), b_q.view(COLS, RN, KT, 4, 16, 16)

def _decode_for_ref(t: Tensor) -> np.ndarray:
  if t.dtype in (f16, bf16): return _to_f32(t)
  out_dt = f16 if t.dtype is fp8e4m3 else f32
  dec = _decode(t.view(-1, 4, 16, 16), out_dtype=out_dt)
  arr = _to_f32(dec).reshape(t.shape)
  dec.free()
  return arr

def _verify_all(a_dec: np.ndarray, b_dec: np.ndarray, c_out: Tensor, cols: int, workers: int) -> tuple[float, float]:
  # A_full: [ROWS * RM * 64, 4096], B_full: [4096, cols * RN * 64]
  A = a_dec.transpose(0, 1, 3, 4, 2, 5).reshape(ROWS * RM * 64, KT * 16)
  B = b_dec.transpose(2, 4, 0, 1, 3, 5).reshape(KT * 16, cols * RN * 64)
  ref = (A.astype(np.float32) @ B.astype(np.float32)).reshape(ROWS, RM * 64, cols, RN * 64)
  got = _to_f32(c_out).transpose(0, 1, 3, 5, 2, 4, 6).reshape(workers, RM * 64, RN * 64)
  # Match every worker cid = x * ROWS + y against ref[y, :, x, :]
  xs = np.arange(workers) // ROWS
  ys = np.arange(workers) % ROWS
  ref_w = ref[ys, :, xs, :]
  diff = np.abs(got - ref_w)
  err = float(np.mean(diff))
  cos = float(np.sum(got.astype(np.float64) * ref_w.astype(np.float64)) /
              (np.linalg.norm(got.astype(np.float64)) * np.linalg.norm(ref_w.astype(np.float64)) + 1e-12))
  return err, cos

def run_offline(selected: list[RooflineConfig], explain: bool):
  print(f"Offline compile check ({WORKERS} workers, {RM}x{RN}=30 4x4 blocks/core, K={KT * 16})")
  for cfg in selected:
    sa = Tile[cfg.in_dtype, ROWS, RM, KT, 4]
    sb = Tile[cfg.in_dtype, COLS, RN, KT, 4]
    sc = Tile[cfg.out_dtype, WORKERS, RM, RN, 4, 4]
    kw = dict(slab=cfg.slab, slab_last=cfg.slab_last, b_stages=cfg.b_stages, a_stages=cfg.a_stages,
              fidelity=cfg.fidelity, write_c=True)
    prog = matmul_peak.compile(sa, sb, sc, **kw)
    print(f"  {cfg.name:16s}  image={len(prog.image):4d} B  l1_end={prog.l1_end:#x} ({prog.l1_end / 1024:6.1f} KiB)")
    if explain: matmul_peak.explain(sa, sb, sc, **kw)

def run_silicon(selected: list[RooflineConfig], device: int, reps: int, verify: bool):
  card = get_card(device)
  cols, workers = card.grid.cols, len(card.workers)
  if (cols, workers) != (COLS, WORKERS):
    raise RuntimeError(f"card {device} has {workers} workers ({cols} cols), compiled for {WORKERS} workers ({COLS} cols); set TT_GRID={cols},{card.grid.banks}")
  flops = workers * RM * RN * KT * (4 * 4 * 2 * 16 * 16 * 16)
  c_mb = workers * RM * RN * 16 * 256 * 2 / 1e6
  peak_lofi_tfs = workers * 4096 * (WALL_CLOCK_HZ * 1e6) / 1e12

  rng = np.random.default_rng(42)
  scale = np.float32(1.0 / np.sqrt(KT * 16))
  a_np = (rng.standard_normal((ROWS * RM * KT, 4, 16, 16), dtype=np.float32) * scale).astype(np.float32)
  b_np = (rng.standard_normal((COLS * RN * KT, 4, 16, 16), dtype=np.float32) * scale).astype(np.float32)
  a_f32 = Tensor.from_numpy(a_np, device=card)
  b_f32 = Tensor.from_numpy(b_np, device=card)

  print(f"Verified {workers}-Core 4096^3 Roofline Results (Card {device}, {WALL_CLOCK_HZ / 1000:.2f} GHz, Full DRAM + {c_mb:.1f} MB C Write)")
  print(f"{'Dtype / Fidelity':<17s}  {'Median / Min':<19s}  {'Grid TF/s':>9s}  {'% FPU Peak':>10s}  {'Exposed +C':>10s}  {'Ref':>8s}  {'Accuracy'}")
  print("-" * 104)

  encoded: dict[DType, tuple[Tensor, Tensor]] = {}
  decoded: dict[DType, tuple[np.ndarray, np.ndarray]] = {}
  try:
    for cfg in selected:
      if cfg.in_dtype not in encoded:
        encoded[cfg.in_dtype] = _encode_inputs(a_f32, b_f32, cfg.in_dtype, card)
      a_q, b_q = encoded[cfg.in_dtype]
      c = Tensor.empty(Tile[cfg.out_dtype, workers, RM, RN, 4, 4], device=card)
      kw = dict(slab=cfg.slab, slab_last=cfg.slab_last, b_stages=cfg.b_stages, a_stages=cfg.a_stages, fidelity=cfg.fidelity)

      # Measure both full C write and no-C compute to report Exposed +C.
      timings = {}
      for wc in (False, True):
        g = CommandGraph()
        for _ in range(reps):
          g.launch(matmul_peak, a_q, b_q, c, write_c=wc, timed=True, **kw)
        cg = g.compile()
        cg.run(wait=True)  # warmup
        cg.run(wait=True)
        ts = [us for _, us in cg.timings_us()]
        timings[wc] = (statistics.median(ts), min(ts))

      med, mn = timings[True]
      med_nc, _ = timings[False]
      tfs = flops / (med * 1e-6) / 1e12
      pct = tfs / (peak_lofi_tfs / cfg.fidelity) * 100.0
      exp_c = med - med_nc

      acc_str = "skipped"
      if verify:
        if cfg.in_dtype not in decoded:
          decoded[cfg.in_dtype] = (_decode_for_ref(a_q), _decode_for_ref(b_q))
        err, cos = _verify_all(*decoded[cfg.in_dtype], c, cols, workers)
        acc_str = f"err={err:.4f}, cos={cos:.6f}"
        assert cos > 0.9999, f"{cfg.name} accuracy failed: err={err:.4f}, cos={cos:.6f}"

      print(f"{cfg.name:<17s}  {med:6.1f} us ({mn:6.1f})  {tfs:9.1f}  {pct:9.1f}%  {exp_c:+7.1f} us  {cfg.ref_us:5.1f} us  {acc_str}")
      c.free()
  finally:
    for a_q, b_q in encoded.values():
      a_q.free(); b_q.free()
    a_f32.free(); b_f32.free()

def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--device", type=int, default=0, help="Blackhole card index (default: 0)")
  p.add_argument("--reps", type=int, default=12, help="Timed launches per graph (default: 12)")
  p.add_argument("--only", type=str, default="", help="Comma-separated substring filter on config names")
  p.add_argument("--offline", action="store_true", help="Compile offline without opening a card")
  p.add_argument("--explain", action="store_true", help="Print kernel explain() output in offline mode")
  p.add_argument("--no-verify", action="store_true", help="Skip full 33.9 MB CPU reference check")
  args = p.parse_args()

  selected = list(CONFIGS)
  if args.only:
    pats = [s.strip().lower() for s in args.only.split(",") if s.strip()]
    selected = [c for c in CONFIGS if any(pat in c.name.lower() for pat in pats)]
    if not selected: raise SystemExit(f"no configs matched --only={args.only!r}")

  if args.offline: run_offline(selected, args.explain)
  else: run_silicon(selected, args.device, args.reps, not args.no_verify)

if __name__ == "__main__": main()
