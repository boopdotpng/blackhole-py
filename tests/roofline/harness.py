"""Shared measurement harness, hardware constants, and offline codegen helpers for roofline tests."""
from __future__ import annotations

import os
from dataclasses import dataclass
from statistics import median

import ml_dtypes
import numpy as np
import pytest

import tinybh as bh
from extra.bfp import pack_bfp4, pack_bfp8, unpack_bfp4, unpack_bfp8
from tinybh import dtypes
from tinybh.autogen import cfg, tensix as tt
from tinybh.runtime import Queue
from tinybh.runtime.abi import WALL_CLOCK_HZ

O = tt.TensixOp
TRIPS = 1001
FACES = 16
L1_BW = 128.0        # Nominal Blackhole per-port L1 datapath (1024-bit = 128 B/cycle).
NOC_BW = 64.0        # Bytes/cycle per NoC NIU direction (512-bit bus).
PCIE_PEAK_GBPS = 63.0  # PCIe Gen5 x16 practical wire ceiling.
ETH_LINK_GBPS = 49.15  # 400G Ethernet per-link per-direction payload peak.

HAVE_DEVICE = bool(int(os.getenv("TT_TEST_DEVICE") or 0) or os.getenv("TT_DEVICES"))
hw = pytest.mark.skipif(not HAVE_DEVICE, reason="set TT_TEST_DEVICE=1 or TT_DEVICES=<id> for Blackhole hardware")


@dataclass(frozen=True)
class Steady:
  floor: float  # True hardware minimum in cycles/trip.
  limit: float  # Tight current-compiler upper bound in cycles/trip.


def dtype_face_bytes(dtype, rows=16):
  if dtype is dtypes.bfp4: return 144
  if dtype is dtypes.bfp8: return 272
  return rows * 16 * dtype.itemsize


def pack_floor(faces, *, rows=16, dtype=dtypes.f32, row_major=False, start=0):
  pacrs = rows * ((start % 4 + faces + 3) // 4) if row_major else faces * ((rows + 3) // 4)
  nbytes = faces * dtype_face_bytes(dtype, rows)
  return max(nbytes / L1_BW, pacrs * (1.0 if dtype is dtypes.fp8e4m3 else 2.0) if rows >= 4 else float(pacrs))


def dram_peak_gbps(card) -> float:
  return card.grid.banks * 64.0  # 64 GB/s per GDDR6 channel (512 on P150, 448 on P100A).


def dram_b_per_cyc(card) -> float:
  return dram_peak_gbps(card) / (WALL_CLOCK_HZ / 1e3)


# ---- Single-core L1 measurement harness ----

def upload_l1(card, x, dtype, *, layout=bh.TILED, valid=None, tilize=False):
  if dtype in dtypes.bfps:
    raw, spec = bh.Buffer.pack_numpy(x, dtype, layout=layout)
    buf = bh.Buffer.l1(spec, device=card, cores=1)
    card.at(card.workers[0], buf.mem.addr).mv[:buf.nbytes] = raw.tobytes()
    return buf.replace(valid=valid) if valid is not None else buf
  if dtype is dtypes.f16 and x.dtype != np.float16:
    x = x.astype(np.float16)
  elif dtype is dtypes.fp8e4m3 and x.dtype != np.uint8:
    x = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
  buf = bh.Buffer.from_numpy(x, dtype, device=card, layout=None if tilize else layout, tilize=tilize, l1=True, cores=1)
  return buf.replace(valid=valid) if valid is not None else buf


def read_l1(buf):
  raw = buf.numpy(worker=0, raw=True)
  if buf.dtype is dtypes.bf16:
    return raw.view(ml_dtypes.bfloat16).astype(np.float32)
  return raw


def encode_dtype(arr, dtype, *, group=None, fp8_ftz=False):
  if dtype in (dtypes.bfp8, dtypes.bfp4):
    g = arr.shape[0] if group is None else group
    raw = (pack_bfp8 if dtype is dtypes.bfp8 else pack_bfp4)(arr, group=g)
    return raw, (unpack_bfp8 if dtype is dtypes.bfp8 else unpack_bfp4)(raw, group=g)
  if dtype is dtypes.fp8e4m3:
    raw = arr.astype(ml_dtypes.float8_e4m3fn)
    ref = raw.astype(np.float32)
    return raw.view(np.uint8), (np.where(np.abs(ref) < 2.0**-6, np.float32(0.0), ref) if fp8_ftz else ref)
  if dtype is dtypes.f16:
    h = arr.astype(np.float16)
    return h, h.astype(np.float32)
  if dtype is dtypes.bf16:
    return arr, arr.astype(ml_dtypes.bfloat16).astype(np.float32)
  return arr, arr


def run_l1(card, kernel, inputs, input_dtype=dtypes.f32, *, layout=bh.TILED, tilize=False, valid=None, **kw):
  dts = input_dtype if isinstance(input_dtype, tuple) else (input_dtype,) * len(inputs)
  lays = layout if isinstance(layout, tuple) else (layout,) * len(inputs)
  args = [upload_l1(card, x, dt, layout=lay, valid=valid, tilize=tilize) for x, dt, lay in zip(inputs, dts, lays, strict=True)]
  try:
    k = kernel if hasattr(kernel, "build") else bh.kernel(kernel, cores=1)
    out = k(*args, **kw)
    try:
      return tuple(read_l1(o) for o in out) if isinstance(out, tuple) else read_l1(out)
    finally:
      for o in (out if isinstance(out, tuple) else (out,)):
        if isinstance(o, bh.Buffer): o.free()
  finally:
    for a in args: a.free()


def check(result, expected, rtol=0, atol=0):
  if isinstance(result, tuple):
    for buf, ref in zip(result, expected, strict=True):
      check(buf, ref, rtol, atol)
    return
  actual = read_l1(result)
  if callable(expected):
    expected(actual)
  else:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=False)


def measure(card, name, enqueue, reference, hi, budget: Steady, *, lo=None, rtol=0, atol=0):
  lo = max(1, hi // 4) if lo is None else lo

  def sample(n):
    graph = Queue()
    result = enqueue(graph, n)
    run = graph.compile()
    try:
      run.run(wait=True)
      samples = []
      for _ in range(9):
        run.run(wait=True)
        ((_, us),) = run.timings_us()
        samples.append(us)
      check(result, reference(n), rtol, atol)
      assert min(samples) > 0
      return median(samples)
    finally:
      for b in (result if isinstance(result, tuple) else (result,)):
        if isinstance(b, bh.Buffer): b.free()

  elapsed = sample(hi) - sample(lo)
  assert elapsed > 0, f"{name}: non-positive steady-state time {elapsed}"
  actual = elapsed * WALL_CLOCK_HZ / (hi - lo)
  print(f"card {card.node} {name:30s} {actual:8.2f} cyc  floor {budget.floor:7.2f}  limit {budget.limit:7.2f}  "
        f"{budget.floor / actual:5.1%} of hw", flush=True)
  assert actual >= budget.floor * 0.98, f"{name}: {actual:.2f} < floor {budget.floor:.2f} (floor wrong or loop DCE'd)"
  assert actual <= budget.limit * 1.02, f"{name}: {actual:.2f} > limit {budget.limit:.2f}"
  return actual


def profile(card, name, builder, input_dtype, inputs, reference, hi, budget: Steady, *,
            rtol=0, atol=0, accumulated_rtol=None, valid=None, in_layout=bh.TILED, dynamic=False, check_one=True, **kwargs):
  template = bh.kernel(builder, cores=1, **kwargs)
  expected = reference if callable(reference) else (lambda _n, r=reference: r)

  def bind(n):
    return (template, dict(trips=n)) if dynamic else (template.specialize(trips=n), {})

  dts = input_dtype if isinstance(input_dtype, tuple) else (input_dtype,) * len(inputs)
  lays = in_layout if isinstance(in_layout, tuple) else (in_layout,) * len(inputs)
  args = [upload_l1(card, x, dt, layout=lay, valid=valid) for x, dt, lay in zip(inputs, dts, lays, strict=True)]
  try:
    if check_one:
      k1, sc1 = bind(1)
      res1 = k1(*args, **sc1)
      try: check(res1, expected(1), rtol, atol)
      finally:
        for b in (res1 if isinstance(res1, tuple) else (res1,)):
          if isinstance(b, bh.Buffer): b.free()

    def enqueue(graph, n):
      k, sc = bind(n)
      return k.enqueue(graph, *args, timed=True, **sc)

    return measure(card, name, enqueue, expected, hi, budget, rtol=rtol if accumulated_rtol is None else accumulated_rtol, atol=atol)
  finally:
    for a in args: a.free()


# ---- Multi-core / NoC measurement harness ----

def steady(name, tag, run_n, hi, lo, bound: Steady, verify_fn=None, *, samples=9):
  def sample(n):
    cg, res = run_n(n)
    cg.run(wait=True)
    ts = []
    for _ in range(samples):
      cg.run(wait=True)
      ts.append(max(t for _, t in cg.timings_us()))
    if verify_fn is not None: verify_fn(res, n)
    return median(ts)

  elapsed = sample(hi) - sample(lo)
  actual = elapsed * WALL_CLOCK_HZ / (hi - lo)
  print(f"{tag:8s} bound     {name:28s} {actual:8.2f} cyc vs {bound.floor:8.2f} hw "
        f"({bound.floor / actual:5.1%} of hw, limit {bound.limit:8.2f})", flush=True)
  assert actual >= bound.floor * 0.96, f"{name}: {actual:.2f} < hw floor {bound.floor:.2f} (check measurement/floor)"
  assert actual <= bound.limit, f"{name}: {actual:.2f} > limit {bound.limit:.2f} (hw floor {bound.floor:.2f})"
  return actual


def steady_kernel(card, k, args, hi, lo, name, bound: Steady, check_fn, *, outputs=False, free_output=True, flag_checks=None):
  def run_n(n):
    g = Queue()
    y = k.specialize(trips=n).enqueue(g, *args, timed=True)
    cg = g.compile(outputs=y if outputs else None)
    if flag_checks:
      flags = cg.ops[0].payload[0].flags
      for bit, want in flag_checks.items(): assert bool(flags & bit) == want, name
    return cg, y
  def verify(y, n):
    try: check_fn(y, n)
    finally:
      if free_output:
        for b in (y if isinstance(y, tuple) else (y,)): b.free()
  return steady(name, card.name, run_n, hi, lo, bound, verify)


def bw(name, tag, cg, total_bytes, hw_peak, min_gbps, *, samples=9):
  cg.run(wait=True)
  ts = []
  for _ in range(samples):
    cg.run(wait=True)
    ts.append(max(t for _, t in cg.timings_us()))
  us = median(ts)
  gbps = total_bytes / (us * 1e3)
  print(f"{tag:8s} bandwidth {name:28s} {gbps:6.1f} GB/s vs {hw_peak:5.1f} hw "
        f"({gbps / hw_peak:5.1%} of hw, {us:7.1f} us, min {min_gbps:.0f} GB/s)", flush=True)
  assert gbps >= min_gbps, f"{name}: {gbps:.1f} GB/s < min {min_gbps:.1f} GB/s"
  return gbps


# ---- Shared kernel builder & offline codegen helpers ----

def reload(g, x, *, trips, op=None, load=None, via_srca=False, via_srcb=False):
  def step():
    v = g._dst(load(x) if load else x, via_srca=via_srca, via_srcb=via_srcb)
    return g._dst(op(v)) if op else v
  for _ in g.loop(trips - 1): step()
  return step().pack()


def tx(code): return [tt.decode(tt.outline(w)) for ins in code for w in ins.words if w & 3 != 3]


def inner_loop(code):
  end = next(i for i, ins in enumerate(code) if ins.op == "blt")
  start = next(i for i, ins in enumerate(code[:end]) if ins.op == "label" and ins.label == code[end].label)
  return code[start + 1:end]


def mop_config(code):
  regs, words = {}, []
  for ins in code:
    if ins.op == "li": regs[ins.rd] = ins.imm
    elif ins.rd is not None: regs.pop(ins.rd, None)
    if ins.op == "sw" and regs.get(ins.rs1) == cfg.MOP_CFG: words.append((ins.imm, regs[ins.rs2]))
  assert [off for off, _ in words] == list(range(0, 36, 4)), words
  return [v for _, v in words]


def lower(builder, *args, to="emit", **options):
  return bh.kernel(builder, cores=1, **options).lower(*args, to=to)
