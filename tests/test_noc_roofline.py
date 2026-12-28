"""NoC, DRAM, PCIe DMA, firmware ABI, collective, and distributed Ethernet rooflines on Blackhole silicon.

Measures steady-state cycles `(time(hi) - time(lo)) / (hi - lo)` against `Steady(floor, limit)`
(true hardware minimum vs current-compiler regression ceiling) and GB/s against nominal hardware peak.
Default single-card tests use logical device 0 via `Cluster([0], eth=False)` (honoring `TT_DEVICES`);
distributed tests run across two cards when `len(visible_cards()) >= 2` and skip when pinned to one card.
"""
from __future__ import annotations

import os
import random
import struct
from dataclasses import dataclass
from statistics import median

import numpy as np
import pytest

import tinybh as bh
from extra.bfp import pack_bfp4, pack_bfp8
from tinybh import dtypes
from tinybh.asm import RInst, RV32Builder, S0, ZERO, assemble_rv32
from tinybh.compiler.ir import BRISC, MATH, NCRISC, PACK, UNPACK
from tinybh.compiler.trace import rect
from tinybh.runtime import Cluster, Program, Queue, abi, get_cluster
from tinybh.runtime.abi import WALL_CLOCK_HZ
from tinybh.runtime.sys import visible_cards

NOC_BW = 64.0        # Bytes/cycle per NoC NIU direction (512-bit bus).
L1_BW = 128.0        # Nominal per-port L1 datapath (1024-bit = 128 B/cycle).
PCIE_PEAK_GBPS = 63.0  # PCIe Gen5 x16 practical wire ceiling.
ETH_LINK_GBPS = 49.15  # 400G Ethernet per-link per-direction payload peak.

HAVE_DEVICE = bool(int(os.getenv("TT_TEST_DEVICE") or 0) or os.getenv("TT_DEVICES"))
hw = pytest.mark.skipif(not HAVE_DEVICE, reason="set TT_TEST_DEVICE=1 or TT_DEVICES=<id> for Blackhole hardware")


@dataclass(frozen=True)
class Steady:
  floor: float  # True hardware minimum in cycles/trip.
  limit: float  # Tight current-compiler upper bound in cycles/trip.


@pytest.fixture(scope="module")
def card():
  if not HAVE_DEVICE: pytest.skip("requires a locked Blackhole card")
  return Cluster([0], eth=False)[0]


@pytest.fixture(scope="module")
def cluster():
  if not HAVE_DEVICE: pytest.skip("requires locked Blackhole cards")
  if len(visible_cards()) < 2: pytest.skip("requires >=2 visible Blackhole cards (unset TT_DEVICES to test both)")
  return get_cluster()


def _dram_peak_gbps(card) -> float: return card.grid.banks * 64.0  # 64 GB/s per GDDR6 channel (512 on P150, 448 on P100A).
def _dram_b_per_cyc(card) -> float: return _dram_peak_gbps(card) / (WALL_CLOCK_HZ / 1e3)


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


# =============================================================================
# GROUP 1: RAW DRAM PORTS & DSL DRAM (1D, 2D, MCAST)
# =============================================================================

@hw
@pytest.mark.parametrize("chunk", [4096, 16384], ids=["4K", "16K"])
def test_dram_raw_ports(card, chunk):
  # Raw all-worker FW_DMA streaming across 1R/2W (default) vs 2R/1W (PROG_READ_PORTS) splits, with data checks.
  nw = len(card.workers)
  per_worker = 1 << 20
  peak = _dram_peak_gbps(card)
  scale = card.grid.banks / 8.0
  buf = card.alloc_dram(nw * per_worker)
  check_workers = sorted({0, nw // 2, nw - 1})
  try:
    def make_prog(is_write, read_ports):
      iters, shift = per_worker // chunk, chunk.bit_length() - 1
      b = RV32Builder()
      cid = b.ld(ZERO, abi.CORE_ID)
      base = b.op("mul", cid, b.li(per_worker))
      i = b.vreg()
      b.emit(RInst("li", i, imm=0))
      lim, top = b.li(iters), b.label("L")
      b.emit(RInst("label", label=top))
      b.fw.dma(S0, b.op("add", base, b.op("slli", i, imm=shift)), abi.DATA_BASE, chunk)
      b.emit(RInst("addi", i, i, imm=1))
      b.emit(RInst("blt", rs1=i, rs2=lim, label=top))
      b.fw.drain()
      code, ret = assemble_rv32(b.insts)[0], assemble_rv32([])[0]
      roles = (ret, code) if is_write else (code, ret)
      flags = abi.PROG_DMA_ONLY | (abi.PROG_READ_PORTS if read_ports else 0)
      return Program.pack((*roles, ret, ret, ret), active=nw, flags=flags, scratch=(abi.DATA_BASE + chunk,) * nw)

    rates = {}
    for is_write in (False, True):
      for rp in (False, True):
        # Seed every chunk of checked workers with a unique per-worker marker (out-of-order DRAM reads overwrite DATA_BASE).
        for w in check_workers:
          marker = 0xA5000000 | (int(is_write) << 20) | (int(rp) << 16) | w
          if is_write:
            card.write32(card.workers[w], abi.DATA_BASE, marker)
            card.write32(card.workers[w], abi.DATA_BASE + chunk - 4, marker ^ 0xFFFF)
            card.copy_host(True, buf.addr + (w + 1) * per_worker - chunk, struct.pack("<I", 0))
          else:
            card.write32(card.workers[w], abi.DATA_BASE, 0)
            pat = np.zeros((per_worker // chunk, chunk // 4), dtype=np.uint32)
            pat[:, 0] = marker
            pat[:, -1] = marker ^ 0xFFFF
            card.copy_host(True, buf.addr + w * per_worker, pat.tobytes())

        tag = f"raw {'W' if is_write else 'R'} {chunk // 1024:2d}K {'2R/1W' if rp else '1R/2W'}"
        g = Queue()
        g.exec(card, make_prog(is_write, rp), [buf], timed=True)
        min_gbps = ((470 if rp else 390) if not is_write else (315 if rp else 445)) * scale
        rates[is_write, rp] = bw(tag, card.name, g.compile(), nw * per_worker, peak, min_gbps)

        for w in check_workers:
          marker = 0xA5000000 | (int(is_write) << 20) | (int(rp) << 16) | w
          last_off = (w + 1) * per_worker - chunk
          if is_write:
            got0, got1 = bytearray(4), bytearray(4)
            card.copy_host(False, buf.addr + last_off, got0)
            card.copy_host(False, buf.addr + last_off + chunk - 4, got1)
            assert struct.unpack("<I", got0)[0] == marker
            assert struct.unpack("<I", got1)[0] == (marker ^ 0xFFFF)
          else:
            assert card.read32(card.workers[w], abi.DATA_BASE) == marker
            assert card.read32(card.workers[w], abi.DATA_BASE + chunk - 4) == (marker ^ 0xFFFF)

    # 2R/1W must materially beat 1R/2W on reads, and 1R/2W must materially beat 2R/1W on writes.
    assert rates[False, True] > rates[False, False] + 40.0 * scale
    assert rates[True, False] > rates[True, True] + 100.0 * scale
  finally:
    buf.free()


@hw
def test_dram_dsl(card):
  nw, rows = len(card.workers), card.grid.rows
  b_per_cyc = _dram_b_per_cyc(card)
  check_ws = sorted({0, 1, nw // 2, nw - 1})

  @bh.kernel(cores=nw)
  def dram_read(g, x, *, trips):
    for i in g.loop(trips): x[g.core.id, i % 8].read()
    return x[g.core.id, 0].read()

  @bh.kernel(cores=nw)
  def dram_write(g, x, *, trips):
    out = g.dram((nw, 8, 4, 16, 16), dtypes.f32)
    for i in g.loop(trips): out[g.core.id, i % 8] = x
    return out

  @bh.kernel(cores=nw)
  def dram_read_2d(g, x, *, trips):
    for i in g.loop(trips): x[g.core.id, i % 4, :, :4].read()
    return x[g.core.id, 0, :, :4].read()

  @bh.kernel(cores=nw)
  def dram_write_2d(g, x, out, *, trips):
    for i in g.loop(trips): out[g.core.id, i % 4, :, :4] = x
    return out

  @bh.kernel(cores=nw)
  def dram_mcast_row(g, x, *, trips):
    for i, s in g.loop(trips, carry=dict(acc=bh.zeros((4, 16, 16)))):
      s.next(acc=s.acc + x[g.core.y, i % 8].mcast(to=g.core.row))
    return s.acc.pack()

  @bh.kernel(cores=nw)
  def dram_mcast_all(g, x, *, trips):
    for i, s in g.loop(trips, carry=dict(acc=bh.zeros((4, 16, 16)))):
      s.next(acc=s.acc + x[i % 8].mcast(to=g.core.all))
    return s.acc.pack()

  # Non-uniform per-worker, per-slot, per-element patterns (no uniform fills!).
  elem = np.arange(4 * 16 * 16, dtype=np.float32).reshape(4, 16, 16) * 1e-4
  elem2d = np.arange(2 * 8 * 16 * 16, dtype=np.float32).reshape(2, 8, 16, 16) * 1e-4
  xall = (np.arange(nw, dtype=np.float32)[:, None, None, None, None] +
          np.arange(8, dtype=np.float32)[None, :, None, None, None] * 0.1 + elem)
  x2d = (np.arange(nw, dtype=np.float32)[:, None, None, None, None, None] +
         np.arange(4, dtype=np.float32)[None, :, None, None, None, None] * 0.1 + elem2d)
  xrow = (np.arange(1, rows + 1, dtype=np.float32)[:, None, None, None, None] +
          np.arange(8, dtype=np.float32)[None, :, None, None, None] * 0.25 + elem)
  x1 = np.arange(1, 9, dtype=np.float32)[:, None, None, None] + elem

  b_all, b_2d, b_row, b_1 = (bh.Buffer.from_numpy(a, layout=bh.TILED, device=card) for a in (xall, x2d, xrow, x1))

  def run_d(k, args, hi, lo, name, bound: Steady, chk, *, outputs=False, expect_rp=None, expect_dma_only=None):
    def run_n(n):
      g = Queue()
      y = k.specialize(trips=n).enqueue(g, *args, timed=True)
      cg = g.compile(outputs=y if outputs else None)
      prog = cg.ops[0].payload[0]
      if expect_rp is not None: assert bool(prog.flags & abi.PROG_READ_PORTS) == expect_rp, name
      if expect_dma_only is not None: assert bool(prog.flags & abi.PROG_DMA_ONLY) == expect_dma_only, name
      return cg, y
    steady(name, card.name, run_n, hi, lo, bound, chk)

  try:
    f_1d = nw * 4096 / b_per_cyc
    f_2d = nw * 8192 / b_per_cyc
    # 1. DRAM 1D read
    def chk_read(y, _):
      try:
        for w in check_ws: np.testing.assert_array_equal(y.numpy(worker=w, raw=True), xall[w, 0])
      finally: y.free()
    run_d(dram_read, (b_all,), 256, 64, f"DRAM read {nw}c", Steady(f_1d, f_1d * 1.08), chk_read,
          expect_rp=True, expect_dma_only=True)

    # 2. DRAM 1D write & 2D write (per-worker distinct L1 shards + untouched-column sentinel check!)
    l1_1d_np = np.arange(nw, dtype=np.float32)[:, None, None, None] + 10.0 + elem
    l1_2d_np = np.arange(nw, dtype=np.float32)[:, None, None, None, None] + 20.0 + elem2d[:, :4]
    l1_in = bh.Buffer.shard_l1(l1_1d_np, card, layout=bh.TILED)
    l1_2d = bh.Buffer.shard_l1(l1_2d_np, card, layout=bh.TILED)
    out_2d = bh.Buffer.from_numpy(np.full((nw, 4, 2, 8, 16, 16), -7.0, np.float32), layout=bh.TILED, device=card)
    try:
      def chk_write(y, _):
        try:
          got = y.numpy(raw=True)
          for w in check_ws:
            for slot in (0, 7): np.testing.assert_array_equal(got[w, slot], l1_1d_np[w])
        finally: y.free()
      run_d(dram_write, (l1_in,), 256, 64, f"DRAM write {nw}c", Steady(f_1d, f_1d * 1.15), chk_write,
            outputs=True, expect_rp=False, expect_dma_only=True)

      def chk_write_2d(y, _):
        got = y.numpy(raw=True)
        for w in check_ws:
          for slot in (0, 3):
            np.testing.assert_array_equal(got[w, slot, :, :4], l1_2d_np[w])
            np.testing.assert_array_equal(got[w, slot, :, 4:], np.full((2, 4, 16, 16), -7.0, np.float32))
      run_d(dram_write_2d, (l1_2d, out_2d), 128, 32, f"DRAM 2D write {nw}c", Steady(f_2d, f_2d * 1.22), chk_write_2d,
            outputs=False, expect_rp=False, expect_dma_only=True)
    finally:
      l1_in.free(); l1_2d.free(); out_2d.free()

    # 3. DRAM 2D read
    def chk_read_2d(y, _):
      try:
        for w in check_ws: np.testing.assert_array_equal(y.numpy(worker=w, raw=True), x2d[w, 0, :, :4])
      finally: y.free()
    run_d(dram_read_2d, (b_2d,), 128, 32, f"DRAM 2D read {nw}c", Steady(f_2d, f_2d * 1.12), chk_read_2d,
          expect_rp=True, expect_dma_only=True)

    # 4. DRAM mcast row: only `rows` (10) row-leaders read 4 KiB from DRAM + 1 row-mcast (64 cyc) + FPU add.
    f_mc_row = max(rows * 4096 / b_per_cyc, 4096 / NOC_BW)
    def chk_mc_row(y, n):
      try:
        for w in (0, 7, 17, nw - 1):
          ry = w % rows
          ref = xrow[ry].mean(axis=0) * n
          np.testing.assert_allclose(y.numpy(worker=w, raw=True), ref, rtol=1e-5, atol=1e-4)
      finally: y.free()
    run_d(dram_mcast_row, (b_row,), 256, 64, "DRAM mcast row", Steady(f_mc_row, 690.0), chk_mc_row)

    # 5. DRAM mcast all: 1 leader reads 4 KiB + broadcasts 4 KiB (64 cyc NoC) + FPU add on all workers.
    f_mc_all = 4096 / NOC_BW
    def chk_mc_all(y, n):
      try:
        ref = x1.mean(axis=0) * n
        for w in check_ws: np.testing.assert_allclose(y.numpy(worker=w, raw=True), ref, rtol=1e-5, atol=1e-4)
      finally: y.free()
    run_d(dram_mcast_all, (b_1,), 128, 32, f"DRAM mcast all {nw}c", Steady(f_mc_all, 1150.0), chk_mc_all)
  finally:
    for buf in (b_all, b_2d, b_row, b_1): buf.free()


# =============================================================================
# GROUP 2: COLLECTIVES, L1 COPY, CHANNELS, ROUTE (STEADY-STATE ROOFLINE)
# =============================================================================

@hw
def test_collectives_roofline(card):
  nw = len(card.workers)

  @bh.kernel(cores=4)
  def k_l1_copy(g, x, *, trips):
    dst = g.l1(x)
    for _ in g.loop(trips): x.l1_copy(to=dst)
    return dst

  @bh.kernel(cores=10)
  def k_mcast_col(g, x, *, trips):
    for _ in g.loop(trips): x.mcast(to=g.core.col)
    return x.mcast(to=g.core.col)

  @bh.kernel(cores=nw)
  def k_mcast_all(g, x, *, trips):
    for _ in g.loop(trips): x.mcast(to=g.core.all)
    return x.mcast(to=g.core.all)

  @bh.kernel(cores=10)
  def k_send_ring(g, x, *, trips):
    for _ in g.loop(trips): x.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))
    return x.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))

  @bh.kernel(cores=10)
  def k_gather_col(g, x, *, trips):
    for _ in g.loop(trips): x.gather(root=(0, 0), at=g.core.y, count=10)
    return x.gather(root=(0, 0), at=g.core.y, count=10)

  @bh.kernel(cores=10)
  def k_barrier_col(g, x, *, trips):
    for _ in g.loop(trips): g.barrier(g.core.col)
    return x.l1_copy()

  @bh.kernel(cores=nw)
  def k_barrier_all(g, x, *, trips):
    for _ in g.loop(trips): g.barrier(g.core.all)
    return x.l1_copy()

  @bh.kernel(cores=10)
  def k_remote_read(g, x, *, trips):
    w = g.l1(x, shared=True)
    w[...] = x
    g.barrier(g.core.col)
    for _ in g.loop(trips): w.remote_read((0, 0))
    return w.remote_read((0, 0))

  @bh.kernel(cores=2)
  def k_channel(g, x, *, trips):
    out = g.dram((1, *x.shape), x.dtype)
    ch = g.channel(x.shape, x.dtype, depth=4, src=0, dst=1)
    with g.role(0):
      for _ in g.loop(trips): ch.push(x)
    with g.role(1):
      for _, s in g.loop(trips, carry=dict(acc=bh.zeros(x.shape))):
        s.next(acc=s.acc + ch.pop())
      out[0] = s.acc
    return out

  @bh.kernel(cores=10)
  def k_route(g, x, ids, *, trips):
    cnt = g.l1((1, 16), dtypes.i32)
    last = g.l1(x)
    for _ in g.loop(trips):
      inbox, n = x.route(to_core=ids.scalar(0), capacity=10, group=g.core.col)
      cnt.store_l1(0, n)
      inbox[0].l1_copy(to=last)
    return cnt, last

  # Distinct per-worker and per-element payloads.
  elem4 = np.arange(4 * 16 * 16, dtype=np.float32).reshape(4, 16, 16) * 1e-4
  vals = np.arange(1, 11, dtype=np.float32)[:, None, None, None] + elem4
  ids_np = ((np.arange(10, dtype=np.int32) + 1) % 10)[:, None, None] * np.ones((1, 1, 16), np.int32)
  t4 = bh.Buffer.shard_l1(vals, card, layout=bh.TILED)
  t1 = bh.Buffer.shard_l1(vals[:, :1].copy(), card, layout=bh.TILED)
  ids = bh.Buffer.shard_l1(ids_np, card, layout=bh.TILED)
  all4_np = np.broadcast_to(vals[0], (nw, 4, 16, 16)).copy() + np.arange(nw, dtype=np.float32)[:, None, None, None]
  all4 = bh.Buffer.shard_l1(all4_np, card, layout=bh.TILED)
  all1 = bh.Buffer.shard_l1(np.arange(nw, dtype=np.float32)[:, None, None, None] + elem4[:1], card, layout=bh.TILED)
  keep_l1 = [t4, t1, ids, all4, all1]

  def run_k(k, args, hi, lo, name, bound: Steady, check_fn, *, outputs=False):
    def run_n(n):
      g = Queue()
      y = k.specialize(trips=n).enqueue(g, *args, timed=True)
      return g.compile(outputs=y if outputs else None), y
    def verify_and_free(y, n):
      try: check_fn(y, n)
      finally:
        for b in (y if isinstance(y, tuple) else (y,)): b.free()
    steady(name, card.name, run_n, hi, lo, bound, verify_and_free)

  try:
    run_k(k_l1_copy, (t4,), 2048, 512, "L1 copy 4f", Steady(4096 / NOC_BW, 235.0),
          lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[w]) for w in range(4)])
    run_k(k_mcast_col, (t4,), 512, 128, "L1 mcast col 4f", Steady(4096 / NOC_BW, 860.0),
          lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[0]) for w in range(10)])
    run_k(k_send_ring, (t4,), 512, 128, "L1 send ring 4f", Steady(4096 / NOC_BW, 1180.0),
          lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[(w + 9) % 10]) for w in range(10)])
    run_k(k_gather_col, (t4,), 512, 128, "L1 gather 10x 4f", Steady(10 * 4096 / NOC_BW, 1580.0),
          lambda y, _: np.testing.assert_array_equal(y.numpy(worker=0, raw=True), vals))
    run_k(k_barrier_col, (t1,), 512, 128, "L1 barrier 10c", Steady(64.0, 480.0),
          lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[w, :1]) for w in range(10)])
    run_k(k_remote_read, (t4,), 512, 128, "L1 remote_read 4f", Steady(10 * 4096 / NOC_BW, 730.0),
          lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[0]) for w in range(10)])
    # Depth-4 channel overlaps 4 KiB NoC push (64 cyc) with consumer unpack+add (64 cyc) -> true floor 64 cyc.
    run_k(k_channel, (t4,), 256, 64, "L1 channel d4 4f", Steady(4096 / NOC_BW, 870.0),
          lambda y, n: np.testing.assert_allclose(y.numpy(raw=True)[0], vals[0] * n, rtol=1e-5, atol=1e-4), outputs=True)
    def chk_route(res, _):
      cnt, last = res
      for w in range(10):
        assert int(cnt.numpy(worker=w, raw=True)[0, 0]) == 1
        np.testing.assert_array_equal(last.numpy(worker=w, raw=True), vals[(w + 9) % 10, :1])
    run_k(k_route, (t1, ids), 256, 64, "L1 route 10c 1f", Steady(64.0, 2350.0), chk_route)
    run_k(k_mcast_all, (all4,), 256, 64, f"L1 mcast all {nw}c", Steady(4096 / NOC_BW, 1780.0),
          lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[0]) for w in (0, nw // 2, nw - 1)])
    run_k(k_barrier_all, (all1,), 256, 64, f"L1 barrier all {nw}c", Steady(64.0, 1360.0),
          lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), np.full((1, 16, 16), float(w), np.float32) + elem4[:1])
                        for w in (0, nw // 2, nw - 1)])
  finally:
    for b in keep_l1: b.free()


# =============================================================================
# GROUP 3: FULL MULTI-CORE & NOC DSL COMPILER COVERAGE (CORRECTNESS)
# =============================================================================

@hw
def test_route_96c_and_channels_fanout(card):
  # 96-core dynamic routing (drop=-1, reverse permutation, congestion) + 4-core channel fanout/fanin.
  def dispatch(g, x, ids, *, capacity, rounds):
    token, router, out = x[g.core.id].read(), ids[g.core.id].read(), g.l1((rounds, 16, 16))
    for t in g.loop(rounds):
      inbox, n = token.route(to_core=router.scalar(t), capacity=capacity)
      for i, s in g.loop(n, carry=dict(total=bh.zeros((16, 16)))): s.next(total=s.total + inbox[i])
      out[t] = s.total
    return out

  n, rounds = 96, 8
  data = np.broadcast_to(np.arange(1, n + 1, dtype=np.float32)[:, None, None], (n, 16, 16)).copy()
  dest = np.zeros((n, 1, 16), np.int32)
  dest[:, :, 1::2], dest[:, 0, 2], dest[:, 0, 4] = -1, np.arange(n)[::-1], np.arange(n) % 3
  bx, bids = bh.Buffer.from_numpy(data, layout=bh.TILED, device=card), bh.Buffer.from_numpy(dest, layout=bh.TILED, device=card)
  try:
    for cap in (1, n):
      y = bh.kernel(dispatch, cores=n, capacity=cap, rounds=rounds)(bx, bids)
      try:
        for w in range(n):
          actual = y.numpy(worker=w)
          for t in range(rounds):
            sent = data[dest[:, 0, t] == w]
            if len(sent) <= cap: np.testing.assert_array_equal(actual[t], sent.sum(axis=0))
            else: assert actual[t, 0, 0] in sent[:, 0, 0]
      finally: y.free()
  finally:
    bx.free(); bids.free()

  @bh.kernel(cores=4)
  def pipeline(g, inp, *, depth):
    out, middle = g.dram(inp), g.core[1:3]
    feed = g.channel((16, 16), inp.dtype, depth=depth, src=0, dst=middle)
    done = g.channel((16, 16), inp.dtype, depth=depth, src=middle, dst=3)
    with g.role(0):
      for i in g.loop(inp.shape[0]): feed.push(inp[i].read(), to=1 + i % 2)
    with g.role(middle) as rank:
      for i in g.loop(inp.shape[0] // 2): done.push((feed.pop() + bh.splat(rank, (16, 16)).cast(dtypes.f32)).pack())
    with g.role(3):
      for i in g.loop(inp.shape[0]): out[i] = done.pop(from_=1 + i % 2)
    return out

  cdata = np.arange(80 * 256, dtype=np.float32).reshape(80, 16, 16)
  cx = bh.Buffer.from_numpy(cdata, layout=bh.TILED, device=card)
  try:
    for depth in (1, 3):
      y = pipeline.specialize(depth=depth)(cx)
      try: np.testing.assert_array_equal(y.numpy(), cdata + (np.arange(80) % 2)[:, None, None])
      finally: y.free()
  finally:
    cx.free()


@hw
def test_noc_dsl_variants(card):
  # Exercises g.shard (1D uneven + 2D), g.rect (DRAM & L1, noc=0/1, <=128B scalar root copy),
  # predicated send, predicated & multi-root gather, non-contiguous g.role, BFP/i32 l1_copy, channel + barrier.
  # 1. g.shard(17) (uneven across 6 cores) + g.shard(3, 5) (2D)
  @bh.kernel(cores=6)
  def k_shard(g, x1, x2):
    o1, o2 = g.dram(x1), g.dram(x2)
    for i in g.shard(17): o1[i] = (x1[i].read() + bh.splat(i, (16, 16)).cast(dtypes.f32)).pack()
    for r, c in g.shard(3, 5): o2[r, c] = (x2[r, c].read() + bh.splat(r * 10 + c, (16, 16)).cast(dtypes.f32)).pack()
    return o1, o2

  rng = np.random.default_rng(77)
  a1 = rng.normal(size=(17, 16, 16)).astype(np.float32)
  a2 = rng.normal(size=(3, 5, 16, 16)).astype(np.float32)
  b1, b2 = bh.Buffer.from_numpy(a1, layout=bh.TILED, device=card), bh.Buffer.from_numpy(a2, layout=bh.TILED, device=card)
  try:
    o1, o2 = k_shard(b1, b2)
    try:
      np.testing.assert_allclose(o1.numpy(), a1 + np.arange(17, dtype=np.float32)[:, None, None], rtol=1e-5)
      rc = (np.arange(3)[:, None] * 10 + np.arange(5)[None, :]).astype(np.float32)[:, :, None, None]
      np.testing.assert_allclose(o2.numpy(), a2 + rc, rtol=1e-5)
    finally: o1.free(); o2.free()
  finally: b1.free(); b2.free()

  # 2. rect(): 5 disjoint 2x2 sub-rectangles covering 20 cores with non-default root=(1, by+1), noc=1;
  # exercises DRAM mcast + small <=128B L1 mcast (_copy_l1_words scalar root copy).
  @bh.kernel(cores=20)  # 2 cols x 10 rows -> five 2x2 tiles
  def k_rect(g, dram_t, small_l1):
    by = (g.core.y // 2) * 2
    sub = rect(0, by, 2, 2, root=(1, by + 1), noc=1)
    d = dram_t[g.core.y // 2].mcast(to=sub)
    s = small_l1.mcast(to=sub)
    return d, s

  d_np = rng.normal(size=(5, 16, 16)).astype(np.float32)
  s_np = np.arange(20, dtype=np.float32)[:, None, None] + np.arange(16, dtype=np.float32)[None, None, :] * 0.01  # 64B <= 128B!
  bd = bh.Buffer.from_numpy(d_np, layout=bh.TILED, device=card)
  bs = bh.Buffer.shard_l1(s_np, card, layout=bh.TILED)
  try:
    od, os_ = k_rect(bd, bs)
    try:
      for x in range(2):
        for y in range(10):
          w, grp = x * 10 + y, y // 2
          root_id = 1 * 10 + (grp * 2 + 1)
          np.testing.assert_array_equal(od.numpy(worker=w, raw=True), d_np[grp])
          np.testing.assert_array_equal(os_.numpy(worker=w, raw=True), s_np[root_id])
    finally: od.free(); os_.free()
  finally: bd.free(); bs.free()

  # 3. Predicated send (even y sends to y+1, odd y receives from y-1) + predicated gather + multi-root gather
  @bh.kernel(cores=20)  # 2 cols x 10 rows
  def k_pred_comm(g, x):
    sent = x.send(to=(g.core.x, g.core.y + 1), source=(g.core.x, g.core.y - 1),
                  when=(g.core.y % 2 == 0), recv_when=(g.core.y % 2 == 1))
    # Predicated gather: only col 0 even rows (5 workers) gather into (0, 0)
    g_pred = x.gather(root=(0, 0), at=g.core.y // 2, count=5, when=(g.core.x == 0) & (g.core.y % 2 == 0))
    # Multi-root gather: each row y gathers its 2 columns into (0, y)
    g_multi = x.gather(root=(0, g.core.y), at=g.core.x, count=2)
    return sent, g_pred, g_multi

  x20 = np.arange(20, dtype=np.float32)[:, None, None] + np.arange(256, dtype=np.float32).reshape(16, 16) * 1e-3
  bx20 = bh.Buffer.shard_l1(x20, card, layout=bh.TILED)
  try:
    o_sent, o_gp, o_gm = k_pred_comm(bx20)
    try:
      for c in range(2):
        for r in range(1, 10, 2):
          np.testing.assert_array_equal(o_sent.numpy(worker=c * 10 + r, raw=True), x20[c * 10 + r - 1])
      np.testing.assert_array_equal(o_gp.numpy(worker=0, raw=True), x20[0:10:2])
      for r in range(10):
        np.testing.assert_array_equal(o_gm.numpy(worker=r, raw=True), np.stack([x20[r], x20[10 + r]]))
    finally: o_sent.free(); o_gp.free(); o_gm.free()
  finally: bx20.free()

  # 4. Non-contiguous g.role([0, 2, 5]) + BFP8/BFP4/i32 l1_copy + channel+barrier in one kernel
  @bh.kernel(cores=6)
  def k_role_copy_ch(g, xi, xb8, xb4):
    out = g.dram((6, 16, 16), dtypes.i32)
    out[g.core.id] = xi.l1_copy()
    with g.role([0, 2, 5]) as rank:
      out[g.core.id] = (xi + bh.splat(rank + 100, (16, 16))).pack(dtypes.i32)
    g.barrier(g.core.all)
    ch = g.channel((16, 16), dtypes.i32, depth=2, src=0, dst=5)
    with g.role(0): ch.push(xi)
    with g.role(5): out[5] = (ch.pop() + bh.splat(500, (16, 16))).pack(dtypes.i32)
    return out, xb8.l1_copy(), xb4.l1_copy()

  xi_np = np.arange(6 * 256, dtype=np.int32).reshape(6, 16, 16)
  f_np = rng.uniform(-2, 2, (2, 16, 16)).astype(np.float32)
  raw_b8, raw_b4 = pack_bfp8(f_np, group=2), pack_bfp4(f_np, group=2)
  bi = bh.Buffer.shard_l1(xi_np, card, layout=bh.TILED)
  def _bfp_l1(arr, dt, cores):
    raw, spec = bh.Buffer.pack_numpy(arr, dt, layout=bh.TILED)
    buf = bh.Buffer.l1(spec, device=card, cores=(1 << cores) - 1)
    data = raw.tobytes()
    for cid in range(cores): card.at(card.workers[cid], buf.mem.addr).mv[:buf.nbytes] = data
    return buf
  bb8, bb4 = _bfp_l1(raw_b8, dtypes.bfp8, 6), _bfp_l1(raw_b4, dtypes.bfp4, 6)
  try:
    o_out, o_b8, o_b4 = k_role_copy_ch(bi, bb8, bb4)
    try:
      got = o_out.numpy()
      np.testing.assert_array_equal(got[0], xi_np[0] + 100)
      np.testing.assert_array_equal(got[1], xi_np[1])
      np.testing.assert_array_equal(got[2], xi_np[2] + 101)
      np.testing.assert_array_equal(got[3], xi_np[3])
      np.testing.assert_array_equal(got[4], xi_np[4])
      np.testing.assert_array_equal(got[5], xi_np[0] + 500)
      np.testing.assert_array_equal(o_b8.numpy(worker=3, raw=True), raw_b8)
      np.testing.assert_array_equal(o_b4.numpy(worker=4, raw=True), raw_b4)
    finally: o_out.free(); o_b8.free(); o_b4.free()
  finally: bi.free(); bb8.free(); bb4.free()


# =============================================================================
# GROUP 4: FIRMWARE ABIs & EDGE CASES + PCIe DMA
# =============================================================================

@hw
def test_fw_abis_and_edge_cases(card):
  # Explicitly test FW_ATOMIC (posted & fetch-add on NoC0/NoC1, local & remote), FW_BCAST RECT_ALL,
  # FW_DMA misaligned staging, and max inline kernargs (448 B) + 16 KiB command-buffer chunk boundary.
  base = abi.DATA_BASE
  ret = assemble_rv32([])[0]

  # 1. FW_ATOMIC: posted +1 and blocking fetch-add (+1) on NoC0 and NoC1, local and remote tile.
  for niu in (0, 1):
    for target in (0, 1):
      coord = card.grid.core_noc(target) | (niu << 24)
      peer, local = card.workers[target], card.workers[0]
      card.write32(peer, base, 10)
      card.write32(local, base + 16, 0)
      b = RV32Builder()
      b.fw.atomic(base, coord, response=base + 16)  # fetch-add: returns 10, sets peer to 11
      b.fw.atomic(base, coord)                      # posted +1: sets peer to 12
      b.fw.atomic(base, coord)                      # posted +1: sets peer to 13
      code = assemble_rv32(b.insts)[0]
      roles = (ret, code) if niu else (code, ret)
      prog = Program.pack((*roles, ret, ret, ret), active=1, flags=abi.PROG_DMA_ONLY, scratch=(base + 64,))
      g = Queue()
      g.exec(card, prog)
      g.compile().run(wait=True)
      assert card.read32(local, base + 16) == 10
      assert card.read32(peer, base) == 13

  # 2. FW_BCAST with RECT_ALL: worker 0 broadcasts 64 bytes to all workers on NoC1.
  nw = len(card.workers)
  tag_val = 0x5A3C1234
  for w in (0, nw // 2, nw - 1): card.write32(card.workers[w], base + 128, 0)
  card.write32(card.workers[0], base + 128, tag_val)
  b = RV32Builder()
  done = b.label("done")
  b.emit(RInst("bne", rs1=b.ld(ZERO, abi.CORE_ID), rs2=ZERO, label=done))
  b.fw.bcast(base + 128, 64, abi.RECT_ALL | (1 << 24))
  b.fw.drain()
  b.emit(RInst("label", label=done))
  prog = Program.pack((ret, assemble_rv32(b.insts)[0], ret, ret, ret), active=nw, flags=abi.PROG_DMA_ONLY,
                      scratch=(base + 256,) * nw)
  g = Queue()
  g.exec(card, prog)
  g.compile().run(wait=True)
  for w in (0, 1, nw // 2, nw - 1): assert card.read32(card.workers[w], base + 128) == tag_val

  # 3. FW_DMA misaligned staging: unaligned offsets for both DRAM read (64B) and DRAM write (16B).
  for off, nbytes in ((4, 64), (20, 100), (36, 300), (8, 12)):
    payload = random.Random(off * 1000 + nbytes).randbytes(nbytes)
    src_dram = card.alloc_dram(off + nbytes + 64)
    dst_dram = card.alloc_dram(off + nbytes + 64)
    try:
      card.copy_host(True, src_dram.addr + off, payload)
      card.copy_host(True, dst_dram.addr, bytes(off + nbytes + 64))
      br, nc = RV32Builder(), RV32Builder()
      br.fw.dma(S0, off, base, nbytes, out=abi.KERNEL_CTRL, val=1)
      br.fw.drain()
      nc.fw.wait(abi.KERNEL_CTRL, 1)
      nc.fw.dma(nc.op("addi", S0, imm=8), off, base, nbytes)
      nc.fw.drain()
      prog = Program.pack((assemble_rv32(br.insts)[0], assemble_rv32(nc.insts)[0], ret, ret, ret),
                          ctrl=16, active=1, flags=abi.PROG_DMA_ONLY, scratch=(base + nbytes + 64,))
      g = Queue()
      g.exec(card, prog, [src_dram, dst_dram], reads=[src_dram], writes=[dst_dram])
      g.compile().run(wait=True)
      got = bytearray(nbytes)
      card.copy_host(False, dst_dram.addr + off, got)
      assert bytes(got) == payload
    finally:
      src_dram.free(); dst_dram.free()

  # 4. Max inline kernargs (448 B) + 16 KiB command-buffer chunk-boundary refetch on all workers.
  def store_last(nbytes):
    b = RV32Builder()
    b.st(b.ld(S0, 0), b.ld(S0, nbytes - 4), 0)
    b.emit(RInst("fence"))
    return Program.pack((assemble_rv32(b.insts)[0], ret, ret, ret, ret), active=nw,
                        flags=abi.PROG_DMA_ONLY, scratch=(base + 64,) * nw)
  noop = Program.pack((ret,) * 5, active=1, flags=abi.PROG_DMA_ONLY)
  g = Queue()
  for _ in range(255): g.exec(card, noop)  # 32B wait + 255*64B = 16352B; next EXEC straddles 16 KiB chunk
  for i, nbytes in enumerate((128, abi.ARG_BYTES)):
    args = struct.pack("<I", base + 4 * i).ljust(nbytes - 4, b"\0") + struct.pack("<I", 111 + i)
    g.exec(card, store_last(nbytes), args)
  g.compile().run(wait=True)
  for w in (card.workers[0], card.workers[-1]):
    assert (card.read32(w, base), card.read32(w, base + 4)) == (111, 112)


@hw
def test_pcie_dma(card):
  # 1. Peak H2D & D2H bandwidth on 32 MiB pinned host buffer WITH full 32 MiB roundtrip verification!
  sz = 32 << 20
  h, d = card.alloc_host(sz), card.alloc_dram(sz)
  try:
    pattern = np.arange(sz // 4, dtype=np.uint32) * np.uint32(2654435761)
    h.host[:] = pattern.view(np.uint8)
    g = Queue()
    g.copy(d, h, timed=True)
    bw("PCIe DMA H2D 32M", card.name, g.compile(), sz, PCIE_PEAK_GBPS, 45.0, samples=7)
    # Clobber host buffer before D2H so we verify D2H truly copied all 32 MiB back from DRAM!
    h.host[:] = bytes(sz)
    g = Queue()
    g.copy(h, d, timed=True)
    bw("PCIe DMA D2H 32M", card.name, g.compile(), sz, PCIE_PEAK_GBPS, 45.0, samples=7)
    np.testing.assert_array_equal(np.frombuffer(h.host.mv, dtype=np.uint32), pattern)
  finally:
    h.free(); d.free()

  # 2. Boundary & unaligned correctness (single-engine, dual-engine host, aligned DRAM->host pipeline).
  for size, off in ((1, 3), (4097, 9), (131073, 4), (64, 0), (131008, 0), (131009, 0), (2**20 + 65, 0)):
    raw = random.Random(size).randbytes(size)
    src, dst = card.alloc_host(size), card.alloc_host(size + 2)
    buf = card.alloc_dram(size + off).view(off, size)
    try:
      src.host[:] = raw
      dst.host[:] = b"~" * (size + 2)
      g = Queue()
      g.copy(buf, src)
      g.copy(dst.view(1, size), buf)
      g.compile().run(wait=True)
      assert bytes(dst.host.mv) == b"~" + raw + b"~"
      if not off:
        dst.host[:size] = bytes(size)
        g = Queue()
        g.copy(dst, buf)
        g.compile().run(wait=True)
        assert bytes(dst.host.mv[:size]) == raw
    finally:
      src.free(); dst.free(); buf.root.free()


# =============================================================================
# GROUP 5: DISTRIBUTED ETHERNET & CROSS-CARD PCIe RING
# =============================================================================

@hw
def test_distributed(cluster):
  c0, c1 = cluster.cards[:2]
  nw = len(c0.workers)
  links = cluster.links.get((c0, c1), [])
  assert len(links) > 0, "expected trained Ethernet links between cards 0 and 1"

  # 1. PKT_LINK DRAM copy: 1-link unidir, 2-link unidir (LINK_PUSHED), and 2-link bidirectional (~192 GB/s).
  sz = 32 << 20
  s0, d0, s1, d1 = c0.alloc_dram(sz), c0.alloc_dram(sz), c1.alloc_dram(sz), c1.alloc_dram(sz)
  try:
    p0 = random.Random(101).randbytes(sz)
    p1 = random.Random(202).randbytes(sz)
    c0.copy_host(True, s0.addr, p0)
    c1.copy_host(True, s1.addr, p1)
    for name, ml, bidir, min_gbps in (
      ("ETH DRAM 1-link unidir", 1, False, 45.0),
      ("ETH DRAM 2-link unidir", 2, False, 90.0),
      ("ETH DRAM 2-link bidir",  2, True,  180.0),
    ):
      if len(links) < ml: continue
      peak = ETH_LINK_GBPS * ml * (2 if bidir else 1)
      g = Queue(cluster)
      g.copy(d1, s0, via="eth", max_links=ml, timed=True)
      if bidir: g.copy(d0, s1, via="eth", max_links=ml, timed=True)
      bw(name, "0+1", g.compile(), sz * (2 if bidir else 1), peak, min_gbps, samples=7)
      out1 = bytearray(sz)
      c1.copy_host(False, d1.addr, out1)
      assert out1 == p0
      if bidir:
        out0 = bytearray(sz)
        c0.copy_host(False, d0.addr, out0)
        assert out0 == p1

    # 2. PCIe ring copy correctness between two cards.
    n_pcie = 2**20 + 64
    g = Queue(cluster)
    g.copy(d1.view(0, n_pcie), s0.view(0, n_pcie), via="pcie")
    g.compile().run(wait=True)
    out_p = bytearray(n_pcie)
    c1.copy_host(False, d1.addr, out_p)
    assert out_p == p0[:n_pcie]
  finally:
    for m in (s0, d0, s1, d1): m.free()

  # 3. Worker FW_EXCHANGE (all-worker bidirectional L1 swap) with distinct per-worker & per-element payloads!
  @bh.kernel(cores=nw)
  def eth_exchange(g, x, *, trips):
    for _ in g.loop(trips): x.exchange()
    return x.exchange()

  check_ws = sorted({0, nw // 2, nw - 1})
  n_links = min(len(links), 2)
  peak_bidir = ETH_LINK_GBPS * n_links * 2
  for faces, hi, lo, min_gbps in ((4, 32, 8, 50.0), (64, 16, 4, 150.0)):
    f_idx = np.arange(faces, dtype=np.float32)[None, :, None, None] * 0.01
    p0_np = np.arange(nw, dtype=np.float32)[:, None, None, None] + f_idx + np.zeros((1, 1, 16, 16), np.float32)
    p1_np = 1000.0 + p0_np
    e0 = bh.Buffer.shard_l1(p0_np, c0, layout=bh.TILED)
    e1 = bh.Buffer.shard_l1(p1_np, c1, layout=bh.TILED)
    try:
      def sample(n):
        g = Queue(cluster)
        y0 = eth_exchange.specialize(trips=n).enqueue(g, e0, timed=True)
        y1 = eth_exchange.specialize(trips=n).enqueue(g, e1, timed=True)
        cg = g.compile()
        cg.run(wait=True)
        ts = [max(t for _, t in cg.timings_us()) for _ in range(7) if cg.run(wait=True) is None]
        try:
          for w in check_ws:
            np.testing.assert_array_equal(y0.numpy(worker=w, raw=True), p1_np[w])
            np.testing.assert_array_equal(y1.numpy(worker=w, raw=True), p0_np[w])
        finally: y0.free(); y1.free()
        return median(ts)
      dt = sample(hi) - sample(lo)
    finally:
      e0.free(); e1.free()
    gbps = (2 * (hi - lo) * nw * faces * 1024) / (dt * 1e3)
    print(f"0+1      bandwidth ETH exch {faces * 1024:5d}B/w bidir       {gbps:6.1f} GB/s vs {peak_bidir:5.1f} hw "
          f"({gbps / peak_bidir:5.1%} of hw, {dt / (hi - lo):6.1f} us/exch, min {min_gbps:.0f} GB/s)", flush=True)
    assert gbps >= min_gbps


# =============================================================================
# OFFLINE NOC & MULTI-CORE CODEGEN CHECKS (NO HARDWARE REQUIRED)
# =============================================================================

class TestNocCodegen:
  def test_l1_copy_and_channels_codegen(self):
    @bh.kernel(cores=138)
    def copy_only(g, x): return x.l1_copy()
    p = copy_only.lower(bh.Buffer((4, 16, 16), dtypes.bfp8, l1=True))
    assert all(o.kind == "DMA" and o.arg == "l1_copy" for o in p.ops)
    assert any(i.op == "call" and i.imm == abi.FW_SEND for i in p.assembly[NCRISC])
    for role in (UNPACK, MATH, PACK): assert not any(i.op == "tx" for i in p.assembly[role])

    @bh.kernel(cores=3)
    def fifo(g, x):
      out = g.dram(x)
      ch = g.channel((16, 16), x.dtype, depth=2, src=0, dst=g.core[1:])
      with g.role(0):
        for i in g.loop(x.shape[0]): ch.push(x[i].read(), to=1 + i % 2)
      with g.role(g.core[1:]) as rank:
        for i in g.loop(x.shape[0] // 2): out[2 * i + rank] = ch.pop().silu()
      return out
    p = fifo.lower(bh.Buffer((16, 16, 16), dtypes.f32))
    assert any(o.kind == "COMM" and getattr(o.arg, "depth", 0) == 2 for o in p.ops)
    assert p.binary.image

  def test_mcast_root_copy_paths(self):
    # Large L1 mcast (>128 B) copies root via NoC FW_SEND; small L1 mcast (<=128 B) uses scalar lw/sw.
    @bh.kernel(cores=10)
    def l1_mc(g, x): return x.mcast(to=g.core.col)
    big = l1_mc.lower(bh.Buffer((4, 16, 16), dtypes.f32, l1=True)).assembly[NCRISC]
    assert any(i.op == "call" and i.imm == abi.FW_SEND for i in big)
    small = l1_mc.lower(bh.Buffer((1, 16), dtypes.f32, l1=True)).assembly[NCRISC]
    assert any(i.op == "lw" for i in small) and not any(i.op == "call" and i.imm == abi.FW_SEND for i in small)

  def test_dram_flags_and_noc_variants_codegen(self):
    @bh.kernel(cores=138)
    def r_only(g, x): return x[g.core.id].read()
    p_r = r_only.lower(bh.Buffer((138, 4, 16, 16), dtypes.f32))
    assert bool(p_r.binary.flags & abi.PROG_READ_PORTS) and bool(p_r.binary.flags & abi.PROG_DMA_ONLY)

    @bh.kernel(cores=138)
    def w_only(g, x):
      out = g.dram((138, 4, 16, 16), dtypes.f32)
      out[g.core.id] = x
      return out
    p_w = w_only.lower(bh.Buffer((4, 16, 16), dtypes.f32, l1=True))
    assert not bool(p_w.binary.flags & abi.PROG_READ_PORTS) and bool(p_w.binary.flags & abi.PROG_DMA_ONLY)

    @bh.kernel(cores=20)
    def noc_variants(g, x):
      sub = rect(0, 0, 2, 4, root=(1, 2), noc=1)
      a = x.mcast(to=sub)
      b = x.send(to=(g.core.x, g.core.y + 1), source=(g.core.x, g.core.y - 1),
                 when=(g.core.y % 2 == 0), recv_when=(g.core.y % 2 == 1))
      c = x.gather(root=(0, g.core.y), at=g.core.x, count=2)
      with g.role([0, 3, 7]) as r:
        c_out = g.l1((1, 16), dtypes.i32)
        c_out.store_l1(0, r)
      return a, b, c
    p_v = noc_variants.lower(bh.Buffer((16, 16), dtypes.f32, l1=True))
    assert p_v.binary.image and any(i.op == "call" and i.imm == abi.FW_BCAST for i in p_v.assembly[NCRISC])
    assert any(i.op == "call" and i.imm == abi.FW_SEND for i in p_v.assembly[NCRISC])
    assert any(i.op == "call" and i.imm == abi.FW_ATOMIC for i in p_v.assembly[BRISC] + p_v.assembly[NCRISC])
