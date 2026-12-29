"""DRAM raw ports, DSL DRAM 1D/2D/mcast, and PCIe DMA rooflines & offline codegen."""
from __future__ import annotations

import random
import struct

import numpy as np
import pytest

import tinybh as bh
from tinybh import dtypes
from tinybh.asm import RInst, RV32Builder, S0, ZERO, assemble_rv32
from tinybh.runtime import Queue, abi
from tinybh.runtime.abi import Program
from .harness import NOC_BW, PCIE_PEAK_GBPS, Steady, bw, dram_b_per_cyc, dram_peak_gbps, hw, steady


@hw
@pytest.mark.parametrize("chunk", [4096, 16384], ids=["4K", "16K"])
def test_dram_raw_ports(card, chunk):
  nw = len(card.workers)
  per_worker = 1 << 20
  peak = dram_peak_gbps(card)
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

    assert rates[False, True] > rates[False, False] + 40.0 * scale
    assert rates[True, False] > rates[True, True] + 100.0 * scale
  finally:
    buf.free()


@hw
def test_dram_dsl(card):
  nw, rows = len(card.workers), card.grid.rows
  b_per_cyc = dram_b_per_cyc(card)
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
    def chk_read(y, _):
      try:
        for w in check_ws: np.testing.assert_array_equal(y.numpy(worker=w, raw=True), xall[w, 0])
      finally: y.free()
    run_d(dram_read, (b_all,), 256, 64, f"DRAM read {nw}c", Steady(f_1d, f_1d * 1.08), chk_read,
          expect_rp=True, expect_dma_only=True)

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

    def chk_read_2d(y, _):
      try:
        for w in check_ws: np.testing.assert_array_equal(y.numpy(worker=w, raw=True), x2d[w, 0, :, :4])
      finally: y.free()
    run_d(dram_read_2d, (b_2d,), 128, 32, f"DRAM 2D read {nw}c", Steady(f_2d, f_2d * 1.12), chk_read_2d,
          expect_rp=True, expect_dma_only=True)

    f_mc_row = max(rows * 4096 / b_per_cyc, 4096 / NOC_BW)
    def chk_mc_row(y, n):
      try:
        for w in (0, 7, 17, nw - 1):
          ry = w % rows
          ref = xrow[ry].mean(axis=0) * n
          np.testing.assert_allclose(y.numpy(worker=w, raw=True), ref, rtol=1e-5, atol=1e-4)
      finally: y.free()
    run_d(dram_mcast_row, (b_row,), 256, 64, "DRAM mcast row", Steady(f_mc_row, 690.0), chk_mc_row)

    f_mc_all = 4096 / NOC_BW
    def chk_mc_all(y, n):
      try:
        ref = x1.mean(axis=0) * n
        for w in check_ws: np.testing.assert_allclose(y.numpy(worker=w, raw=True), ref, rtol=1e-5, atol=1e-4)
      finally: y.free()
    run_d(dram_mcast_all, (b_1,), 128, 32, f"DRAM mcast all {nw}c", Steady(f_mc_all, 1150.0), chk_mc_all)
  finally:
    for buf in (b_all, b_2d, b_row, b_1): buf.free()


@hw
def test_pcie_dma(card):
  sz = 32 << 20
  h, d = card.alloc_host(sz), card.alloc_dram(sz)
  try:
    pattern = np.arange(sz // 4, dtype=np.uint32) * np.uint32(2654435761)
    h.host[:] = pattern.view(np.uint8)
    g = Queue()
    g.copy(d, h, timed=True)
    bw("PCIe DMA H2D 32M", card.name, g.compile(), sz, PCIE_PEAK_GBPS, 45.0, samples=7)
    h.host[:] = bytes(sz)
    g = Queue()
    g.copy(h, d, timed=True)
    bw("PCIe DMA D2H 32M", card.name, g.compile(), sz, PCIE_PEAK_GBPS, 45.0, samples=7)
    np.testing.assert_array_equal(np.frombuffer(h.host.mv, dtype=np.uint32), pattern)
  finally:
    h.free(); d.free()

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


# ---- Offline codegen checks ----

def test_dram_flags_codegen():
  @bh.kernel(cores=140)
  def r_only(g, x): return x[g.core.id].read()
  p_r = r_only.lower(bh.Buffer((140, 4, 16, 16), dtypes.f32))
  assert bool(p_r.binary.flags & abi.PROG_READ_PORTS) and bool(p_r.binary.flags & abi.PROG_DMA_ONLY)

  @bh.kernel(cores=140)
  def w_only(g, x):
    out = g.dram((140, 4, 16, 16), dtypes.f32)
    out[g.core.id] = x
    return out
  p_w = w_only.lower(bh.Buffer((4, 16, 16), dtypes.f32, l1=True))
  assert not bool(p_w.binary.flags & abi.PROG_READ_PORTS) and bool(p_w.binary.flags & abi.PROG_DMA_ONLY)
