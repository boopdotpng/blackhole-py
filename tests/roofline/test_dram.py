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
from .harness import PCIE_PEAK_GBPS, Steady, bw, dram_b_per_cyc, dram_peak_gbps, hw, noc_flits, samples_us, steady, steady_kernel
from .noc import assemble, loop, port


@hw
@pytest.mark.parametrize("size", [64, 4096])
@pytest.mark.parametrize("write", [False, True], ids=["read", "write-ack"])
def test_dram_latency(card, size, write):
  """One outstanding transaction. Reuse the exact same port/page for NIU vs FW_DMA."""
  buf, local = card.alloc_dram(4096), abi.DATA_BASE
  def sample(n, raw):
    role = int(write)
    b = RV32Builder()
    # Prime the address and VC once with the board's actual DRAM mapping.
    b.fw.dma(S0, 0, local, size); b.fw.drain()
    # Poison the priming result (read), or change the source (write), so
    # checking the first word below requires a transfer from the actual loop.
    b.st(b.li(local), b.li(n) if write else ZERO, 0); b.fence()
    if raw:
      cmd, _, drain = port(b, role, 1 + role)
      b.st(cmd, b.li(5 << 10), 24)
      with loop(b, n): b.st(cmd, b.li(1), 64); drain()
    else:
      with loop(b, n): b.fw.dma(S0, 0, local, size); b.fw.drain()
    code, ret = assemble(b), assemble_rv32([])[0]
    prog = Program.pack((*((ret, code) if write else (code, ret)), ret, ret, ret), active=1,
                        flags=abi.PROG_DMA_ONLY, scratch=(local + size,))
    marker = n.to_bytes(4, "little") * (size // 4)
    l1 = card.at(card.workers[0], local).mv[:size]
    l1[:] = (bytes(4) + marker[4:]) if write else bytes(size)
    card.copy_host(True, buf.addr, bytes(size) if write else marker)
    g = Queue(); g.exec(card, prog, [buf], timed=True)
    ts = samples_us(g.compile())
    if write: card.copy_host(False, buf.addr, got := bytearray(size))
    else: got = bytes(l1)
    assert got == marker
    return ts
  try:
    # Measured tile RTT plus the memory controller (boop-docs/notes/noc_findings.md).
    # A write ACK is not a measure of when the bytes reach GDDR6.
    model = (319 if write else 415) + (size // 64 - 1) * (1 if write else 1.4)
    name = f"DRAM {'write ACK' if write else 'read'} {size}B"
    niu, fw = ({64: (328, 414), 4096: (400, 486)} if write else {64: (434, 516), 4096: (535, 625)})[size]
    steady(f"NIU {name}", card.name, lambda n: sample(n, True), 512, 128, Steady(model, niu * 1.02))
    steady(f"FW {name}", card.name, lambda n: sample(n, False), 512, 128, Steady(model, fw * 1.02))
  finally: buf.free()


@hw
@pytest.mark.parametrize("pages", [1, 4, 16], ids=["4K", "16K", "64K"])
@pytest.mark.parametrize("write", [False, True], ids=["read", "write"])
def test_dram_stream(card, pages, write):
  """Single worker, one drain at the end. Report cycles per page, not per service call."""
  total, page, local = 1 << 20, 4096, abi.DATA_BASE
  chunk = pages * page
  buf = card.alloc_dram(total)
  def sample(npages):
    b = RV32Builder()
    with loop(b, npages // pages) as i:
      off = b.op("slli", b.op("andi", i, imm=total // chunk - 1), imm=chunk.bit_length() - 1)
      b.fw.dma(S0, off, b.op("add", b.li(local), off), chunk)
    b.fw.drain()
    code, ret = assemble(b), assemble_rv32([])[0]
    flags = abi.PROG_DMA_ONLY | (0 if write else abi.PROG_READ_PORTS)
    prog = Program.pack((*((ret, code) if write else (code, ret)), ret, ret, ret), active=1, flags=flags, scratch=(local + total,))
    pattern = random.Random(npages).randbytes(total)
    # Large host copies also use worker scratch. Initialize L1 last.
    card.copy_host(True, buf.addr, bytes(total) if write else pattern)
    l1 = card.at(card.workers[0], local).mv[:total]
    l1[:] = pattern if write else bytes(total)
    g = Queue(); g.exec(card, prog, [buf], timed=True)
    ts = samples_us(g.compile())
    if write: card.copy_host(False, buf.addr, got := bytearray(total))
    else: got = bytes(l1)
    assert got == pattern
    return ts
  try:
    # Each DRAM page is a separate request, even for contiguous addresses.
    wire = noc_flits(page)
    limit = (110 if write else 106) if pages == 1 else wire
    name = f"FW DMA {'W' if write else 'R'} {chunk // 1024}K call / 4K"
    steady(name, card.name, sample, 4096, 1024, Steady(wire, limit * 1.05))
  finally: buf.free()


@hw
def test_dram_stream_completion(card):
  """A posted completion covers earlier unsignalled pages, even across a FIFO refill."""
  page, base, flag = 4096, abi.DATA_BASE, abi.KERNEL_CTRL
  size = 34 * page
  src, dst = card.alloc_dram(size), card.alloc_dram(size)
  try:
    pattern = random.Random(0).randbytes(size)
    card.copy_host(True, src.addr, pattern)
    card.copy_host(True, dst.addr, bytes(size))
    card.at(card.workers[0], base).mv[:size] = bytes(size)
    br, nc = RV32Builder(), RV32Builder()
    for k in range(2):
      off = k * size // 2
      br.fw.dma(S0, off, base + off, 16 * page)
      end = off + 16 * page
      br.fw.dma(S0, end, base + end, page, flag, k + 1)
      br.fw.wait(flag, k + 1)
      nc.fw.wait(flag, k + 1)
      nc.fw.dma(nc.op("addi", S0, imm=8), off, base + off, size // 2)
    ret = assemble_rv32([])[0]
    prog = Program.pack((assemble(br), assemble(nc), ret, ret, ret), active=1, flags=abi.PROG_DMA_ONLY,
                        ctrl=16, scratch=(base + size,))
    g = Queue(); g.exec(card, prog, [src, dst]); g.compile().run(wait=True)
    card.copy_host(False, dst.addr, got := bytearray(size))
    assert got == pattern
  finally:
    src.free(); dst.free()


@hw
@pytest.mark.parametrize("pages", [1, 4], ids=["4K", "16K"])
def test_dram_ticket_stream(card, pages):
  """Signalled DRAM reads (dma<Dma::Ticket1> / Ticket) with a ring of 4 flags."""
  total, page, local, flag_base = 1 << 20, 4096, abi.DATA_BASE, abi.KERNEL_CTRL
  chunk = pages * page
  buf = card.alloc_dram(total)
  def sample(npages):
    b = RV32Builder()
    with loop(b, npages // pages) as i:
      off = b.op("slli", b.op("andi", i, imm=total // chunk - 1), imm=chunk.bit_length() - 1)
      slot = b.op("slli", b.op("andi", i, imm=3), imm=2)
      b.fw.dma(S0, off, b.op("add", b.li(local), off), chunk, b.op("add", b.li(flag_base), slot), b.op("addi", i, imm=1))
    b.fw.drain()
    code, ret = assemble(b), assemble_rv32([])[0]
    prog = Program.pack((code, ret, ret, ret, ret), active=1, flags=abi.PROG_DMA_ONLY | abi.PROG_READ_PORTS,
                        ctrl=16, scratch=(local + total,))
    pattern = random.Random(npages).randbytes(total)
    card.copy_host(True, buf.addr, pattern)
    l1 = card.at(card.workers[0], local).mv[:total]
    l1[:] = bytes(total)
    g = Queue(); g.exec(card, prog, [buf], timed=True)
    ts = samples_us(g.compile())
    assert bytes(l1) == pattern
    return ts
  try:
    wire = noc_flits(page)
    limit = 225 if pages == 1 else 96
    steady(f"FW DMA R ticket {chunk // 1024}K / 4K", card.name, sample, 4096, 1024, Steady(wire, limit * 1.05))
  finally: buf.free()


@hw
@pytest.mark.parametrize("chunk", [4096, 16384], ids=["4K", "16K"])
def test_dram_raw_ports(card, chunk):
  nw, per_worker = len(card.workers), 1 << 20
  peak, scale = dram_peak_gbps(card), card.grid.banks / 8.0
  buf = card.alloc_dram(nw * per_worker)
  check_workers = sorted({0, nw // 2, nw - 1})
  try:
    def make_prog(is_write, read_ports):
      iters, shift = per_worker // chunk, chunk.bit_length() - 1
      b = RV32Builder()
      base = b.op("mul", b.ld(ZERO, abi.CORE_ID), b.li(per_worker))
      i = b.vreg()
      b.emit(RInst("li", i, imm=0))
      lim, top = b.li(iters), b.label("L")
      b.emit(RInst("label", label=top))
      b.fw.dma(S0, b.op("add", base, b.op("slli", i, imm=shift)), abi.DATA_BASE, chunk)
      b.emit(RInst("addi", i, i, imm=1))
      b.emit(RInst("blt", rs1=i, rs2=lim, label=top))
      b.fw.drain()
      code, ret = assemble_rv32(b.insts)[0], assemble_rv32([])[0]
      flags = abi.PROG_DMA_ONLY | (abi.PROG_READ_PORTS if read_ports else 0)
      return Program.pack((*((ret, code) if is_write else (code, ret)), ret, ret, ret),
                          active=nw, flags=flags, scratch=(abi.DATA_BASE + chunk,) * nw)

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
            pat[:, 0], pat[:, -1] = marker, marker ^ 0xFFFF
            card.copy_host(True, buf.addr + w * per_worker, pat.tobytes())

        tag = f"raw {'W' if is_write else 'R'} {chunk // 1024:2d}K {'2R/1W' if rp else '1R/2W'}"
        g = Queue()
        g.exec(card, make_prog(is_write, rp), [buf], timed=True)
        min_gbps = ((470 if rp else 390) if not is_write else (315 if rp else 445)) * scale
        rates[is_write, rp] = bw(tag, card.name, g.compile(), nw * per_worker, peak, min_gbps)

        for w in check_workers:
          marker = 0xA5000000 | (int(is_write) << 20) | (int(rp) << 16) | w
          if is_write:
            last_off = (w + 1) * per_worker - chunk
            got0, got1 = bytearray(4), bytearray(4)
            card.copy_host(False, buf.addr + last_off, got0)
            card.copy_host(False, buf.addr + last_off + chunk - 4, got1)
            assert (struct.unpack("<I", got0)[0], struct.unpack("<I", got1)[0]) == (marker, marker ^ 0xFFFF)
          else:
            assert (card.read32(card.workers[w], abi.DATA_BASE), card.read32(card.workers[w], abi.DATA_BASE + chunk - 4)) == (marker, marker ^ 0xFFFF)

    assert rates[False, True] > rates[False, False] + 40.0 * scale
    assert rates[True, False] > rates[True, True] + 100.0 * scale
  finally:
    buf.free()


@hw
def test_dram_dsl(card):
  nw, rows, b_per_cyc = len(card.workers), card.grid.rows, dram_b_per_cyc(card)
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
  xall = np.arange(nw, dtype=np.float32)[:, None, None, None, None] + np.arange(8, dtype=np.float32)[None, :, None, None, None] * 0.1 + elem
  x2d = (np.arange(nw, dtype=np.float32)[:, None, None, None, None, None] +
         np.arange(4, dtype=np.float32)[None, :, None, None, None, None] * 0.1 + elem2d)
  xrow = np.arange(1, rows + 1, dtype=np.float32)[:, None, None, None, None] + np.arange(8, dtype=np.float32)[None, :, None, None, None] * 0.25 + elem
  x1 = np.arange(1, 9, dtype=np.float32)[:, None, None, None] + elem
  b_all, b_2d, b_row, b_1 = (bh.Buffer.from_numpy(a, layout=bh.TILED, device=card) for a in (xall, x2d, xrow, x1))
  l1_1d_np = np.arange(nw, dtype=np.float32)[:, None, None, None] + 10.0 + elem
  l1_2d_np = np.arange(nw, dtype=np.float32)[:, None, None, None, None] + 20.0 + elem2d[:, :4]
  l1_in, l1_2d = (bh.Buffer.shard_l1(a, card, layout=bh.TILED) for a in (l1_1d_np, l1_2d_np))
  out_2d = bh.Buffer.from_numpy(np.full((nw, 4, 2, 8, 16, 16), -7.0, np.float32), layout=bh.TILED, device=card)
  try:
    f_1d, f_2d = nw * 4096 / b_per_cyc, nw * 8192 / b_per_cyc
    rd_flags = {abi.PROG_READ_PORTS: True, abi.PROG_DMA_ONLY: True}
    wr_flags = {abi.PROG_READ_PORTS: False, abi.PROG_DMA_ONLY: True}
    steady_kernel(card, dram_read, (b_all,), 256, 64, f"DRAM read {nw}c", Steady(f_1d, f_1d * 1.08),
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), xall[w, 0]) for w in check_ws],
                  flag_checks=rd_flags)
    steady_kernel(card, dram_write, (l1_in,), 256, 64, f"DRAM write {nw}c", Steady(f_1d, f_1d * 1.15),
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(raw=True)[w, s], l1_1d_np[w]) for w in check_ws for s in (0, 7)],
                  outputs=True, flag_checks=wr_flags)
    def chk_w2d(y, _):
      got = y.numpy(raw=True)
      for w in check_ws:
        for slot in (0, 3):
          np.testing.assert_array_equal(got[w, slot, :, :4], l1_2d_np[w])
          np.testing.assert_array_equal(got[w, slot, :, 4:], np.full((2, 4, 16, 16), -7.0, np.float32))
    steady_kernel(card, dram_write_2d, (l1_2d, out_2d), 128, 32, f"DRAM 2D write {nw}c", Steady(f_2d, f_2d * 1.22),
                  chk_w2d, free_output=False, flag_checks=wr_flags)
    steady_kernel(card, dram_read_2d, (b_2d,), 128, 32, f"DRAM 2D read {nw}c", Steady(f_2d, f_2d * 1.12),
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), x2d[w, 0, :, :4]) for w in check_ws],
                  flag_checks=rd_flags)
    steady_kernel(card, dram_mcast_row, (b_row,), 256, 64, "DRAM mcast row", Steady(max(rows * 4096 / b_per_cyc, noc_flits(4096)), 690.0),
                  lambda y, n: [np.testing.assert_allclose(y.numpy(worker=w, raw=True), xrow[w % rows].mean(axis=0) * n, rtol=1e-5, atol=1e-4)
                                for w in (0, 7, 17, nw - 1)])
    steady_kernel(card, dram_mcast_all, (b_1,), 128, 32, f"DRAM mcast all {nw}c", Steady(noc_flits(4096), 1150.0),
                  lambda y, n: [np.testing.assert_allclose(y.numpy(worker=w, raw=True), x1.mean(axis=0) * n, rtol=1e-5, atol=1e-4) for w in check_ws])
  finally:
    for buf in (b_all, b_2d, b_row, b_1, l1_in, l1_2d, out_2d): buf.free()


@hw
@pytest.mark.parametrize("faces,min_fraction", [(1, 0.50), (4, 0.75)])
def test_sharded_affine(card, faces, min_fraction):
  """End-to-end mixed DRAM traffic: all five RISCs, uneven shards, one fused SFPU pass."""
  nw, peak = len(card.workers), dram_peak_gbps(card)
  @bh.kernel(cores=nw)
  def affine(g, x):
    out = g.dram(x)
    for i in g.shard(x.shape[0]): out[i] = x[i].read() * 2.0 + 1.0
    return out

  a = np.arange((nw * 64 + 7) * faces * 256, dtype=np.float32).reshape(-1, faces, 16, 16)
  x = bh.Buffer.from_numpy(a, layout=bh.TILED, device=card)
  q = Queue()
  y = affine.enqueue(q, x, timed=True)
  try:
    bw(f"sharded affine {nw}c {faces}f", card.name, q.compile(), x.nbytes + y.nbytes, peak, peak * min_fraction)
    np.testing.assert_array_equal(y.numpy(raw=True), a * 2 + 1)
  finally:
    x.free()
    y.free()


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
    h.free()
    d.free()

  for size, off in ((1, 3), (4097, 9), (131073, 4), (64, 0), (131008, 0), (131009, 0), (2**20 + 65, 0)):
    raw = random.Random(size).randbytes(size)
    src, dst, buf = card.alloc_host(size), card.alloc_host(size + 2), card.alloc_dram(size + off).view(off, size)
    try:
      src.host[:], dst.host[:] = raw, b"~" * (size + 2)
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
      src.free()
      dst.free()
      buf.root.free()


# ---- Offline codegen checks ----

def test_dram_flags_codegen():
  p_r = bh.kernel(lambda g, x: x[g.core.id].read(), cores=140).lower(bh.Buffer((140, 4, 16, 16), dtypes.f32))
  assert bool(p_r.binary.flags & abi.PROG_READ_PORTS) and bool(p_r.binary.flags & abi.PROG_DMA_ONLY)

  @bh.kernel(cores=140)
  def w_only(g, x):
    out = g.dram((140, 4, 16, 16), dtypes.f32)
    out[g.core.id] = x
    return out
  p_w = w_only.lower(bh.Buffer((4, 16, 16), dtypes.f32, l1=True))
  assert not bool(p_w.binary.flags & abi.PROG_READ_PORTS) and bool(p_w.binary.flags & abi.PROG_DMA_ONLY)
