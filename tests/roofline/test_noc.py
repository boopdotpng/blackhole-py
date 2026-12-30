"""NoC collectives roofline (L1 copy, mcast, send, gather, barrier, remote_read), FW ABI edge cases & offline codegen."""
from __future__ import annotations

import random
import struct

import numpy as np
import pytest

import tinybh as bh
from extra.bfp import pack_bfp4, pack_bfp8
from tinybh import dtypes
from tinybh.asm import RInst, RV32Builder, S0, ZERO, assemble_rv32
from tinybh.compiler.ir import BRISC, MATH, NCRISC, PACK, UNPACK
from tinybh.compiler.trace import rect
from tinybh.runtime import Queue, abi
from tinybh.runtime.abi import Program
from .harness import Steady, hw, inner_loop, noc_flits, steady_kernel
from .noc import fanin_cycles, reference, ring_cycles


@bh.kernel(cores=10)
def _k_dual_noc_ring(g, x, *, trips=16):
  w = g.l1(x, shared=True)
  w[...] = x
  g.barrier(g.core.col)
  for _ in g.loop(trips):
    w.remote_read((0, (g.core.y + 1) % 10))
    x.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))
  return w.remote_read((0, (g.core.y + 1) % 10)), x.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))


@hw
@pytest.mark.parametrize("noc,step", [(0, 1), (1, 1), (1, -1)])
@pytest.mark.parametrize("size", [4096, 16384])
def test_raw_noc_ring(card, noc, step, size):
  short = step == 1 - 2 * noc
  # Measured P150 cycles, ordered stream / wait for ACK / FW_SEND stream.
  # The reverse route shares the busiest link nine ways, independent of the payload.
  baselines = {4096: (74, 223, 182), 16384: (267, 423, 284)} if short else {4096: (777, 870, 804), 16384: (2829, 2836, 2829)}
  for mode, baseline in zip(("stream", "ack", "fw"), baselines[size]):
    if mode == "fw" and not noc: continue  # FW_SEND is the NoC1 asynchronous queue.
    reference(card, 10, noc, step, size, mode, Steady(ring_cycles(size, mode, short=short), baseline * 1.05))


@hw
def test_collectives_roofline(card):
  nw, packet = len(card.workers), noc_flits(4096)
  # Time direct NIU protocols before allocating any live inputs at DATA_BASE.
  # Absolute gates protect against a shared slowdown. Relative gates isolate DSL + firmware cost.
  def paired(mode, cores, model, raw_base, dsl_base):
    size = 0 if mode == "barrier" else 4096
    noc, step = (0, 1) if mode == "exchange" else (1, 0)
    raw = reference(card, cores, noc, step, size, mode, Steady(model, raw_base * 1.05))
    return Steady(model, 1.05 * dsl_base * min(1, raw / raw_base))
  send = paired("exchange", 10, ring_cycles(4096), 411, 532)
  gather = paired("gather", 10, 10 * packet, 997, 1262)
  bar_col = paired("barrier", 10, fanin_cycles(10), 258, 332)
  mc_col = paired("mcast", 10, fanin_cycles(10, 4096), 311, 380)
  bar_all = paired("barrier", nw, fanin_cycles(nw), 980, 1065)
  mc_all = paired("mcast", nw, fanin_cycles(nw, 4096), 1033, 1112)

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

  elem4 = np.arange(4 * 16 * 16, dtype=np.float32).reshape(4, 16, 16) * 1e-4
  vals = np.arange(1, 11, dtype=np.float32)[:, None, None, None] + elem4
  t4, t1 = (bh.Buffer.shard_l1(a, card, layout=bh.TILED) for a in (vals, vals[:, :1].copy()))
  all4_np = np.broadcast_to(vals[0], (nw, 4, 16, 16)).copy() + np.arange(nw, dtype=np.float32)[:, None, None, None]
  all4 = bh.Buffer.shard_l1(all4_np, card, layout=bh.TILED)
  all1 = bh.Buffer.shard_l1(np.arange(nw, dtype=np.float32)[:, None, None, None] + elem4[:1], card, layout=bh.TILED)
  try:
    steady_kernel(card, k_l1_copy, (t4,), 2048, 512, "L1 copy 4f", Steady(packet, 213 * 1.05),
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[w]) for w in range(4)])
    steady_kernel(card, k_mcast_col, (t4,), 512, 128, "L1 mcast col 4f", mc_col,
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[0]) for w in range(10)])
    steady_kernel(card, k_send_ring, (t4,), 512, 128, "L1 send ring 4f", send,
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[(w + 9) % 10]) for w in range(10)])
    steady_kernel(card, k_gather_col, (t4,), 512, 128, "L1 gather 10x 4f", gather,
                  lambda y, _: np.testing.assert_array_equal(y.numpy(worker=0, raw=True), vals))
    steady_kernel(card, k_barrier_col, (t1,), 512, 128, "L1 barrier 10c", bar_col,
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[w, :1]) for w in range(10)])
    steady_kernel(card, k_remote_read, (t4,), 512, 128, "L1 remote_read 4f", Steady(10 * packet, 672 * 1.05),
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[0]) for w in range(10)])
    steady_kernel(card, k_mcast_all, (all4,), 256, 64, f"L1 mcast all {nw}c", mc_all,
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals[0]) for w in (0, nw // 2, nw - 1)])
    steady_kernel(card, k_barrier_all, (all1,), 256, 64, f"L1 barrier all {nw}c", bar_all,
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), np.full((1, 16, 16), float(w), np.float32) + elem4[:1])
                                for w in (0, nw // 2, nw - 1)])
  finally:
    for b in (t4, t1, all4, all1): b.free()


@hw
@pytest.mark.parametrize("faces,step,baseline", [(4, 1, 776), (16, 1, 1132), (16, -1, 1250), (64, 1, 2715)])
def test_noc_ring_feedback(card, faces, step, baseline):
  """Unlike isolated send latency, the final payload depends on every trip, including the local copy."""
  @bh.kernel(cores=10)
  def rotate(g, x, *, trips):
    w = g.l1(x)
    x.l1_copy(to=w)
    peer = lambda d: (0, (g.core.y + (d % 10)) % 10)
    for _ in g.loop(trips): w.send(to=peer(step), source=peer(-step)).l1_copy(to=w)
    return w

  data = np.arange(10 * faces * 256, dtype=np.float32).reshape(10, faces, 16, 16)
  x = bh.Buffer.shard_l1(data, card, layout=bh.TILED)
  def check(y, n):
    for w in range(10): np.testing.assert_array_equal(y.numpy(worker=w, raw=True), data[(w - n * step) % 10])
  model = ring_cycles(faces * 1024) + noc_flits(faces * 1024)
  try: steady_kernel(card, rotate, (x,), 259, 63, f"send y{step:+} + local copy {faces}f", Steady(model, baseline * 1.05), check)
  finally: x.free()


@hw
@pytest.mark.parametrize("cores,noc", [(1, 0), (11, 1), (20, 0)])
def test_noc_mcast_loopback(card, cores, noc):
  """Vary the payload on every trip, across a burst boundary, including a partial final column."""
  @bh.kernel(cores=cores)
  def replicate(g, x):
    out = g.l1(x)
    for i in g.loop(9): x[i].mcast(to=g.core.all, noc=noc).l1_copy(to=out[i])
    return out

  data = np.arange(cores * 9 * 17 * 256, dtype=np.float32).reshape(cores, 9, 17, 16, 16)
  x = bh.Buffer.shard_l1(data, card, layout=bh.TILED)
  try:
    y = replicate(x)
    try:
      for w in range(cores): np.testing.assert_array_equal(y.numpy(worker=w, raw=True), data[0])
    finally: y.free()
  finally: x.free()


@hw
def test_dual_noc_ring_and_mesh_bisection(card):
  """Dual-NoC bidirectional ring (NoC1 remote_read + NoC0 send = 128 B/cyc) and 140c 2D bisection/ring rooflines."""
  nw, cols, rows = len(card.workers), card.grid.cols, card.grid.rows
  half_c = cols // 2

  @bh.kernel(cores=nw)
  def k_bisection_swap(g, x, *, trips):
    peer = ((g.core.x + half_c) % cols, g.core.y)
    for _ in g.loop(trips): x.send(to=peer, source=peer)
    return x.send(to=peer, source=peer)

  @bh.kernel(cores=nw)
  def k_ring_all(g, x, *, trips):
    nxt, prv = (g.core.id + 1) % nw, (g.core.id + nw - 1) % nw
    for _ in g.loop(trips): x.send(to=(nxt // rows, nxt % rows), source=(prv // rows, prv % rows))
    return x.send(to=(nxt // rows, nxt % rows), source=(prv // rows, prv % rows))

  elem4 = np.arange(4 * 16 * 16, dtype=np.float32).reshape(4, 16, 16) * 1e-4
  vals10 = np.arange(1, 11, dtype=np.float32)[:, None, None, None] + elem4
  vals_all = np.arange(nw, dtype=np.float32)[:, None, None, None] + elem4
  t10, tall = (bh.Buffer.shard_l1(a, card, layout=bh.TILED) for a in (vals10, vals_all))
  check_ws = sorted({0, rows - 1, nw // 2, nw - 1})
  try:
    def chk_dual(res, _):
      ra, rb = res
      for w in range(10):
        np.testing.assert_array_equal(ra.numpy(worker=w, raw=True), vals10[(w + 1) % 10])
        np.testing.assert_array_equal(rb.numpy(worker=w, raw=True), vals10[(w + 9) % 10])
    steady_kernel(card, _k_dual_noc_ring, (t10,), 512, 128, "Dual-NoC bidir ring 10c 8K", Steady(ring_cycles(4096), 575 * 1.05), chk_dual)
    steady_kernel(card, k_bisection_swap, (tall,), 256, 64, f"2D bisection swap {nw}c 4f", Steady(half_c * noc_flits(4096), 974 * 1.05),
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals_all[(w + half_c * rows) % nw]) for w in check_ws])
    steady_kernel(card, k_ring_all, (tall,), 256, 64, f"2D ring all {nw}c 4f", Steady(ring_cycles(4096), 850 * 1.05),
                  lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals_all[(w + nw - 1) % nw]) for w in check_ws])
  finally:
    t10.free()
    tall.free()


@hw
def test_noc_dsl_variants(card):
  rng = np.random.default_rng(77)

  @bh.kernel(cores=6)
  def k_shard(g, x1, x2):
    o1, o2 = g.dram(x1), g.dram(x2)
    for i in g.shard(17): o1[i] = (x1[i].read() + bh.splat(i, (16, 16)).cast(dtypes.f32)).pack()
    for r, c in g.shard(3, 5): o2[r, c] = (x2[r, c].read() + bh.splat(r * 10 + c, (16, 16)).cast(dtypes.f32)).pack()
    return o1, o2

  a1, a2 = rng.normal(size=(17, 16, 16)).astype(np.float32), rng.normal(size=(3, 5, 16, 16)).astype(np.float32)
  b1, b2 = (bh.Buffer.from_numpy(a, layout=bh.TILED, device=card) for a in (a1, a2))
  try:
    o1, o2 = k_shard(b1, b2)
    try:
      np.testing.assert_allclose(o1.numpy(), a1 + np.arange(17, dtype=np.float32)[:, None, None], rtol=1e-5)
      rc = (np.arange(3)[:, None] * 10 + np.arange(5)[None, :]).astype(np.float32)[:, :, None, None]
      np.testing.assert_allclose(o2.numpy(), a2 + rc, rtol=1e-5)
    finally:
      o1.free()
      o2.free()
  finally:
    b1.free()
    b2.free()

  @bh.kernel(cores=20)
  def k_rect(g, dram_t, small_l1):
    by = (g.core.y // 2) * 2
    sub = rect(0, by, 2, 2, root=(1, by + 1), noc=1)
    return dram_t[g.core.y // 2].mcast(to=sub), small_l1.mcast(to=sub)

  d_np = rng.normal(size=(5, 16, 16)).astype(np.float32)
  s_np = np.arange(20, dtype=np.float32)[:, None, None] + np.arange(16, dtype=np.float32)[None, None, :] * 0.01
  bd, bs = bh.Buffer.from_numpy(d_np, layout=bh.TILED, device=card), bh.Buffer.shard_l1(s_np, card, layout=bh.TILED)
  try:
    od, os_ = k_rect(bd, bs)
    try:
      for x in range(2):
        for y in range(10):
          w, grp = x * 10 + y, y // 2
          np.testing.assert_array_equal(od.numpy(worker=w, raw=True), d_np[grp])
          np.testing.assert_array_equal(os_.numpy(worker=w, raw=True), s_np[10 + grp * 2 + 1])
    finally:
      od.free()
      os_.free()
  finally:
    bd.free()
    bs.free()

  @bh.kernel(cores=20)
  def k_pred_comm(g, x):
    return (
      x.send(to=(g.core.x, g.core.y + 1), source=(g.core.x, g.core.y - 1), when=(g.core.y % 2 == 0), recv_when=(g.core.y % 2 == 1)),
      x.gather(root=(0, 0), at=g.core.y // 2, count=5, when=(g.core.x == 0) & (g.core.y % 2 == 0)),
      x.gather(root=(0, g.core.y), at=g.core.x, count=2),
    )

  x20 = np.arange(20, dtype=np.float32)[:, None, None] + np.arange(256, dtype=np.float32).reshape(16, 16) * 1e-3
  bx20 = bh.Buffer.shard_l1(x20, card, layout=bh.TILED)
  try:
    o_sent, o_gp, o_gm = k_pred_comm(bx20)
    try:
      for c in range(2):
        for r in range(1, 10, 2): np.testing.assert_array_equal(o_sent.numpy(worker=c * 10 + r, raw=True), x20[c * 10 + r - 1])
      np.testing.assert_array_equal(o_gp.numpy(worker=0, raw=True), x20[0:10:2])
      for r in range(10): np.testing.assert_array_equal(o_gm.numpy(worker=r, raw=True), np.stack([x20[r], x20[10 + r]]))
    finally:
      o_sent.free()
      o_gp.free()
      o_gm.free()
  finally: bx20.free()

  @bh.kernel(cores=6)
  def k_copy(g, xi, xb8, xb4):
    out = g.dram((6, 16, 16), dtypes.i32)
    out[g.core.id] = xi.l1_copy()
    return out, xb8.l1_copy(), xb4.l1_copy()

  xi_np = np.arange(6 * 256, dtype=np.int32).reshape(6, 16, 16)
  f_np = rng.uniform(-2, 2, (2, 16, 16)).astype(np.float32)
  raw_b8, raw_b4 = pack_bfp8(f_np, group=2), pack_bfp4(f_np, group=2)
  bi = bh.Buffer.shard_l1(xi_np, card, layout=bh.TILED)
  def _bfp_l1(arr, dt):
    raw, spec = bh.Buffer.pack_numpy(arr, dt, layout=bh.TILED)
    buf = bh.Buffer.l1(spec, device=card, cores=0x3F)
    for cid in range(6): card.at(card.workers[cid], buf.mem.addr).mv[:buf.nbytes] = raw.tobytes()
    return buf
  bb8, bb4 = _bfp_l1(raw_b8, dtypes.bfp8), _bfp_l1(raw_b4, dtypes.bfp4)
  try:
    o_out, o_b8, o_b4 = k_copy(bi, bb8, bb4)
    try:
      np.testing.assert_array_equal(o_out.numpy(), xi_np)
      np.testing.assert_array_equal(o_b8.numpy(worker=3, raw=True), raw_b8)
      np.testing.assert_array_equal(o_b4.numpy(worker=4, raw=True), raw_b4)
    finally:
      o_out.free()
      o_b8.free()
      o_b4.free()
  finally:
    bi.free()
    bb8.free()
    bb4.free()


@hw
def test_fw_abis_and_edge_cases(card):
  base, ret, nw = abi.DATA_BASE, assemble_rv32([])[0], len(card.workers)

  for niu in (0, 1):
    for target in (0, 1):
      coord, peer, local = card.grid.core_noc(target) | (niu << 24), card.workers[target], card.workers[0]
      card.write32(peer, base, 10)
      card.write32(local, base + 16, 0)
      b = RV32Builder()
      b.fw.atomic(base, coord, response=base + 16)
      b.fw.atomic(base, coord)
      b.fw.atomic(base, coord)
      code = assemble_rv32(b.insts)[0]
      prog = Program.pack((*((ret, code) if niu else (code, ret)), ret, ret, ret), active=1, flags=abi.PROG_DMA_ONLY, scratch=(base + 64,))
      g = Queue()
      g.exec(card, prog)
      g.compile().run(wait=True)
      assert (card.read32(local, base + 16), card.read32(peer, base)) == (10, 13)

  tag_val = 0x5A3C1234
  for w in (0, nw // 2, nw - 1): card.write32(card.workers[w], base + 128, 0)
  card.write32(card.workers[0], base + 128, tag_val)
  b = RV32Builder()
  done = b.label("done")
  b.emit(RInst("bne", rs1=b.ld(ZERO, abi.CORE_ID), rs2=ZERO, label=done))
  b.fw.bcast(base + 128, 64, abi.RECT_ALL | (1 << 24))
  b.fw.drain()
  b.emit(RInst("label", label=done))
  prog = Program.pack((ret, assemble_rv32(b.insts)[0], ret, ret, ret), active=nw, flags=abi.PROG_DMA_ONLY, scratch=(base + 256,) * nw)
  g = Queue()
  g.exec(card, prog)
  g.compile().run(wait=True)
  for w in (0, 1, nw // 2, nw - 1): assert card.read32(card.workers[w], base + 128) == tag_val

  for off, nbytes in ((4, 64), (20, 100), (36, 300), (8, 12)):
    payload = random.Random(off * 1000 + nbytes).randbytes(nbytes)
    src_dram, dst_dram = card.alloc_dram(off + nbytes + 64), card.alloc_dram(off + nbytes + 64)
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
      src_dram.free()
      dst_dram.free()

  def store_last(nbytes):
    b = RV32Builder()
    b.st(b.ld(S0, 0), b.ld(S0, nbytes - 4), 0)
    b.emit(RInst("fence"))
    return Program.pack((assemble_rv32(b.insts)[0], ret, ret, ret, ret), active=nw, flags=abi.PROG_DMA_ONLY, scratch=(base + 64,) * nw)
  noop = Program.pack((ret,) * 5, active=1, flags=abi.PROG_DMA_ONLY)
  g = Queue()
  for _ in range(255): g.exec(card, noop)
  for i, nbytes in enumerate((128, abi.ARG_BYTES)):
    g.exec(card, store_last(nbytes), struct.pack("<I", base + 4 * i).ljust(nbytes - 4, b"\0") + struct.pack("<I", 111 + i))
  g.compile().run(wait=True)
  for w in (card.workers[0], card.workers[-1]): assert (card.read32(w, base), card.read32(w, base + 4)) == (111, 112)


# ---- Offline codegen checks ----

def test_noc_collectives_codegen():
  p_cp = bh.kernel(lambda g, x: x.l1_copy(), cores=140).lower(bh.Buffer((4, 16, 16), dtypes.bfp8, l1=True))
  assert all(o.kind == "DMA" and o.arg == "l1_copy" for o in p_cp.ops)
  assert any(i.op == "call" and i.imm == abi.FW_SEND for i in p_cp.assembly[NCRISC])
  for role in (UNPACK, MATH, PACK): assert not any(i.op == "tx" for i in p_cp.assembly[role])

  l1_mc = bh.kernel(lambda g, x: x.mcast(to=g.core.col), cores=10)
  for shape in ((1, 16), (4, 16, 16)):
    code = l1_mc.lower(bh.Buffer(shape, dtypes.f32, l1=True)).assembly[NCRISC]
    calls = {i.imm for i in code if i.op in ("call", "tail")}
    assert abi.FW_MCAST in calls and abi.FW_SEND not in calls

  @bh.kernel(cores=20)
  def noc_variants(g, x):
    y0 = (g.core.y // 5) * 5
    sub = rect(0, y0, 2, 5, root=(1, y0 + 2), noc=1)
    with g.when(g.core.id < 3): g.l1((1, 16), dtypes.i32).store_l1(0, g.core.id)
    return (x.mcast(to=sub),
            x.send(to=(g.core.x, g.core.y + 1), source=(g.core.x, g.core.y - 1), when=(g.core.y % 2 == 0), recv_when=(g.core.y % 2 == 1)),
            x.gather(root=(0, g.core.y), at=g.core.x, count=2))
  p_v = noc_variants.lower(bh.Buffer((16, 16), dtypes.f32, l1=True))
  assert p_v.binary.image and {abi.FW_MCAST, abi.FW_PUT} <= {i.imm for i in p_v.assembly[NCRISC] if i.op == "call"}
  assert any(i.op == "call" and i.imm == abi.FW_ATOMIC for i in p_v.assembly[BRISC] + p_v.assembly[NCRISC])

  p_dr = _k_dual_noc_ring.lower(bh.Buffer((4, 16, 16), dtypes.f32, l1=True))
  assert any(i.op == "call" and i.imm == abi.FW_DMA for i in inner_loop(p_dr.assembly[BRISC]))
  assert any(i.op == "call" and i.imm == abi.FW_PUT for i in inner_loop(p_dr.assembly[NCRISC]))
