"""NoC collectives roofline (L1 copy, mcast, send, gather, barrier, remote_read, channels, route), FW ABI edge cases & offline codegen."""
from __future__ import annotations

import random
import struct

import numpy as np

import tinybh as bh
from extra.bfp import pack_bfp4, pack_bfp8
from tinybh import dtypes
from tinybh.asm import RInst, RV32Builder, S0, ZERO, assemble_rv32
from tinybh.compiler.ir import BRISC, MATH, NCRISC, PACK, UNPACK
from tinybh.compiler.trace import rect
from tinybh.runtime import Queue, abi
from tinybh.runtime.abi import Program
from .harness import NOC_BW, Steady, hw, steady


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


@hw
def test_dual_noc_ring_and_mesh_bisection(card):
  """Dual-NoC bidirectional ring (NoC0 remote_read + NoC1 send = 128 B/cyc) and 140c 2D bisection/ring rooflines."""
  nw, cols, rows = len(card.workers), card.grid.cols, card.grid.rows

  # 1. Dual-NoC bidirectional ring on 10c column: BRISC pulls via NoC0 (remote_read) while NCRISC pushes via NoC1 (send).
  @bh.kernel(cores=10)
  def k_dual_noc_ring(g, x, *, trips):
    w = g.l1(x, shared=True)
    w[...] = x
    g.barrier(g.core.col)
    for _ in g.loop(trips):
      w.remote_read((0, (g.core.y + 1) % 10))
      x.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))
    return w.remote_read((0, (g.core.y + 1) % 10)), x.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))

  # 2. Full-grid 2D vertical bisection swap across all workers: left half <-> right half across cols // 2 hops.
  half_c = cols // 2
  @bh.kernel(cores=nw)
  def k_bisection_swap(g, x, *, trips):
    peer = ((g.core.x + half_c) % cols, g.core.y)
    for _ in g.loop(trips): x.send(to=peer, source=peer)
    return x.send(to=peer, source=peer)

  # 3. Full-grid 140c 2D 1-hop ring across all workers.
  @bh.kernel(cores=nw)
  def k_ring_all(g, x, *, trips):
    nxt = (g.core.id + 1) % nw
    prv = (g.core.id + nw - 1) % nw
    for _ in g.loop(trips): x.send(to=(nxt // rows, nxt % rows), source=(prv // rows, prv % rows))
    return x.send(to=(nxt // rows, nxt % rows), source=(prv // rows, prv % rows))

  elem4 = np.arange(4 * 16 * 16, dtype=np.float32).reshape(4, 16, 16) * 1e-4
  vals10 = np.arange(1, 11, dtype=np.float32)[:, None, None, None] + elem4
  vals_all = np.arange(nw, dtype=np.float32)[:, None, None, None] + elem4
  t10 = bh.Buffer.shard_l1(vals10, card, layout=bh.TILED)
  tall = bh.Buffer.shard_l1(vals_all, card, layout=bh.TILED)
  check_ws = sorted({0, rows - 1, nw // 2, nw - 1})

  def run_k(k, args, hi, lo, name, bound: Steady, check_fn):
    def run_n(n):
      g = Queue()
      y = k.specialize(trips=n).enqueue(g, *args, timed=True)
      return g.compile(), y
    def verify_and_free(y, n):
      try: check_fn(y, n)
      finally:
        for b in (y if isinstance(y, tuple) else (y,)): b.free()
    steady(name, card.name, run_n, hi, lo, bound, verify_and_free)

  try:
    def chk_dual(res, _):
      ra, rb = res
      for w in range(10):
        np.testing.assert_array_equal(ra.numpy(worker=w, raw=True), vals10[(w + 1) % 10])
        np.testing.assert_array_equal(rb.numpy(worker=w, raw=True), vals10[(w + 9) % 10])
    # 8 KiB bidirectional across both NoCs simultaneously -> 4 KiB/NoC = 64 cyc floor.
    run_k(k_dual_noc_ring, (t10,), 512, 128, "Dual-NoC bidir ring 10c 8K", Steady(4096 / NOC_BW, 1500.0), chk_dual)
    run_k(k_bisection_swap, (tall,), 256, 64, f"2D bisection swap {nw}c 4f", Steady(half_c * 4096 / NOC_BW, 3200.0),
          lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals_all[(w + half_c * rows) % nw]) for w in check_ws])
    run_k(k_ring_all, (tall,), 256, 64, f"2D ring all {nw}c 4f", Steady(4096 / NOC_BW, 1800.0),
          lambda y, _: [np.testing.assert_array_equal(y.numpy(worker=w, raw=True), vals_all[(w + nw - 1) % nw]) for w in check_ws])
  finally:
    t10.free(); tall.free()


@hw
def test_route_96c_and_channels_fanout(card):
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

  @bh.kernel(cores=20)
  def k_rect(g, dram_t, small_l1):
    by = (g.core.y // 2) * 2
    sub = rect(0, by, 2, 2, root=(1, by + 1), noc=1)
    d = dram_t[g.core.y // 2].mcast(to=sub)
    s = small_l1.mcast(to=sub)
    return d, s

  d_np = rng.normal(size=(5, 16, 16)).astype(np.float32)
  s_np = np.arange(20, dtype=np.float32)[:, None, None] + np.arange(16, dtype=np.float32)[None, None, :] * 0.01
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

  @bh.kernel(cores=20)
  def k_pred_comm(g, x):
    sent = x.send(to=(g.core.x, g.core.y + 1), source=(g.core.x, g.core.y - 1),
                  when=(g.core.y % 2 == 0), recv_when=(g.core.y % 2 == 1))
    g_pred = x.gather(root=(0, 0), at=g.core.y // 2, count=5, when=(g.core.x == 0) & (g.core.y % 2 == 0))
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


@hw
def test_fw_abis_and_edge_cases(card):
  base = abi.DATA_BASE
  ret = assemble_rv32([])[0]

  for niu in (0, 1):
    for target in (0, 1):
      coord = card.grid.core_noc(target) | (niu << 24)
      peer, local = card.workers[target], card.workers[0]
      card.write32(peer, base, 10)
      card.write32(local, base + 16, 0)
      b = RV32Builder()
      b.fw.atomic(base, coord, response=base + 16)
      b.fw.atomic(base, coord)
      b.fw.atomic(base, coord)
      code = assemble_rv32(b.insts)[0]
      roles = (ret, code) if niu else (code, ret)
      prog = Program.pack((*roles, ret, ret, ret), active=1, flags=abi.PROG_DMA_ONLY, scratch=(base + 64,))
      g = Queue()
      g.exec(card, prog)
      g.compile().run(wait=True)
      assert card.read32(local, base + 16) == 10
      assert card.read32(peer, base) == 13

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

  def store_last(nbytes):
    b = RV32Builder()
    b.st(b.ld(S0, 0), b.ld(S0, nbytes - 4), 0)
    b.emit(RInst("fence"))
    return Program.pack((assemble_rv32(b.insts)[0], ret, ret, ret, ret), active=nw,
                        flags=abi.PROG_DMA_ONLY, scratch=(base + 64,) * nw)
  noop = Program.pack((ret,) * 5, active=1, flags=abi.PROG_DMA_ONLY)
  g = Queue()
  for _ in range(255): g.exec(card, noop)
  for i, nbytes in enumerate((128, abi.ARG_BYTES)):
    args = struct.pack("<I", base + 4 * i).ljust(nbytes - 4, b"\0") + struct.pack("<I", 111 + i)
    g.exec(card, store_last(nbytes), args)
  g.compile().run(wait=True)
  for w in (card.workers[0], card.workers[-1]):
    assert (card.read32(w, base), card.read32(w, base + 4)) == (111, 112)


# ---- Offline codegen checks ----

def test_l1_copy_and_channels_codegen():
  @bh.kernel(cores=140)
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


def test_mcast_root_copy_paths_codegen():
  @bh.kernel(cores=10)
  def l1_mc(g, x): return x.mcast(to=g.core.col)
  big = l1_mc.lower(bh.Buffer((4, 16, 16), dtypes.f32, l1=True)).assembly[NCRISC]
  assert any(i.op == "call" and i.imm == abi.FW_SEND for i in big)
  small = l1_mc.lower(bh.Buffer((1, 16), dtypes.f32, l1=True)).assembly[NCRISC]
  assert any(i.op == "lw" for i in small) and not any(i.op == "call" and i.imm == abi.FW_SEND for i in small)


def test_noc_variants_codegen():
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


def test_dual_noc_ring_codegen():
  @bh.kernel(cores=10)
  def dual_ring(g, x):
    w = g.l1(x, shared=True)
    w[...] = x
    g.barrier(g.core.col)
    for _ in g.loop(16):
      w.remote_read((0, (g.core.y + 1) % 10))
      x.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))
    return w.remote_read((0, (g.core.y + 1) % 10)), x.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))
  p = dual_ring.lower(bh.Buffer((4, 16, 16), dtypes.f32, l1=True))
  assert any(i.op == "call" and i.imm == abi.FW_DMA for i in p.assembly[BRISC])
  assert any(i.op == "call" and i.imm == abi.FW_SEND for i in p.assembly[NCRISC])
