"""End-to-end tests for the tinybh traced DSL, single-stream compiler, Graph replay, and Blackhole silicon."""
import os
import struct
import unittest
import numpy as np
import tinybh as bh
from tinybh import Axis, BufVar, DRAM, DstMode, Kernel, Rect, Space, SrcReg, U32, Variable, WaitMode, dtypes, fw
from tinybh.compiler import compile as compile_kernel, dump_split, ir, isa, sfpu_lat, split_kernel


def _extract_sfpu_words(code: bytes) -> list[int]:
  words = struct.unpack(f"<{len(code) // 4}I", code)
  out = []
  for w in words:
    dec = isa.decode(isa.outline(w))
    if dec is not None and dec.name.startswith("SFP"): out.append(int(dec))
  return out


def to_bf16(x: np.ndarray) -> np.ndarray: return (x.view(np.uint32) >> 16).astype(np.uint16)
def from_bf16(u: np.ndarray) -> np.ndarray: return (u.astype(np.uint32) << 16).view(np.float32)


def silu(x):
  return x * bh.rcp(1.0 + bh.exp(-x))


class TestCompiler(unittest.TestCase):
  def test_add_f32_traced_dsl_5_cores(self):
    def add_f32(a: DRAM, b: DRAM, out: DRAM):
      la, lb, lo = bh.l1(4096, depth=2), bh.l1(4096, depth=2), bh.l1(4096, depth=2)
      with bh.dst_scope(DstMode.DOUBLE):
        with bh.loop(0, 4) as t:
          off = (bh.core.id * 4 + t) * 4096
          bh.dma_read(la, a, 4096, ext_off=off)
          bh.dma_read(lb, b, 4096, ext_off=off)
          dx = bh.load(la, dtypes.fp32, faces=8)
          dy = bh.load(lb, dtypes.fp32, faces=8)
          bh.store(lo, dx + dy, dtypes.fp32)
          bh.dma_write(out, lo, 4096, ext_off=off)

    k = bh.trace(add_f32, grid=(80,))
    sp = split_kernel(k)
    self.assertTrue(sp.layout.double_dst)
    # Functional `dx + dy` reuses dx's 8 Dst faces -> only 16 faces total!
    self.assertLessEqual(max(sp.layout.dst_base[d.name] + d.faces for d in k.dst_bufs), 16)
    images = compile_kernel(k)
    self.assertEqual(set(images.keys()), set(ir.ROLES))
    blob, key = fw.pack_kernel(images, ctrl_bytes=sp.layout.ctrl_bytes)
    self.assertGreater(len(blob), fw.PROG_HDR_BYTES)
    self.assertNotEqual(key, 0)
    sfpu_w = _extract_sfpu_words(images["trisc1"])
    self.assertEqual(sfpu_lat.sfpu_hazards(sfpu_w), [])
    # SFPLOADMACRO still folds functional `dx + dy`!
    self.assertTrue(any(w >> 24 == isa.TensixOp.SFPLOADMACRO for w in sfpu_w))

  def test_matmul_bias_silu_end_to_end(self):
    def matmul_silu(a: DRAM, w: DRAM, bias: DRAM, out: DRAM):
      la, lw, lb, lo = bh.l1(1024, depth=2), bh.l1(1088, depth=2), bh.l1(128), bh.l1(4096)
      acc = bh.zeros(16)
      bh.dma_read(lb, bias, 128)
      with bh.loop(0, 8) as kk:
        bh.dma_read(la, a, 1024, ext_off=kk * 1024)
        bh.dma_read(lw, w, 1088, ext_off=kk * 1088)
        bh.mvmul(acc, bm=4, bn=4, b=(la, 0, dtypes.bf16), a=(lw, 0, dtypes.bfp8), fid=2)
      db = bh.bcast(bh.load(lb, dtypes.bf16, faces=4), Axis.ROW)
      _ = db
      bh.store(lo, silu(acc), dtypes.bf16, acc=True)
      bh.dma_write(out, lo, 4096)

    k = bh.trace(matmul_silu, grid=(14, 8))
    sp = split_kernel(k)
    txt = dump_split(sp)
    self.assertIn("SrcReg.A", txt)
    self.assertIn("StallOp(stall='sfpu', wait='math')", txt)
    images = compile_kernel(k)
    self.assertEqual(set(images.keys()), set(ir.ROLES))
    blob, _ = fw.pack_kernel(images, ctrl_bytes=sp.layout.ctrl_bytes)
    self.assertLess(len(blob), fw.CODE_SLOT_BYTES)
    self.assertEqual(sfpu_lat.sfpu_hazards(_extract_sfpu_words(images["trisc1"])), [])

  def test_rmsnorm_functional_dst_reuse(self):
    def rmsnorm(x: DRAM, g: DRAM, y: DRAM, *, width: int, eps: float = 1e-6):
      lx, lg, ly = bh.l1(2048, depth=2), bh.l1(2048, depth=2), bh.l1(2048, depth=2)
      bh.dma_read(lx, x, 2048)
      bh.dma_read(lg, g, 2048)
      dx = bh.load(lx, dtypes.bf16, faces=8)
      dg = bh.load(lg, dtypes.bf16, faces=8)
      inv_rms = bh.rsqrt(bh.sum(dx * dx, Axis.COL) * (1.0 / width) + eps)
      bh.store(ly, dx * inv_rms * dg, dtypes.bf16)
      bh.dma_write(y, ly, 2048)

    k = bh.trace(rmsnorm, grid=(14, 8), width=1024)
    sp = split_kernel(k)
    # 7 functional intermediate DstBufs pack into just 24 faces (same as manual allocation!)
    peak_faces = max(sp.layout.dst_base[d.name] + d.faces for d in k.dst_bufs)
    self.assertLessEqual(peak_faces, 24)
    images = compile_kernel(k)
    self.assertEqual(set(images.keys()), set(ir.ROLES))
    fw.pack_kernel(images, ctrl_bytes=sp.layout.ctrl_bytes)
    self.assertEqual(sfpu_lat.sfpu_hazards(_extract_sfpu_words(images["trisc1"])), [])

  def test_summa_mcast_vc4_and_vc1_credits(self):
    def summa_mcast(a: DRAM, w: DRAM, out: DRAM):
      abuf, wbuf, lout = bh.l1(4096, grid=True), bh.l1(4352, grid=True), bh.l1(4096)
      sf_a, sf_w, sf_cred = bh.sflag(grid=True), bh.sflag(grid=True), bh.sflag(grid=True)
      acc = bh.zeros(16)
      with bh.loop(0, 4) as s:
        seq = s + 1
        with bh.if_(bh.core.x.eq(s % 14)):
          bh.dma_read(abuf, a, 4096, ext_off=s * 4096)
          bh.dma_mcast(abuf, abuf, Rect(0, bh.core.y, 13, bh.core.y), 4096, sf_a, seq, noc=0)
        with bh.if_(bh.core.y.eq(s % 8)):
          bh.dma_read(wbuf, w, 4352, ext_off=s * 4352)
          bh.dma_mcast(wbuf, wbuf, Rect(bh.core.x, 0, bh.core.x, 7), 4352, sf_w, seq, noc=1)
        bh.wait(sf_a, seq, mode=WaitMode.EQ)
        bh.wait(sf_w, seq, mode=WaitMode.EQ)
        bh.mvmul(acc, bm=4, bn=4, b=(abuf, 0, dtypes.bf16), a=(wbuf, 0, dtypes.bfp8), fid=2)
        bh.sync_add(sf_cred, 1, remote=(0, bh.core.y))
      bh.store(lout, acc, dtypes.bf16)
      bh.dma_write(out, lout, 4096)

    k = bh.trace(summa_mcast, grid=(14, 8))
    images = compile_kernel(k)
    self.assertEqual(set(images.keys()), set(ir.ROLES))
    blob, _ = fw.pack_kernel(images)
    self.assertLess(len(blob), fw.CODE_SLOT_BYTES)

  def test_static_checks(self):
    k = Kernel("bad_xpose")
    la = k.l1(1024)
    with self.assertRaises(ValueError): k.ld(SrcReg.B, la, fmt=dtypes.bf16, n=4, xpose=True)
    k2 = Kernel("bad_dst"); k2.dst(65)
    with self.assertRaises(ValueError): split_kernel(k2)
    k3 = Kernel("bad_mcast"); a = k3.l1(1024, grid=False); sf = k3.sflag(grid=False)
    k3.dma_mcast(a, a, Rect(0, 0, 3, 0), 1024, sf, 1)
    with self.assertRaises(ValueError): split_kernel(k3)

  def test_multicast_bounds(self):
    for size, offset, idx in ((0, 0, 0), (fw.NOC_MAX_BURST + 1, 0, 0), (64, fw.NOC_MAX_BURST, 0), (64, 0, 1)):
      k = Kernel("bad_multicast")
      buf, flag = k.l1(fw.NOC_MAX_BURST, grid=True), k.sflag(grid=True)
      k.dma_mcast(buf, buf, Rect(0, 0, 2, 0), size, flag, 1, dst_off=offset, idx=idx)
      k.wait(flag, 1, role="brisc")
      with self.assertRaises(ValueError): split_kernel(k)
    # Missing BRISC drain wait on multicast flag is rejected statically
    k_undrained = Kernel("undrained_mcast")
    buf, flag = k_undrained.l1(64, grid=True), k_undrained.sflag(grid=True)
    k_undrained.dma_mcast(buf, buf, Rect(0, 0, 2, 0), 64, flag, 1)
    with self.assertRaises(ValueError): split_kernel(k_undrained)
    # Reserved TIDs (< 4) rejected on async dma_read
    k_bad_tid = Kernel("bad_tid")
    p = k_bad_tid.param("x", Space.DRAM, dtypes.fp32)
    b = k_bad_tid.l1(64, grid=True)
    k_bad_tid.dma_rd(b, p, 64, tid=3)
    with self.assertRaises(ValueError): split_kernel(k_bad_tid)
    # Inverted mcast rect rejected statically
    k_inv = Kernel("inv_mcast")
    buf, flag = k_inv.l1(64, grid=True), k_inv.sflag(grid=True)
    k_inv.dma_mcast(buf, buf, Rect(3, 0, 1, 0), 64, flag, 1)
    k_inv.wait(flag, 1, role="brisc")
    with self.assertRaises(ValueError): split_kernel(k_inv)
    # NoC1 multicast drained on NCRISC is accepted statically
    k_n1 = Kernel("noc1_mcast")
    buf, flag = k_n1.l1(64, grid=True), k_n1.sflag(grid=True)
    k_n1.dma_mcast(buf, buf, Rect(0, 0, 7, 1), 64, flag, 1, noc=1)
    k_n1.wait(flag, 1, role="ncrisc")
    self.assertIn("ncrisc", compile_kernel(k_n1))
    # Imbalanced SrcReg keep_a=True (leaked SrcA bank) is rejected statically
    def bad_keep_a(x: DRAM[dtypes.bf16], w: DRAM[dtypes.bf16], out: DRAM[dtypes.fp32]):
      lx, lw, lo = bh.l1(2048), bh.l1(2048), bh.l1(4096)
      bh.dma_read(lx, x, 2048); bh.dma_read(lw, w, 2048)
      acc = bh.zeros(8)
      bh.mvmul_tile(acc, b=(lx, 0, dtypes.bf16), a=(lw, 0, dtypes.bf16), keep_a=True)
      bh.store(lo, acc, dtypes.fp32); bh.dma_write(out, lo, 4096)
    with self.assertRaises(ValueError): split_kernel(bh.trace(bad_keep_a, grid=(1,)))

  def test_multi_consumer_cb_dma_batch_and_packer_hoist(self):
    def multi_cons(a: DRAM, b: DRAM, out_mid: DRAM, out_fin: DRAM):
      la, lb = bh.l1(4096, depth=2), bh.l1(4096, depth=2)
      lmid, lfin = bh.l1(4096, depth=2), bh.l1(4096, depth=2)
      with bh.loop(0, 4) as t:
        with bh.dma_batch():
          bh.dma_read(la, a, 4096, ext_off=t * 4096)
          bh.dma_read(lb, b, 4096, ext_off=t * 4096)
        bh.store(lmid, bh.load(la, dtypes.fp32, faces=8) + bh.load(lb, dtypes.fp32, faces=8), dtypes.fp32)
        bh.dma_write(out_mid, lmid, 4096, ext_off=t * 4096, noc=0)
        bh.store(lfin, bh.load(lmid, dtypes.fp32, faces=8) * 3.0, dtypes.fp32)
        bh.dma_write(out_fin, lfin, 4096, ext_off=t * 4096, noc=1)

    k = bh.trace(multi_cons, grid=(1,))
    sp = split_kernel(k)
    self.assertEqual(sp.layout.cb_cons_roles["l1_2"], ("brisc", "trisc0"))
    self.assertEqual(sp.layout.cb_cons_offsets("l1_2"), (16, 32))
    self.assertEqual(sp.layout.cb_cons_offset("l1_2", "brisc"), 16)
    self.assertEqual(sp.layout.cb_cons_offset("l1_2", "trisc0"), 32)
    imgs = compile_kernel(k)
    self.assertEqual(set(imgs.keys()), set(ir.ROLES))
    # Packer config hoisted outside the loop -> compact TRISC2 binary
    self.assertLess(len(imgs["trisc2"]), 768)

  def test_scalar_rv32_compile_and_pack(self):
    def scalar_sum(n: U32):
      out = bh.l1(64, at=bh.Device.kernel_data_base + 0x4000)
      with bh.loop(0, n) as i:
        v = bh.sld(out, 0)
        with bh.if_(i.lt(10)):
          bh.sst(out, 0, v + i + bh.core.id)

    k = bh.trace(scalar_sum, grid=(1,))
    self.assertEqual(k.params[0].space, Space.ARG)
    images = compile_kernel(k)
    self.assertEqual(set(images.keys()), {"brisc"})
    blob, key = fw.pack_kernel(images)
    self.assertGreater(len(blob), fw.PROG_HDR_BYTES)
    self.assertNotEqual(key, 0)


@unittest.skipUnless(os.environ.get("BH_HW") == "1", "set BH_HW=1 to run on Blackhole silicon")
class TestCompilerHardware(unittest.TestCase):
  def test_full_fidelity_elementwise_bf16_product(self):
    def multiply(a: DRAM, b: DRAM, out: DRAM):
      x, y, z = bh.l1(2048), bh.l1(2048), bh.l1(4096)
      bh.dma_read(x, a, 2048)
      bh.dma_read(y, b, 2048)
      bh.store(z, bh.mul_bf16_tiles(x, y), dtypes.fp32)
      bh.dma_write(out, z, 4096)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    self.addCleanup(dev.close)
    rng = np.random.default_rng(712)
    a, b = (to_bf16(rng.normal(size=1024).astype(np.float32)) for _ in range(2))
    out = dev.empty(1024, dtypes.fp32)
    dev.compile(multiply, grid=(1,))(dev.array(a, dtypes.bf16), dev.array(b, dtypes.bf16), out).wait(5)
    np.testing.assert_array_equal(out.numpy(), from_bf16(a) * from_bf16(b))

  def test_live_rows_match_full_tile(self):
    def project(a: DRAM, b: DRAM, out: DRAM, col: U32, *, transposed: bool):
      la, lb, y = bh.l1(2048), bh.l1(2048), bh.l1(4096)
      bh.dma_read(la, a, 2048)
      bh.dma_read(lb, b, 2048)
      acc = bh.zeros(8)
      bh.mvmul_tile(acc, a=(la, 0, dtypes.bf16), b=(lb, 0, dtypes.bf16), fid=4, xpose_a=transposed)
      v = bh.sigmoid(acc) * bh.col_bcast(acc, col)
      bh.col_mask(v, bh.Cmp.GE, col, 0.0)
      bh.store(y, v + bh.tile_sum(v), dtypes.fp32)
      bh.dma_write(out, y, 4096)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    self.addCleanup(dev.close)
    rng = np.random.default_rng(19)
    a, b = [dev.array(to_bf16(rng.normal(size=1024).astype(np.float32)), dtypes.bf16) for _ in range(2)]
    out = dev.empty(1024, dtypes.fp32)
    for transposed in (False, True):
      for rows in (32, 16, 8, 4):
        dev.compile(project, grid=(1,), tile_rows=rows, transposed=transposed)(a, b, out, 23).wait(5)
        tile = out.numpy().reshape(2, 2, 16, 16).transpose(0, 2, 1, 3).reshape(32, 32)
        if rows == 32: reference = tile.copy()
        else: np.testing.assert_array_equal(tile[:rows], reference[:rows])

  def test_hw_scalar_core_id_and_loop(self):
    def hw_scalar(n: U32):
      out = bh.l1(64, at=bh.Device.kernel_data_base + 0x4000)
      acc = bh.var(0)
      with bh.loop(0, n) as i:
        acc.set(acc + i)
      bh.sst(out, 0, acc)
      bh.sst(out, 4, bh.core.id)
      bh.sst(out, 8, bh.core.x * 100 + bh.core.y)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(hw_scalar, grid=(4,))
      kern(n=10).wait(5)
      for idx, c in enumerate(dev.workers[:4]):
        s, cid, xy = struct.unpack("<3I", dev.read_l1(c, bh.Device.kernel_data_base + 0x4000, 12))
        self.assertEqual(s, 45)
        self.assertEqual(cid, idx)
        self.assertEqual(xy, (idx // 10) * 100 + (idx % 10))
    finally: dev.close()

  def test_hw_multiphase_cb_and_trisc2_to_trisc0(self):
    """Multi-tile DmaRd -> multi-offset Load, TRISC2 Store -> TRISC0 Load, and TRISC2 Store -> BRISC SLd with zero sflags."""
    def multiphase(x: DRAM, out: DRAM):
      lx = bh.l1(2 * 4096)
      lmid = bh.l1(4096)
      lo = bh.l1(4096)
      bh.dma_read(lx, x, 2 * 4096)
      a = bh.load(lx, dtypes.fp32, faces=8, off=0)
      b = bh.load(lx, dtypes.fp32, faces=8, off=4096)
      bh.store(lmid, a + b, dtypes.fp32)
      c = bh.load(lmid, dtypes.fp32, faces=8)
      bh.store(lo, c * 2.0, dtypes.fp32)
      bh.dma_write(out, lo, 4096, noc=0)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(multiphase, grid=(1,))
      x_np = np.arange(2048, dtype=np.float32) * 0.25 - 1.0
      bx, bo = dev.array(x_np), dev.zeros(1024, dtypes.fp32)
      kern(x=bx, out=bo).wait(5)
      np.testing.assert_allclose(bo.numpy(), (x_np[:1024] + x_np[1024:]) * 2.0, rtol=1e-5, atol=1e-5)
    finally: dev.close()

  def test_hw_all_reduce_sum_8x9_grid(self):
    """2D tree all_reduce_sum across 8x9=72 workers (crossing x=6/7 DRAM cols, multi-chunk broadcast)."""
    gx, gy, ntiles = 8, 9, 6
    def allred(x: DRAM, out: DRAM):
      c = bh.core.x * gy + bh.core.y
      lx = bh.l1(ntiles * 4096)
      acc = bh.l1(ntiles * 4096, grid=True)
      lo = bh.l1(4096, depth=2)
      bh.dma_read(lx, x, ntiles * 4096, ext_off=c * ntiles * 4096)
      for t in range(ntiles):
        bh.store(acc, bh.load(lx, dtypes.fp32, faces=8, off=t * 4096), dtypes.fp32, off=t * 4096)
      bh.all_reduce_sum(acc, ntiles, gx=gx, gy=gy)
      with bh.if_(c.eq(0) | c.eq(gx * gy - 1)):
        for t in range(ntiles):
          bh.store(lo, bh.load(acc, dtypes.fp32, faces=8, off=t * 4096), dtypes.fp32)
          bh.dma_write(out, lo, 4096, ext_off=((c.ne(0)) * ntiles + t) * 4096)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(allred, grid=(gx, gy))
      rng = np.random.default_rng(19)
      x_np = rng.uniform(-1.0, 1.0, (gx * gy, ntiles, 1024)).astype(np.float32)
      bx, bo = dev.array(x_np), dev.zeros((2, ntiles, 1024), dtypes.fp32)
      kern(x=bx, out=bo).wait(5)
      want = x_np.sum(axis=0)
      got = bo.numpy()
      np.testing.assert_allclose(got[0], want, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(got[1], want, rtol=1e-4, atol=1e-4)
    finally: dev.close()

  def test_hw_add_f32_graph_replay_and_profile(self):
    """Tests traced DSL, worker auto-zero across replays (zero host ctrl writes!), Graph Var/BufVar patching, and PKT_TIMESTAMP profiling."""
    def add_f32(a: DRAM, b: DRAM, out: DRAM, n_tiles: U32):
      la, lb, lo = bh.l1(4096, depth=2), bh.l1(4096, depth=2), bh.l1(4096, depth=2)
      with bh.loop(0, n_tiles) as t:
        off = t * 4096
        bh.dma_read(la, a, 4096, ext_off=off)
        bh.dma_read(lb, b, 4096, ext_off=off)
        dx = bh.load(la, dtypes.fp32, faces=8)
        dy = bh.load(lb, dtypes.fp32, faces=8)
        bh.store(lo, dx + dy, dtypes.fp32)
        bh.dma_write(out, lo, 4096, ext_off=off)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(add_f32, grid=(1,))
      a_np = np.arange(2048, dtype=np.float32) * 0.25 + 1.0
      b_np = np.arange(2048, dtype=np.float32) * 0.5 - 3.0
      ba, bb = dev.array(a_np), dev.array(b_np)
      bo0, bo1 = dev.zeros(2048, dtypes.fp32), dev.zeros(2048, dtypes.fp32)

      # Eager replay twice without any host data={...} ctrl zeroing!
      kern(a=ba, b=bb, out=bo0, n_tiles=2).wait(5)
      np.testing.assert_allclose(bo0.numpy(), a_np + b_np, rtol=1e-5, atol=1e-5)

      # Graph replay with BufVar + Variable + profile=True
      out_v = BufVar("out", dtypes.fp32)
      nt = Variable("n_tiles", 1, 4)
      with dev.graph(profile=True) as g:
        kern(a=ba, b=bb, out=out_v, n_tiles=nt)

      g(out=bo1, n_tiles=2).wait(5)
      np.testing.assert_allclose(bo1.numpy(), a_np + b_np, rtol=1e-5, atol=1e-5)
      evs = g.timings()
      self.assertEqual(len(evs), 1)
      self.assertGreater(evs[0].us, 0.0)
      self.assertIn("add_f32", g.profile_summary())
    finally: dev.close()

  def test_hw_silu_multicore_with_eager_profiler(self):
    def hw_silu(x: DRAM, out: DRAM):
      lx, lo = bh.l1(4096, depth=2), bh.l1(4096, depth=2)
      off = bh.core.id * 4096
      bh.dma_read(lx, x, 4096, ext_off=off)
      dx = bh.load(lx, dtypes.fp32, faces=8)
      bh.store(lo, silu(dx), dtypes.fp32)
      bh.dma_write(out, lo, 4096, ext_off=off)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(hw_silu, grid=(8,))
      x_np = np.linspace(-4.0, 4.0, 8 * 1024, dtype=np.float32)
      bx, bo = dev.array(x_np), dev.zeros(x_np.shape, dtypes.fp32)
      with dev.profile() as prof:
        kern(x=bx, out=bo)
      evs = prof.events()
      self.assertEqual(len(evs), 1)
      self.assertGreater(evs[0].us, 0.0)
      exp = x_np / (1.0 + np.exp(-x_np))
      np.testing.assert_allclose(bo.numpy(), exp, rtol=2e-3, atol=2e-3)
    finally: dev.close()

  def test_hw_matmul_bf16(self):
    def hw_matmul(b: DRAM, a: DRAM, out: DRAM):
      lb, la, lo = bh.l1(1024), bh.l1(512), bh.l1(2048)
      acc = bh.zeros(4)
      bh.dma_read(lb, b, 1024)
      bh.dma_read(la, a, 512)
      bh.mvmul(acc, bm=4, bn=1, b=(lb, 0, dtypes.bf16), a=(la, 0, dtypes.bf16), fid=4)
      bh.store(lo, acc, dtypes.fp32)
      bh.dma_write(out, lo, 2048)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(hw_matmul, grid=(1,))
      rng = np.random.default_rng(0)
      b_u16 = to_bf16(rng.uniform(-1.0, 1.0, (32, 16)).astype(np.float32))
      a_u16 = to_bf16(rng.uniform(-1.0, 1.0, (16, 16)).astype(np.float32))
      bb, ba = dev.array(b_u16, dtypes.bf16), dev.array(a_u16, dtypes.bf16)
      bo = dev.zeros((32, 16), dtypes.fp32)
      kern(b=bb, a=ba, out=bo).wait(5)
      ref = from_bf16(b_u16) @ from_bf16(a_u16)
      np.testing.assert_allclose(bo.numpy(), ref, rtol=2e-2, atol=2e-2)
    finally: dev.close()

  def test_hw_matmul_bfp8_and_l1_acc(self):
    def quant_bfp8_face(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
      assert w_f32.shape == (16, 16)
      exps = np.zeros(16, dtype=np.uint8)
      codes = np.zeros((16, 16), dtype=np.uint8)
      deq = np.zeros((16, 16), dtype=np.float32)
      for r in range(16):
        m = float(np.max(np.abs(w_f32[r])))
        if m == 0.0: continue
        e = int(np.floor(np.log2(m))) + 127
        exps[r] = e
        scale = np.float32(2.0 ** (e - 127 - 6))
        mag = np.clip(np.round(np.abs(w_f32[r]) / scale), 0, 127).astype(np.uint8)
        sgn = np.where((w_f32[r] < 0) & (mag > 0), np.uint8(0x80), np.uint8(0))
        codes[r] = sgn | mag
        deq[r] = np.where(w_f32[r] < 0, -1.0, 1.0) * mag.astype(np.float32) * scale
      return np.concatenate([exps, codes.ravel()]), deq

    def hw_matmul_bfp8(b0: DRAM, w0: DRAM, b1: DRAM, w1: DRAM, out: DRAM):
      lb, lw, lo = bh.l1(1024), bh.l1(320), bh.l1(2048)
      acc = bh.dst(4)
      bh.zero(acc)
      bh.dma_read(lb, b0, 1024); bh.dma_read(lw, w0, 272)
      bh.mvmul(acc, bm=4, bn=1, b=(lb, 0, dtypes.bf16), a=(lw, 0, dtypes.bfp8))
      bh.store(lo, acc, dtypes.fp32, acc=False)
      bh.zero(acc)
      bh.dma_read(lb, b1, 1024); bh.dma_read(lw, w1, 272)
      bh.mvmul(acc, bm=4, bn=1, b=(lb, 0, dtypes.bf16), a=(lw, 0, dtypes.bfp8))
      bh.store(lo, acc, dtypes.fp32, acc=True)
      bh.dma_write(out, lo, 2048)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(hw_matmul_bfp8, grid=(1,))
      rng = np.random.default_rng(7)
      b0_u16, b1_u16 = to_bf16(rng.uniform(-1, 1, (32, 16)).astype(np.float32)), to_bf16(rng.uniform(-1, 1, (32, 16)).astype(np.float32))
      w0_raw, w0_deq = quant_bfp8_face(rng.uniform(-1, 1, (16, 16)).astype(np.float32))
      w1_raw, w1_deq = quant_bfp8_face(rng.uniform(-1, 1, (16, 16)).astype(np.float32))
      w0_pad, w1_pad = np.zeros(320, dtype=np.uint8), np.zeros(320, dtype=np.uint8)
      w0_pad[:272], w1_pad[:272] = w0_raw, w1_raw
      bb0, bw0 = dev.array(b0_u16, dtypes.bf16), dev.array(w0_pad, dtypes.u8)
      bb1, bw1 = dev.array(b1_u16, dtypes.bf16), dev.array(w1_pad, dtypes.u8)
      bo = dev.zeros((32, 16), dtypes.fp32)
      kern(b0=bb0, w0=bw0, b1=bb1, w1=bw1, out=bo).wait(5)
      ref = from_bf16(b0_u16) @ w0_deq + from_bf16(b1_u16) @ w1_deq
      np.testing.assert_allclose(bo.numpy(), ref, rtol=3e-2, atol=3e-2)
    finally: dev.close()

  def test_hw_mcast_vc4_and_vc1_credits(self):
    def hw_mcast(a: DRAM, out: DRAM):
      abuf, lo, done = bh.l1(4096, grid=True), bh.l1(4096), bh.l1(64)
      sf_arr, sf_cred = bh.sflag(grid=True), bh.sflag(grid=True, name="sf_cred")
      with bh.if_(bh.core.x.eq(0)):
        bh.dma_read(abuf, a, 4096)
        bh.dma_mcast(abuf, abuf, Rect(0, 0, 3, 0), 4096, sf_arr, 1, noc=0, include_self=True)
      bh.wait(sf_arr, 1, mode=WaitMode.EQ)
      dx = bh.load(abuf, dtypes.fp32, faces=8)
      bh.store(lo, dx * 2.0, dtypes.fp32)
      bh.dma_write(out, lo, 4096, ext_off=bh.core.x * 4096)
      bh.sync_add(sf_cred, 1, remote=(0, 0))
      with bh.if_(bh.core.x.eq(0)):
        bh.wait(sf_cred, 4, mode=WaitMode.GE)
        bh.sst(done, 0, 1)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      row_cores = [dev.workers[x * 10] for x in range(4)]
      kern = dev.compile(hw_mcast, cores=row_cores)
      a_np = np.arange(1024, dtype=np.float32) * 0.5 + 1.0
      ba, bo = dev.array(a_np), dev.zeros(4 * 1024, dtypes.fp32)
      # Run twice back-to-back to verify worker auto-zero resets sf_arr & sf_cred cleanly between launches!
      kern(a=ba, out=bo).wait(5)
      kern(a=ba, out=bo).wait(5)
      got = bo.numpy().reshape(4, 1024)
      for x in range(4):
        np.testing.assert_allclose(got[x], a_np * 2.0, rtol=1e-5, atol=1e-5)
      # Worker firmware zeroes the control window (CBs + sflags) after every kernel, so the second launch started clean
      # (it would have hung or passed early otherwise) and nothing is left behind.
      cred = struct.unpack("<I", dev.read_l1(row_cores[0], kern.layout.sf_addr["sf_cred"], 4))[0]
      self.assertEqual(cred, 0)
    finally: dev.close()

  def test_hw_matmul_tile32_bf16_bfp4_and_xpose(self):
    """32x32 tile matmul: BF16@BF16, BF16@BF16^T (Q@K^T), and BF16@BFP4_B (fid=1 auto)."""
    def tilize32(x: np.ndarray) -> np.ndarray:
      return x.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3).reshape(1024)
    def untilize32(t: np.ndarray) -> np.ndarray:
      return t.reshape(2, 2, 16, 16).transpose(0, 2, 1, 3).reshape(32, 32)
    def quant_bfp4_tile(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
      # Pack [32, 32] into Blackhole BFP4_B tile: 64B shared exponents (4 faces x 16 rows) + 512B nibbles = 576B.
      # val = sign * mag * 2^(exp - 127 - 2), mag in 0..7, sign bit = bit 3 (0x8), low nibble = even col.
      faces = w_f32.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3).reshape(4, 16, 16)
      exps = np.zeros((4, 16), dtype=np.uint8)
      codes = np.zeros((4, 16, 16), dtype=np.uint8)
      deq = np.zeros((4, 16, 16), dtype=np.float32)
      for f in range(4):
        for r in range(16):
          m = float(np.max(np.abs(faces[f, r])))
          if m == 0.0: continue
          e = int(np.floor(np.log2(m))) + 127
          exps[f, r] = e
          scale = np.float32(2.0 ** (e - 127 - 2))
          mag = np.clip(np.round(np.abs(faces[f, r]) / scale), 0, 7).astype(np.uint8)
          sgn = np.where((faces[f, r] < 0) & (mag > 0), np.uint8(0x8), np.uint8(0))
          codes[f, r] = sgn | mag
          deq[f, r] = np.where(faces[f, r] < 0, -1.0, 1.0) * mag.astype(np.float32) * scale
      packed = (codes[..., 0::2] & 0xF) | ((codes[..., 1::2] & 0xF) << 4)
      raw = np.concatenate([exps.ravel(), packed.ravel()])
      return raw, deq.reshape(2, 2, 16, 16).transpose(0, 2, 1, 3).reshape(32, 32)

    def hw_mm32(a: DRAM, b: DRAM, w4: DRAM, out_nn: DRAM, out_nt: DRAM, out_4: DRAM):
      la, lb, lw, lo = bh.l1(2048), bh.l1(2048), bh.l1(640), bh.l1(4096)
      # BF16 @ BF16
      acc = bh.zeros(8)
      bh.dma_read(lb, a, 2048); bh.dma_read(la, b, 2048)
      bh.mvmul_tile(acc, b=(lb, 0, dtypes.bf16), a=(la, 0, dtypes.bf16), fid=4)
      bh.store(lo, acc, dtypes.fp32); bh.dma_write(out_nn, lo, 4096)
      # BF16 @ BF16^T
      acc2 = bh.zeros(8)
      bh.dma_read(lb, a, 2048); bh.dma_read(la, b, 2048)
      bh.mvmul_tile(acc2, b=(lb, 0, dtypes.bf16), a=(la, 0, dtypes.bf16), fid=4, xpose_a=True)
      bh.store(lo, acc2, dtypes.fp32); bh.dma_write(out_nt, lo, 4096)
      # BF16 @ BFP4_B (auto fid=1)
      acc3 = bh.zeros(8)
      bh.dma_read(lb, a, 2048); bh.dma_read(lw, w4, 576)
      bh.mvmul_tile(acc3, b=(lb, 0, dtypes.bf16), a=(lw, 0, dtypes.bfp4))
      bh.store(lo, acc3, dtypes.fp32); bh.dma_write(out_4, lo, 4096)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(hw_mm32, grid=(1,))
      rng = np.random.default_rng(11)
      a_u16 = to_bf16(rng.uniform(-1, 1, (32, 32)).astype(np.float32))
      b_u16 = to_bf16(rng.uniform(-1, 1, (32, 32)).astype(np.float32))
      w4_raw, w4_deq = quant_bfp4_tile(rng.uniform(-1, 1, (32, 32)).astype(np.float32))
      w4_pad = np.zeros(640, dtype=np.uint8); w4_pad[:576] = w4_raw
      ba, bb, bw4 = dev.array(tilize32(a_u16), dtypes.bf16), dev.array(tilize32(b_u16), dtypes.bf16), dev.array(w4_pad, dtypes.u8)
      o_nn, o_nt, o_4 = dev.zeros(1024, dtypes.fp32), dev.zeros(1024, dtypes.fp32), dev.zeros(1024, dtypes.fp32)
      kern(a=ba, b=bb, w4=bw4, out_nn=o_nn, out_nt=o_nt, out_4=o_4).wait(5)
      af, bf = from_bf16(a_u16), from_bf16(b_u16)
      np.testing.assert_allclose(untilize32(o_nn.numpy()), af @ bf, rtol=2e-2, atol=2e-2)
      np.testing.assert_allclose(untilize32(o_nt.numpy()), af @ bf.T, rtol=2e-2, atol=2e-2)
      np.testing.assert_allclose(untilize32(o_4.numpy()), af @ w4_deq, rtol=5e-2, atol=5e-2)
    finally: dev.close()

  def test_hw_relative_shift(self):
    def skew(cur: DRAM, prev: DRAM, out: DRAM):
      a, b, c = (bh.l1(4096) for _ in range(3))
      bh.dma_read(a, cur, 4096)
      bh.dma_read(b, prev, 4096)
      bh.store(c, bh.relative_shift(bh.load(a, dtypes.fp32, faces=8), bh.load(b, dtypes.fp32, faces=8)), dtypes.fp32)
      bh.dma_write(out, c, 4096)

    def pack(x): return x.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3).reshape(1024)
    rows, cols = np.indices((32, 32))
    cur = (32 * rows + cols + 1).astype(np.float32)
    prev = -cur
    expected = np.where(cols <= rows, cur[rows, (cols - rows) % 32], prev[rows, (cols - rows) % 32])
    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      out = dev.zeros(1024, dtypes.fp32)
      dev.compile(skew, grid=(1,))(cur=dev.array(pack(cur)), prev=dev.array(pack(prev)), out=out).wait(5)
      np.testing.assert_array_equal(out.numpy(), pack(expected))
    finally: dev.close()

  def test_hw_tile_reduce_sval_mask_and_activations(self):
    """32x32 tile_sum, tile_max, face_sum, runtime SVal broadcast, causal & non-causal col_mask, sigmoid/tanh."""
    def tilize32(x: np.ndarray) -> np.ndarray:
      return x.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3).reshape(1024)
    def untilize32(t: np.ndarray) -> np.ndarray:
      return t.reshape(2, 2, 16, 16).transpose(0, 2, 1, 3).reshape(32, 32)

    def hw_tile_ops(x: DRAM, scale_bits: U32, valid_cols: U32, out_sum: DRAM, out_max: DRAM,
                    out_fsum: DRAM, out_mask: DRAM, out_cmask: DRAM, out_act: DRAM):
      lx, lo = bh.l1(2048, grid=True), bh.l1(4096)
      sf = bh.sflag(grid=True)
      bh.dma_read(lx, x, 2048)
      bh.sync_add(sf, 1)
      bh.wait(sf, 1)
      dx = bh.load(lx, dtypes.bf16, faces=8)
      bh.store(lo, bh.tile_sum(dx) * scale_bits, dtypes.fp32); bh.dma_write(out_sum, lo, 4096)
      bh.store(lo, bh.tile_max(dx), dtypes.fp32); bh.dma_write(out_max, lo, 4096)
      bh.store(lo, bh.face_sum(dx), dtypes.fp32); bh.dma_write(out_fsum, lo, 4096)
      dm = bh.load(lx, dtypes.bf16, faces=8)
      bh.col_mask(dm, bh.Cmp.GE, valid_cols, -99.0)
      bh.store(lo, dm, dtypes.fp32); bh.dma_write(out_mask, lo, 4096)
      dc = bh.load(lx, dtypes.bf16, faces=8)
      bh.col_mask(dc, bh.Cmp.GT, 0, -99.0, causal=True)
      bh.store(lo, dc, dtypes.fp32); bh.dma_write(out_cmask, lo, 4096)
      da = bh.load(lx, dtypes.bf16, faces=8)
      bh.store(lo, bh.tanh(da * 0.25) * 4.0 * bh.sigmoid(da), dtypes.fp32); bh.dma_write(out_act, lo, 4096)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(hw_tile_ops, grid=(1,))
      rng = np.random.default_rng(42)
      x_u16 = to_bf16(rng.uniform(-3, 3, (32, 32)).astype(np.float32))
      xf = from_bf16(x_u16)
      bx = dev.array(tilize32(x_u16), dtypes.bf16)
      outs = [dev.zeros(1024, dtypes.fp32) for _ in range(6)]
      scale = np.float32(0.5)
      scale_u32 = int(scale.view(np.uint32))
      kern(x=bx, scale_bits=scale_u32, valid_cols=19,
           out_sum=outs[0], out_max=outs[1], out_fsum=outs[2], out_mask=outs[3], out_cmask=outs[4], out_act=outs[5]).wait(5)
      np.testing.assert_allclose(untilize32(outs[0].numpy()), np.broadcast_to(xf.sum(1, keepdims=True) * 0.5, (32, 32)), rtol=2e-3, atol=2e-3)
      np.testing.assert_allclose(untilize32(outs[1].numpy()), np.broadcast_to(xf.max(1, keepdims=True), (32, 32)), rtol=1e-5, atol=1e-5)
      ref_fsum = np.concatenate([np.broadcast_to(xf[:, :16].sum(1, keepdims=True), (32, 16)),
                                 np.broadcast_to(xf[:, 16:].sum(1, keepdims=True), (32, 16))], axis=1)
      np.testing.assert_allclose(untilize32(outs[2].numpy()), ref_fsum, rtol=2e-3, atol=2e-3)
      ref_mask = np.where(np.arange(32)[None, :] >= 19, -99.0, xf)
      np.testing.assert_allclose(untilize32(outs[3].numpy()), ref_mask, rtol=1e-5, atol=1e-5)
      ref_cmask = np.where(np.arange(32)[None, :] > np.arange(32)[:, None], -99.0, xf)
      np.testing.assert_allclose(untilize32(outs[4].numpy()), ref_cmask, rtol=1e-5, atol=1e-5)
      ref_act = np.tanh(xf * 0.25) * 4.0 * (1.0 / (1.0 + np.exp(-xf)))
      np.testing.assert_allclose(untilize32(outs[5].numpy()), ref_act, rtol=5e-3, atol=5e-3)
    finally: dev.close()

  def test_hw_multi_consumer_cb_and_dma_batch(self):
    """Multi-consumer depth=2 CB (TRISC2 -> BRISC + TRISC0) and bh.dma_batch() with zero grid=True or manual sflags."""
    def multi_cons(a: DRAM, b: DRAM, out_mid: DRAM, out_fin: DRAM):
      la, lb = bh.l1(4096, depth=2), bh.l1(4096, depth=2)
      lmid, lfin = bh.l1(4096, depth=2), bh.l1(4096, depth=2)
      with bh.loop(0, 4) as t:
        with bh.dma_batch():
          bh.dma_read(la, a, 4096, ext_off=t * 4096)
          bh.dma_read(lb, b, 4096, ext_off=t * 4096)
        bh.store(lmid, bh.load(la, dtypes.fp32, faces=8) + bh.load(lb, dtypes.fp32, faces=8), dtypes.fp32)
        bh.dma_write(out_mid, lmid, 4096, ext_off=t * 4096, noc=0)
        bh.store(lfin, bh.load(lmid, dtypes.fp32, faces=8) * 3.0, dtypes.fp32)
        bh.dma_write(out_fin, lfin, 4096, ext_off=t * 4096, noc=1)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(multi_cons, grid=(1,))
      rng = np.random.default_rng(123)
      a_np = rng.uniform(-2.0, 2.0, 4 * 1024).astype(np.float32)
      b_np = rng.uniform(-2.0, 2.0, 4 * 1024).astype(np.float32)
      ba, bb = dev.array(a_np), dev.array(b_np)
      om, of = dev.zeros(4 * 1024, dtypes.fp32), dev.zeros(4 * 1024, dtypes.fp32)
      kern(a=ba, b=bb, out_mid=om, out_fin=of).wait(5)
      np.testing.assert_allclose(om.numpy(), a_np + b_np, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(of.numpy(), (a_np + b_np) * 3.0, rtol=1e-5, atol=1e-5)
    finally: dev.close()

  def test_hw_auto_split_mcast_across_dram_gap(self):
    """Single dma_mcast across logical x=0..7 auto-splits around physical DRAM columns 8..9."""
    def gap_mcast(src: DRAM, out: DRAM):
      buf, lo = bh.l1(4096, grid=True), bh.l1(4096)
      sf = bh.sflag(grid=True)
      with bh.if_(bh.core.x.eq(0) & bh.core.y.eq(0)):
        bh.dma_read(buf, src, 4096)
        bh.dma_mcast(buf, buf, Rect(0, 0, 7, 1), 4096, sf, 1, noc=0, include_self=True)
      bh.wait(sf, 1)
      bh.store(lo, bh.load(buf, dtypes.fp32, faces=8) + 1.0, dtypes.fp32)
      bh.dma_write(out, lo, 4096, ext_off=(bh.core.x * 2 + bh.core.y) * 4096)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(gap_mcast, grid=(8, 2))
      x_np = np.arange(1024, dtype=np.float32) * 0.25
      bx, bo = dev.array(x_np), dev.zeros((16, 1024), dtypes.fp32)
      kern(src=bx, out=bo).wait(5)
      got = bo.numpy()
      for i in range(16):
        np.testing.assert_allclose(got[i], x_np + 1.0, rtol=1e-5, atol=1e-5)
    finally: dev.close()

  def test_hw_dma_batch_writes_and_grid_bcast(self):
    """Batched async dma_write(noc=0) with auto-CB pop + mcast_all + 2-leader grid_bcast across irregular 138-core grid."""
    def batch_wr_bcast(src: DRAM, bias: DRAM, out: DRAM, *, workers: int):
      lbias = bh.l1(4096, grid=True)
      lx = bh.l1(2 * 4096, grid=True)
      lo = bh.l1(4096)
      with bh.if_(bh.core.id.eq(0)):
        bh.dma_read(lbias, bias, 4096)
      bh.mcast_all(lbias, 4096, workers=workers, rows=10)
      xb = bh.grid_bcast(lx, 2, 4096, lambda g, b, o, t: bh.dma_read(b, src, 4096, l1_off=o, ext_off=g * 4096, tid=t),
                         workers=workers, rows=10, depth=2)
      xb.wait(0)
      xb.wait(1)
      v = bh.load(lx, dtypes.fp32, faces=8, off=0) + bh.load(lx, dtypes.fp32, faces=8, off=4096) + bh.load(lbias, dtypes.fp32, faces=8)
      bh.store(lo, v, dtypes.fp32)
      with bh.dma_batch(noc=0):
        with bh.loop(0, 4) as c:
          bh.dma_write(out, lo, 1024, l1_off=c * 1024, ext_off=bh.core.id * 4096 + c * 1024, noc=0)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      w = len(dev.workers)
      kern = dev.compile(batch_wr_bcast, grid=(w,), workers=w)
      rng = np.random.default_rng(13)
      x_np = rng.uniform(-1.0, 1.0, (2, 1024)).astype(np.float32)
      b_np = rng.uniform(-1.0, 1.0, 1024).astype(np.float32)
      bo = dev.zeros((w, 1024), dtypes.fp32)
      kern(src=dev.array(x_np), bias=dev.array(b_np), out=bo).wait(5)
      want = x_np[0] + x_np[1] + b_np
      got = bo.numpy()
      for i in (0, 69, 70, w - 1):
        np.testing.assert_allclose(got[i], want, rtol=1e-5, atol=1e-5, err_msg=f"core {i}")
    finally: dev.close()


if __name__ == "__main__":
  unittest.main()
