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
    self.assertLess(len(blob), fw.CODE_CACHE_END - fw.CODE_CACHE_BASE)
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
    self.assertLess(len(blob), fw.CODE_CACHE_END - fw.CODE_CACHE_BASE)

  def test_static_checks(self):
    k = Kernel("bad_xpose")
    la = k.l1(1024)
    with self.assertRaises(ValueError): k.ld(SrcReg.B, la, fmt=dtypes.bf16, n=4, xpose=True)
    k2 = Kernel("bad_dst"); k2.dst(65)
    with self.assertRaises(ValueError): split_kernel(k2)
    k3 = Kernel("bad_mcast"); a = k3.l1(1024, grid=False); sf = k3.sflag(grid=False)
    k3.dma_mcast(a, a, Rect(0, 0, 3, 0), 1024, sf, 1)
    with self.assertRaises(ValueError): split_kernel(k3)

  def test_scalar_rv32_compile_and_pack(self):
    def scalar_sum(n: U32):
      out = bh.l1(64, at=0x20000)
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
  def test_hw_scalar_core_id_and_loop(self):
    def hw_scalar(n: U32):
      out = bh.l1(64, at=0x20000)
      bh.sst(out, 0, 0)
      bh.sst(out, 4, bh.core.id)
      bh.sst(out, 8, bh.core.x * 100 + bh.core.y)
      with bh.loop(0, n) as i:
        bh.sst(out, 0, bh.sld(out, 0) + i)

    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      kern = dev.compile(hw_scalar, grid=(4,))
      kern(n=10).wait(5)
      for idx, c in enumerate(dev.workers[:4]):
        s, cid, xy = struct.unpack("<3I", dev.read_l1(c, 0x20000, 12))
        self.assertEqual(s, 45)
        self.assertEqual(cid, idx)
        self.assertEqual(xy, (idx // 10) * 100 + (idx % 10))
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
      # After return, worker firmware zeroed sf_cred for the next launch.
      cred = struct.unpack("<I", dev.read_l1(row_cores[0], kern.layout.sf_addr["sf_cred"], 4))[0]
      self.assertEqual(cred, 0)
    finally: dev.close()


if __name__ == "__main__":
  unittest.main()
