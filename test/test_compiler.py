"""End-to-end unit tests for the BHTPU compiler (1 Python IR -> 5 RV32IM+Tensix binaries + fw.pack_kernel)."""
import os
import struct
import unittest
import numpy as np
import fw
from compiler import Kernel, Rect, compile as compile_kernel, compile_with_layout, dump_split, ir, isa, sfpu_lat, split_kernel

def _extract_sfpu_words(code: bytes) -> list[int]:
  words = struct.unpack(f"<{len(code) // 4}I", code)
  out = []
  for w in words:
    dec = isa.decode(isa.outline(w))
    if dec is not None and dec.name.startswith("SFP"): out.append(int(dec))
  return out

class TestCompiler(unittest.TestCase):
  def test_add_f32_end_to_end_5_cores(self):
    k = Kernel("add_f32", grid=(80,))
    A, B, Out = k.param("A", "hbm", "fp32"), k.param("B", "hbm", "fp32"), k.param("Out", "hbm", "fp32")
    la, lb, lo = k.l1("la", 4096, depth=2), k.l1("lb", 4096, depth=2), k.l1("lo", 4096, depth=2)
    d0, d1 = k.dst("x", 8), k.dst("y", 8)

    with k.dst_scope("double"):
      with k.loop(0, 4) as t:
        off = (k.core_id * 4 + t) * 4096
        k.dma_rd(la, A, 4096, ext_off=off)
        k.dma_rd(lb, B, 4096, ext_off=off)
        k.ld(d0, la, fmt="fp32")
        k.ld(d1, lb, fmt="fp32")
        k.vadd(d0, d0, d1)
        k.st(lo, d0, fmt="fp32")
        k.dma_wr(Out, lo, 4096, ext_off=off)

    sp = split_kernel(k)
    self.assertTrue(sp.layout.double_dst)
    images = compile_kernel(k)
    self.assertEqual(set(images.keys()), set(ir.ROLES))
    blob, key = fw.pack_kernel(images)
    self.assertGreater(len(blob), fw.PROG_HDR_BYTES)
    self.assertNotEqual(key, 0)
    self.assertEqual(sfpu_lat.sfpu_hazards(_extract_sfpu_words(images["trisc1"])), [])
    # Verify SFPLOADMACRO folding fired on vadd(d0, d0, d1)
    self.assertTrue(any(isa.decode(w).op is isa.TensixOp.SFPLOADMACRO for w in _extract_sfpu_words(images["trisc1"])))

  def test_matmul_bias_silu_end_to_end(self):
    k = Kernel("matmul_silu", grid=(14, 8))
    A, W, Bias, Out = (k.param("A", "hbm", "bf16"), k.param("W", "hbm", "bfp8"),
                       k.param("Bias", "hbm", "bf16"), k.param("Out", "hbm", "bf16"))
    la, lw, lb, lo = k.l1("la", 1024, depth=2), k.l1("lw", 1088, depth=2), k.l1("lb", 128), k.l1("lo", 4096)
    acc, bias, tmp = k.dst("acc", 16), k.dst("bias", 4), k.dst("tmp", 16)

    k.dma_rd(lb, Bias, 128)
    k.zero(acc)
    k.zero(tmp)  # read first by SFPU -> auto-upgraded to VImm(0.0)
    with k.loop(0, 8) as kk:
      k.dma_rd(la, A, 1024, ext_off=kk * 1024)
      k.dma_rd(lw, W, 1088, ext_off=kk * 1088)
      k.mvmul(acc, bm=4, bn=4, b=(la, 0, "bf16"), a=(lw, 0, "bfp8"), fid=2)
    k.ld(bias, lb, fmt="bf16")   # splits into TRISC0 Load('srca') + TRISC1 Move
    k.vbcast("row", bias, bias)
    k.vadd(tmp, tmp, acc)
    k.vneg(tmp, tmp)
    k.vexp(tmp, tmp)
    k.vadd(tmp, tmp, 1.0)
    k.vrcp(tmp, tmp)
    k.vmul(acc, acc, tmp)
    k.st(lo, acc, fmt="bf16", acc=True)
    k.dma_wr(Out, lo, 4096)

    sp = split_kernel(k)
    txt = dump_split(sp)
    self.assertIn("Load(dst='srca', l1=l1:lb", txt)
    self.assertIn("Move(dst=d:bias", txt)
    self.assertIn("Zero(dst=d:acc", txt)
    self.assertIn("VImm(dst=d:tmp", txt)
    self.assertIn("StallOp(stall='sfpu', wait='math')", txt)

    images = compile_kernel(k)
    self.assertEqual(set(images.keys()), set(ir.ROLES))
    blob, _ = fw.pack_kernel(images)
    self.assertLess(len(blob), fw.CODE_CACHE_END - fw.CODE_CACHE_BASE)
    self.assertEqual(sfpu_lat.sfpu_hazards(_extract_sfpu_words(images["trisc1"])), [])

  def test_rmsnorm_end_to_end(self):
    k = Kernel("rmsnorm", grid=(14, 8))
    X, G, Y = k.param("X", "hbm", "bf16"), k.param("G", "hbm", "bf16"), k.param("Y", "hbm", "bf16")
    lx, lg, ly = k.l1("lx", 2048, depth=2), k.l1("lg", 2048, depth=2), k.l1("ly", 2048, depth=2)
    dx, dg, ds = k.dst("x", 8), k.dst("g", 8), k.dst("s", 8)

    k.dma_rd(lx, X, 2048)
    k.dma_rd(lg, G, 2048)
    k.ld(dx, lx, fmt="bf16")
    k.ld(dg, lg, fmt="bf16")
    k.vmul(ds, dx, dx)
    k.vreduce("add", "col", ds, ds)
    k.vmul(ds, ds, 1.0 / 1024.0)
    k.vadd(ds, ds, 1e-6)
    k.vrsqrt(ds, ds)
    k.vmul(dx, dx, ds)
    k.vmul(dx, dx, dg)
    k.st(ly, dx, fmt="bf16")
    k.dma_wr(Y, ly, 2048)

    images = compile_kernel(k)
    self.assertEqual(set(images.keys()), set(ir.ROLES))
    fw.pack_kernel(images)
    self.assertEqual(sfpu_lat.sfpu_hazards(_extract_sfpu_words(images["trisc1"])), [])

  def test_summa_mcast_vc4_and_vc1_credits(self):
    k = Kernel("summa_mcast", grid=(14, 8))
    A, W, Out = k.param("A", "hbm", "bf16"), k.param("W", "hbm", "bfp8"), k.param("Out", "hbm", "bf16")
    abuf, wbuf, lout = k.l1("abuf", 4096, grid=True), k.l1("wbuf", 4352, grid=True), k.l1("lout", 4096)
    sf_a, sf_w, sf_cred = k.sflag("sf_a", grid=True), k.sflag("sf_w", grid=True), k.sflag("sf_cred", grid=True)
    acc = k.dst("acc", 16)

    k.zero(acc)
    with k.loop(0, 4) as s:
      seq = s + 1
      with k.if_(k.core_x.eq(s % 14)):
        k.dma_rd(abuf, A, 4096, ext_off=s * 4096)
        k.dma_mcast(abuf, abuf, Rect(0, k.core_y, 13, k.core_y), 4096, sf_a, seq, noc=0)
      with k.if_(k.core_y.eq(s % 8)):
        k.dma_rd(wbuf, W, 4352, ext_off=s * 4352)
        k.dma_mcast(wbuf, wbuf, Rect(k.core_x, 0, k.core_x, 7), 4352, sf_w, seq, noc=1)
      k.wait(sf_a, seq, mode="eq")
      k.wait(sf_w, seq, mode="eq")
      k.mvmul(acc, bm=4, bn=4, b=(abuf, 0, "bf16"), a=(wbuf, 0, "bfp8"), fid=2)
      k.sync_add(sf_cred, 1, remote=(0, k.core_y))
    k.st(lout, acc, fmt="bf16")
    k.dma_wr(Out, lout, 4096)

    images = compile_kernel(k)
    self.assertEqual(set(images.keys()), set(ir.ROLES))
    blob, _ = fw.pack_kernel(images)
    self.assertLess(len(blob), fw.CODE_CACHE_END - fw.CODE_CACHE_BASE)

  def test_static_checks(self):
    k = Kernel("bad_xpose")
    la = k.l1("la", 1024)
    with self.assertRaises(ValueError): k.ld("srcb", la, fmt="bf16", n=4, xpose=True)
    k2 = Kernel("bad_dst"); k2.dst("big", 65)
    with self.assertRaises(ValueError): split_kernel(k2)
    k3 = Kernel("bad_mcast"); a = k3.l1("a", 1024, grid=False); sf = k3.sflag("sf", grid=False)
    k3.dma_mcast(a, a, Rect(0, 0, 3, 0), 1024, sf, 1)
    with self.assertRaises(ValueError): split_kernel(k3)

  def test_scalar_rv32_compile_and_pack(self):
    k = Kernel("scalar_sum", grid=(1,))
    n = k.arg_u32("n", offset=0)
    out = k.l1("out", 64, at=0x20000)
    with k.loop(0, n) as i:
      v = k.sld(out, 0)
      with k.if_(i.lt(10)):
        k.sst(out, 0, v + i + k.core_id)
    images = compile_kernel(k)
    self.assertEqual(set(images.keys()), {"brisc"})
    blob, key = fw.pack_kernel(images)
    self.assertGreater(len(blob), fw.PROG_HDR_BYTES)
    self.assertNotEqual(key, 0)

@unittest.skipUnless(os.environ.get("BH_HW") == "1", "set BH_HW=1 to run on Blackhole silicon")
class TestCompilerHardware(unittest.TestCase):
  def test_hw_scalar_core_id_and_loop(self):
    from device import Device
    k = Kernel("hw_scalar", grid=(4,))
    n = k.arg_u32("n", offset=0)
    out = k.l1("out", 64, at=0x20000)
    k.sst(out, 0, 0)
    k.sst(out, 4, k.core_id)
    k.sst(out, 8, k.core_x * 100 + k.core_y)
    with k.loop(0, n) as i:
      k.sst(out, 0, k.sld(out, 0) + i)
    images = compile_kernel(k)
    dev = Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      cores = dev.workers[:4]
      dev.run(images, struct.pack("<I", 10), cores=cores)
      dev.synchronize(timeout=5)
      for idx, c in enumerate(cores):
        s, cid, xy = struct.unpack("<3I", dev.read_l1(c, 0x20000, 12))
        self.assertEqual(s, 45)
        self.assertEqual(cid, idx)
        self.assertEqual(xy, (idx // 10) * 100 + (idx % 10))
    finally: dev.close()

  def test_hw_add_f32_5_cores(self):
    from device import Device
    k = Kernel("hw_add_f32", grid=(1,))
    A, B, Out = k.param("A", "hbm", "fp32"), k.param("B", "hbm", "fp32"), k.param("Out", "hbm", "fp32")
    la, lb, lo = k.l1("la", 4096, depth=2), k.l1("lb", 4096, depth=2), k.l1("lo", 4096, depth=2)
    d0, d1 = k.dst("x", 8), k.dst("y", 8)
    with k.loop(0, 2) as t:
      off = t * 4096
      k.dma_rd(la, A, 4096, ext_off=off)
      k.dma_rd(lb, B, 4096, ext_off=off)
      k.ld(d0, la, fmt="fp32")
      k.ld(d1, lb, fmt="fp32")
      k.vadd(d0, d0, d1)
      k.st(lo, d0, fmt="fp32")
      k.dma_wr(Out, lo, 4096, ext_off=off)
    images, lay = compile_with_layout(k)
    dev = Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      a_np = np.arange(2048, dtype=np.float32) * 0.25 + 1.0
      b_np = np.arange(2048, dtype=np.float32) * 0.5 - 3.0
      ba, bb, bo = dev.array(a_np), dev.array(b_np), dev.array(np.zeros(2048, dtype=np.float32))
      args = struct.pack("<3Q", ba.addr, bb.addr, bo.addr)
      ctrl = bytes(lay.ctrl_end - fw.CODE_CACHE_END)
      dev.run(images, args, cores=[dev.workers[0]], data={fw.CODE_CACHE_END: ctrl})
      dev.synchronize(timeout=5)
      np.testing.assert_allclose(bo.numpy(), a_np + b_np, rtol=1e-5, atol=1e-5)
    finally: dev.close()

  def test_hw_silu_multicore(self):
    from device import Device
    k = Kernel("hw_silu", grid=(8,))
    X, Out = k.param("X", "hbm", "fp32"), k.param("Out", "hbm", "fp32")
    lx, lo = k.l1("lx", 4096, depth=2), k.l1("lo", 4096, depth=2)
    dx, dt = k.dst("x", 8), k.dst("t", 8)
    off = k.core_id * 4096
    k.dma_rd(lx, X, 4096, ext_off=off)
    k.ld(dx, lx, fmt="fp32")
    k.vneg(dt, dx)
    k.vexp(dt, dt)
    k.vadd(dt, dt, 1.0)
    k.vrcp(dt, dt)
    k.vmul(dx, dx, dt)
    k.st(lo, dx, fmt="fp32")
    k.dma_wr(Out, lo, 4096, ext_off=off)
    images, lay = compile_with_layout(k)
    dev = Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      x_np = np.linspace(-4.0, 4.0, 8 * 1024, dtype=np.float32)
      bx, bo = dev.array(x_np), dev.array(np.zeros_like(x_np))
      args = struct.pack("<2Q", bx.addr, bo.addr)
      dev.run(images, args, cores=dev.workers[:8], data={fw.CODE_CACHE_END: bytes(lay.ctrl_end - fw.CODE_CACHE_END)})
      dev.synchronize(timeout=5)
      exp = x_np / (1.0 + np.exp(-x_np))
      np.testing.assert_allclose(bo.numpy(), exp, rtol=2e-3, atol=2e-3)
    finally: dev.close()

  def test_hw_matmul_bf16(self):
    from device import Device
    k = Kernel("hw_matmul", grid=(1,))
    B, A, Out = k.param("B", "hbm", "bf16"), k.param("A", "hbm", "bf16"), k.param("Out", "hbm", "fp32")
    lb, la, lo = k.l1("lb", 1024), k.l1("la", 512), k.l1("lo", 2048)
    acc = k.dst("acc", 4)
    k.zero(acc)
    k.dma_rd(lb, B, 1024)
    k.dma_rd(la, A, 512)
    k.mvmul(acc, bm=4, bn=1, b=(lb, 0, "bf16"), a=(la, 0, "bf16"), fid=4)
    k.st(lo, acc, fmt="fp32")
    k.dma_wr(Out, lo, 2048)
    images, lay = compile_with_layout(k)
    dev = Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      rng = np.random.default_rng(0)
      b_f32 = rng.uniform(-1.0, 1.0, (32, 16)).astype(np.float32)
      a_f32 = rng.uniform(-1.0, 1.0, (16, 16)).astype(np.float32)
      # Round inputs to bf16 so reference matches hardware operands
      to_bf16 = lambda x: (x.view(np.uint32) >> 16).astype(np.uint16)
      from_bf16 = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
      b_u16, a_u16 = to_bf16(b_f32), to_bf16(a_f32)
      bb, ba = dev.array(b_u16, "bf16"), dev.array(a_u16, "bf16")
      bo = dev.array(np.zeros((32, 16), dtype=np.float32))
      args = struct.pack("<3Q", bb.addr, ba.addr, bo.addr)
      dev.run(images, args, cores=[dev.workers[0]], data={fw.CODE_CACHE_END: bytes(lay.ctrl_end - fw.CODE_CACHE_END)})
      dev.synchronize(timeout=5)
      ref = from_bf16(b_u16) @ from_bf16(a_u16)
      np.testing.assert_allclose(bo.numpy(), ref, rtol=2e-2, atol=2e-2)
    finally: dev.close()

  def test_hw_matmul_bfp8_and_l1_acc(self):
    """BFP8 weights (auto fid=2) + hardware Pack_L1_Acc (st acc=True) + TRISC2 PACR MOP on Blackhole."""
    from device import Device
    def quant_bfp8_face(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
      # Pack [16, 16] float32 into Blackhole BFP8_B face (16B shared exponents + 256B sign-mag mantissas = 272B)
      # Matches device.py FaceBuffer.numpy(): val = sign * mag * 2^(exp - 127 - 6)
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
        sgn = np.where((w_f32[r] < 0) & (mag > 0), np.uint8(0x80), np.uint8(0))  # 0x80 = -inf in BFP8!
        codes[r] = sgn | mag
        deq[r] = np.where(w_f32[r] < 0, -1.0, 1.0) * mag.astype(np.float32) * scale
      return np.concatenate([exps, codes.ravel()]), deq

    k = Kernel("hw_matmul_bfp8_l1acc", grid=(1,))
    B0, W0 = k.param("B0", "hbm", "bf16"), k.param("W0", "hbm", "bfp8")
    B1, W1 = k.param("B1", "hbm", "bf16"), k.param("W1", "hbm", "bfp8")
    Out = k.param("Out", "hbm", "fp32")
    lb, lw, lo = k.l1("lb", 1024), k.l1("lw", 320), k.l1("lo", 2048)
    acc = k.dst("acc", 4)
    # Slab 0 -> overwrite lo
    k.zero(acc)
    k.dma_rd(lb, B0, 1024); k.dma_rd(lw, W0, 272)
    k.mvmul(acc, bm=4, bn=1, b=(lb, 0, "bf16"), a=(lw, 0, "bfp8"))  # fid=None -> auto fid=2!
    k.st(lo, acc, fmt="fp32", acc=False)
    # Slab 1 -> Pack_L1_Acc accumulate directly into lo!
    k.zero(acc)
    k.dma_rd(lb, B1, 1024); k.dma_rd(lw, W1, 272)
    k.mvmul(acc, bm=4, bn=1, b=(lb, 0, "bf16"), a=(lw, 0, "bfp8"))
    k.st(lo, acc, fmt="fp32", acc=True)
    k.dma_wr(Out, lo, 2048)

    images, lay = compile_with_layout(k)
    dev = Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      rng = np.random.default_rng(7)
      to_bf16 = lambda x: (x.view(np.uint32) >> 16).astype(np.uint16)
      from_bf16 = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
      b0_u16, b1_u16 = to_bf16(rng.uniform(-1, 1, (32, 16)).astype(np.float32)), to_bf16(rng.uniform(-1, 1, (32, 16)).astype(np.float32))
      w0_raw, w0_deq = quant_bfp8_face(rng.uniform(-1, 1, (16, 16)).astype(np.float32))
      w1_raw, w1_deq = quant_bfp8_face(rng.uniform(-1, 1, (16, 16)).astype(np.float32))
      # Pad BFP8 buffers to 64B multiple for DRAM copyin
      w0_pad, w1_pad = np.zeros(320, dtype=np.uint8), np.zeros(320, dtype=np.uint8)
      w0_pad[:272], w1_pad[:272] = w0_raw, w1_raw
      bb0, bw0 = dev.array(b0_u16, "bf16"), dev.array(w0_pad, "u8")
      bb1, bw1 = dev.array(b1_u16, "bf16"), dev.array(w1_pad, "u8")
      bo = dev.array(np.zeros((32, 16), dtype=np.float32))
      args = struct.pack("<5Q", bb0.addr, bw0.addr, bb1.addr, bw1.addr, bo.addr)
      dev.run(images, args, cores=[dev.workers[0]], data={fw.CODE_CACHE_END: bytes(lay.ctrl_end - fw.CODE_CACHE_END)})
      dev.synchronize(timeout=5)
      ref = from_bf16(b0_u16) @ w0_deq + from_bf16(b1_u16) @ w1_deq
      np.testing.assert_allclose(bo.numpy(), ref, rtol=3e-2, atol=3e-2)
    finally: dev.close()

  def test_hw_mcast_vc4_and_vc1_credits(self):
    """4-worker row multicast (VC4 data + ordered flag) + VC1 atomic credit return on Blackhole."""
    from device import Device
    k = Kernel("hw_mcast_vc4_vc1", grid=(4, 1))
    A, Out = k.param("A", "hbm", "fp32"), k.param("Out", "hbm", "fp32")
    abuf = k.l1("abuf", 4096, grid=True)
    lo = k.l1("lo", 4096)
    done = k.l1("done", 64)
    sf_arr = k.sflag("sf_arr", grid=True)
    sf_cred = k.sflag("sf_cred", grid=True)
    dx = k.dst("x", 8)

    with k.if_(k.core_x.eq(0)):
      k.dma_rd(abuf, A, 4096)
      k.dma_mcast(abuf, abuf, Rect(0, 0, 3, 0), 4096, sf_arr, 1, noc=0, include_self=True)
    k.wait(sf_arr, 1, mode="eq")
    k.ld(dx, abuf, fmt="fp32")
    k.vmul(dx, dx, 2.0)
    k.st(lo, dx, fmt="fp32")
    k.dma_wr(Out, lo, 4096, ext_off=k.core_x * 4096)
    k.sync_add(sf_cred, 1, remote=(0, 0))
    with k.if_(k.core_x.eq(0)):
      k.wait(sf_cred, 4, mode="ge")
      k.sst(done, 0, 1)

    images, lay = compile_with_layout(k)
    dev = Device(int(os.environ.get("BH_DEVICE", "0")))
    try:
      row_cores = [dev.workers[x * 10] for x in range(4)]  # logical (0,0), (1,0), (2,0), (3,0)
      a_np = np.arange(1024, dtype=np.float32) * 0.5 + 1.0
      ba, bo = dev.array(a_np), dev.array(np.zeros(4 * 1024, dtype=np.float32))
      args = struct.pack("<2Q", ba.addr, bo.addr)
      dev.run(images, args, cores=row_cores, data={fw.CODE_CACHE_END: bytes(lay.ctrl_end - fw.CODE_CACHE_END)})
      dev.synchronize(timeout=5)
      got = bo.numpy().reshape(4, 1024)
      for x in range(4):
        np.testing.assert_allclose(got[x], a_np * 2.0, rtol=1e-5, atol=1e-5)
      cred = struct.unpack("<I", dev.read_l1(row_cores[0], lay.sf_addr["sf_cred"], 4))[0]
      self.assertEqual(cred, 4)
    finally: dev.close()

if __name__ == "__main__":
  unittest.main()
