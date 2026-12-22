"""Tests & benchmarks for the zero-UOp Blackhole Kernel IR (tinybh.kernel)."""
from __future__ import annotations
import struct, sys, unittest
import numpy as np
from tinybh.dtype import AddrSpace, dtypes
from tinybh.hw import cfg
from tinybh.hw.program import DATA_BASE, KERNEL_CTRL, LINK_BASE, PROG_DMA_ONLY, PROG_HDR_BYTES, Image
from tinybh.kernel import (A0, Buf, Const, DmaRead, DmaWrite, Kernel, LParam, Loop, Mvmul, Pack, RInst, RV32Builder,
                           S0, Sfpu, Var, When, ZeroDst, ZERO, assemble_rv32, render_asm, render_kernel, sided, sym, tiled_view)
from tinybh.runtime.sys.system import visible_cards

class TestSymAndView(unittest.TestCase):
  def test_zero_uop_import(self):
    """tinybh.kernel must never import tinybh.ir."""
    import glob
    for path in glob.glob("tinybh/kernel/*.py"):
      with open(path) as f: self.assertNotIn("tinybh.ir", f.read(), f"{path} imports tinybh.ir!")

  def test_sym_affine_divmod_and_bounds(self):
    i = Var("i", 0, 15, "loop")
    j = Var("j", 0, 7, "loop")
    e = (i * 8 + j) * 2 + 4 - 4
    self.assertEqual(e.affine(), (0, {i: 16, j: 2}))
    self.assertEqual(e.bounds, (0, 15 * 16 + 7 * 2))
    # Div/mod exact folding and recombination
    x = i * 8 + j
    self.assertEqual(x // 8, i)
    self.assertEqual(x % 8, j)
    self.assertEqual((x % 8) + (x // 8) * 8, x)
    self.assertEqual(((x // 2) + 3) // 4, (x + 6) // 8)
    # Bounds collapse comparisons to Const
    self.assertEqual(i < 16, Const(True))
    self.assertEqual(i < 0, Const(False))
    # sided() strips outer negations
    c = i < 4
    self.assertEqual(sided(c), (c, True))
    self.assertEqual(sided(~c), (c, False))
    self.assertEqual(sided(~~c), (c, True))

  def test_view_closed_form_indexing_and_runs(self):
    w = Buf(0, AddrSpace.GLOBAL, dtypes.bfloat16, (64 * 32 * 256,), name="W", slot=0)
    tv = tiled_view(w, 64, 32)  # (64, 32, 16, 16)
    self.assertEqual(tv.shape, (64, 32, 16, 16))
    self.assertTrue(tv.is_contiguous())
    i, k = Var("i", 0, 15, "loop"), Var("k", 0, 31, "loop")
    blk = tv[i * 4 : i * 4 + 4, k]
    self.assertEqual(blk.shape, (4, 16, 16))
    self.assertEqual(blk.offset, (i * 4 * 32 + k) * 256)
    # 4 non-contiguous tiles strided by 32 tiles (8192 elems) each
    self.assertEqual(blk.runs(), [(4, 32 * 256), (256, 1)])
    # Permute & bitcast
    p = tv.permute((1, 0, 2, 3))
    self.assertEqual(p.shape, (32, 64, 16, 16))
    bc = tv.bitcast(dtypes.float32)
    self.assertEqual(bc.shape, (64, 32, 16, 8))

  def test_tile_ir_and_lane_expr_render(self):
    W = Buf(0, AddrSpace.GLOBAL, dtypes.bfloat16, (256 * 128,), name="W", slot=0)
    X = Buf(1, AddrSpace.GLOBAL, dtypes.bfloat16, (128 * 16,), name="X", slot=1)
    Y = Buf(2, AddrSpace.GLOBAL, dtypes.float32, (256 * 16,), name="Y", slot=2)
    a = Buf(3, AddrSpace.LOCAL, dtypes.bfloat16, (4, 16, 16), name="a", depth=2)
    x = Buf(4, AddrSpace.LOCAL, dtypes.bfloat16, (1, 16, 16), name="x", depth=2)
    acc = Buf(5, AddrSpace.REG, dtypes.float32, (4, 16, 16), name="acc", depth=0)
    out = Buf(6, AddrSpace.LOCAL, dtypes.float32, (4, 16, 16), name="out", depth=1)
    c = Var("core_id", 0, 3, "special")
    k = Var("k", 0, 7, "loop")
    l0 = LParam(0, dtypes.float32, "v")
    relu = (l0 > 0.0).where(l0, 0.0)
    kern = Kernel("gemv_relu", (W, X, Y), 4, [
      ZeroDst(acc.view()),
      Loop(k, 8, [
        DmaRead(a.view(), tiled_view(W, 16, 8)[c * 4 : c * 4 + 4, k]),
        DmaRead(x.view(), tiled_view(X, 8)[k : k + 1]),
        Mvmul(acc.view(), a.view(), x.view(), acc=True, phases=2),
      ]),
      Sfpu(acc.view(), relu, (acc.view(),)),
      Pack(out.view(), acc.view()),
      DmaWrite(tiled_view(Y, 16)[c * 4 : c * 4 + 4], out.view()),
    ], bufs=(a, x, acc, out))
    txt = render_kernel(kern)
    self.assertIn("kernel gemv_relu", txt)
    self.assertIn("mvmul(", txt)
    self.assertIn("sfpu(where(", txt)

class TestPlainRV32Asm(unittest.TestCase):
  def test_spilling_and_calls_assemble(self):
    """Assemble a routine with 28 simultaneously live vregs across a firmware call (forces spilling + CALL_SAFE)."""
    b = RV32Builder(kernargs={0: 0})
    p = Var("n", 0, 100, "param", slot=0)
    vs = [b.eval_sym(p + k) for k in range(28)]
    b.call(cfg.FW_WAIT, ZERO, ZERO)
    acc = vs[0]
    for v in vs[1:]:
      rd = b.vreg()
      b.emit(RInst("add", rd=rd, rs1=acc, rs2=v))
      acc = rd
    b.st(ZERO, acc, KERNEL_CTRL)
    code, alloc = assemble_rv32(b.insts, gp_base=KERNEL_CTRL + 0x800)
    self.assertGreater(len(code), 64)
    asm_txt = render_asm(alloc)
    self.assertIn("ret", asm_txt)
    self.assertIn("call 0x208", asm_txt)

@unittest.skipUnless(len(visible_cards()) >= 1, "requires a Blackhole card")
class TestLiveSiliconRV32(unittest.TestCase):
  def test_live_rv32_loop_kernel_zero_uop(self):
    """Build a DRAM->L1->transform(loop: x[i] = x[i]*3 + 5)->DRAM kernel with RV32Builder + Card/CommandGraph (ZERO tinybh.ir!)."""
    from tinybh.card import Card
    from tinybh.queue import CommandGraph, Program

    # BRISC: FW_DMA(src, 0, DATA_BASE, nbytes, KERNEL_CTRL, 1); FW_WAIT(0, 0);
    #        for i in 0..count: L1[i] = L1[i] * 3 + 5; FENCE;
    #        MEM[KERNEL_CTRL+16] = 1
    b = RV32Builder(kernargs={2: 16})
    nbytes_var = Var("nbytes", 0, 4096, "param", slot=2)
    b.call(cfg.FW_DMA, S0, ZERO, b.li(DATA_BASE), b.eval_sym(nbytes_var), b.li(KERNEL_CTRL), b.li(1))
    b.call(cfg.FW_WAIT, ZERO, ZERO)
    i = Var("i", 0, 1024, "loop")
    def body(iv):
      off = b.eval_sym(i * 4 + DATA_BASE)
      val = b.ld(off, 0)
      three = b.li(3)
      prod_r = b.vreg(); b.emit(RInst("mul", rd=prod_r, rs1=val, rs2=three))
      res_r = b.vreg(); b.emit(RInst("addi", rd=res_r, rs1=prod_r, imm=5))
      b.st(off, res_r, 0)
    b.loop(i, nbytes_var // 4, body)
    b.emit(RInst("fence"))
    b.st(ZERO, b.li(1), KERNEL_CTRL + 16)

    # NCRISC: FW_WAIT(KERNEL_CTRL+16, 1); FW_DMA(dst, 0, DATA_BASE, nbytes, 0, 0); FW_WAIT(0, 0)
    n = RV32Builder(kernargs={2: 16})
    n.call(cfg.FW_WAIT, n.li(KERNEL_CTRL + 16), n.li(1))
    dst_ptr = n.vreg(); n.emit(RInst("addi", rd=dst_ptr, rs1=S0, imm=8))
    n.call(cfg.FW_DMA, dst_ptr, ZERO, n.li(DATA_BASE), n.eval_sym(nbytes_var), ZERO, ZERO)
    n.call(cfg.FW_WAIT, ZERO, ZERO)

    img = Image()
    img.active, img.flags, img.l1_end = 1, PROG_DMA_ONLY, DATA_BASE + 8192
    img.bss = (KERNEL_CTRL, KERNEL_CTRL + 64)
    b_bytes, _ = assemble_rv32(b.insts, base=lambda sz: img.location(sz), gp_base=img.gp_base())
    n_bytes, _ = assemble_rv32(n.insts, base=lambda sz: img.location(sz), gp_base=img.gp_base())
    stub_bytes, _ = assemble_rv32([], base=lambda sz: img.location(sz))
    b_pc, n_pc, s_pc = img.put(b_bytes), img.put(n_bytes), img.put(stub_bytes)
    prog = Program(img.binary((b_pc, n_pc, s_pc, s_pc, s_pc)), name="rv32_v2_loop")

    c = Card(0)
    try:
      cnt = 256
      nb = cnt * 4
      src, dst = c.alloc_dram(nb), c.alloc_dram(nb)
      x = np.arange(cnt, dtype=np.uint32) * 11 + 7
      out = np.zeros_like(x)
      g = CommandGraph()
      g.copy(src, memoryview(x))
      g.exec(c, prog, [src, dst, nb])
      g.copy(memoryview(out), dst)
      g.compile().run(wait=True)
      np.testing.assert_array_equal(out, x * 3 + 5)
    finally:
      c.close()

if __name__ == "__main__":
  unittest.main()
