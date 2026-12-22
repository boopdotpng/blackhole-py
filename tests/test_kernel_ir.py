"""Tests & benchmarks for the zero-UOp Blackhole Kernel IR (tinybh.kernel)."""
from __future__ import annotations
import struct, sys, unittest
import numpy as np
from tinybh.dtype import AddrSpace, dtypes
from tinybh.hw import cfg
from tinybh.hw.program import DATA_BASE, KERNEL_CTRL, LINK_BASE, PROG_DMA_ONLY, PROG_HDR_BYTES, Image
from tinybh.kernel import (A0, Buf, Const, DmaRead, DmaWrite, Kernel, LParam, Loop, Mvmul, Pack, RInst, RV32Builder,
                           S0, Sfpu, Var, When, ZeroDst, ZERO, assemble_rv32, render_asm, render_kernel, sided, sym, tiled_view)
from tinybh.sys import visible_cards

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

@unittest.skipUnless(len(visible_cards()) >= 1, "requires a Blackhole card")
class TestLiveTensixZeroUOp(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    from tinybh.card import Card
    cls.card = Card(0)
  @classmethod
  def tearDownClass(cls):
    cls.card.close()

  def _run(self, prog, args, copies_in=(), copies_out=()):
    from tinybh.queue import CommandGraph
    g = CommandGraph()
    for dst_m, src_arr in copies_in: g.copy(dst_m, memoryview(src_arr))
    g.exec(self.card, prog, args)
    for dst_arr, src_m in copies_out: g.copy(memoryview(dst_arr), src_m)
    g.compile().run(wait=True)

  @staticmethod
  def _f32_to_bf16_u16(x:np.ndarray) -> np.ndarray:
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u32 + 0x7fff + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)

  @staticmethod
  def _bf16_u16_to_f32(x:np.ndarray) -> np.ndarray:
    return (x.astype(np.uint32) << 16).view(np.float32)

  def test_place_l1_budget_and_demotion(self):
    """place_l1 respects l1_limit and demotes auto-depth rings when tight."""
    from tinybh.kernel import ArgSpec, kernel, l1, loop, dst, mvmul, pack
    from tinybh.hw.program import L1Overflow

    @kernel(cores=1)
    def tight_k(A, B):
      for i in loop(4):
        a = l1(A[i])
        B[i] = a

    k = tight_k.trace(ArgSpec((4, 16, 16, 16), dtypes.float32), ArgSpec((4, 16, 16, 16), dtypes.float32))
    # 16 tiles * 256 * 4B = 16 KiB per slot; depth 2 = 32 KiB, depth 1 = 16 KiB
    from tinybh.kernel.emit import compile_tile_kernel
    p_full = compile_tile_kernel(k, l1_limit=DATA_BASE + 65536)
    self.assertLessEqual(p_full.l1_end, DATA_BASE + 65536)
    p_demoted = compile_tile_kernel(k, l1_limit=DATA_BASE + 20480)
    self.assertLessEqual(p_demoted.l1_end, DATA_BASE + 20480)
    with self.assertRaises(L1Overflow):
      compile_tile_kernel(k, l1_limit=DATA_BASE + 4096)

  def test_live_bf16_gemv_silu(self):
    """Full 5-RISC BF16 GEMV + SFPU SiLU compiled purely by tinybh.kernel (zero UOps) on 8 P150A cores."""
    from tinybh.kernel import ArgSpec, core_id, dst, kernel, l1, loop, mvmul, pack, silu

    CORES, K_TILES, N_TILES = 8, 8, 2  # 8 cores * 2 N-tiles = 16 output tiles, K = 8 tiles (128)
    @kernel(cores=CORES)
    def gemv_silu(W, X, Y):
      c = core_id()
      acc = dst(N_TILES, dtype=dtypes.float32, depth=1)
      acc[:] = 0
      for k in loop(K_TILES):
        w = l1(W[c, k], depth=2)    # (N_TILES, 16, 16) bf16
        x = l1(X[k:k+1], depth=2)   # (1, 16, 16) bf16
        acc += mvmul(w, x)
      acc[:] = silu(acc)
      out = l1(acc, dtype=dtypes.float32, depth=1)
      Y[c] = out

    prog = gemv_silu.compile(
      ArgSpec((CORES, K_TILES, N_TILES, 16, 16), dtypes.bfloat16, name="W"),
      ArgSpec((K_TILES, 16, 16), dtypes.bfloat16, name="X"),
      ArgSpec((CORES, N_TILES, 16, 16), dtypes.float32, name="Y"),
    )
    rng = np.random.default_rng(42)
    W_f = rng.standard_normal((CORES, K_TILES, N_TILES, 16, 16)).astype(np.float32) * 0.25
    X_f = rng.standard_normal((K_TILES, 16, 16)).astype(np.float32) * 0.25
    W_bf = self._f32_to_bf16_u16(W_f)
    X_bf = self._f32_to_bf16_u16(X_f)
    W_q, X_q = self._bf16_u16_to_f32(W_bf), self._bf16_u16_to_f32(X_bf)
    # Blackhole MVMUL computes SrcB @ SrcA -> sum_k X[k] @ W[c, k, n]
    ref = np.einsum("kij,cknjm->cnim", X_q, W_q)
    ref = ref / (1.0 + np.exp(-ref))

    mW = self.card.alloc_dram(W_bf.nbytes)
    mX = self.card.alloc_dram(X_bf.nbytes)
    mY = self.card.alloc_dram(ref.nbytes)
    out = np.zeros_like(ref)
    self._run(prog, [mW, mX, mY], copies_in=[(mW, W_bf), (mX, X_bf)], copies_out=[(out, mY)])
    max_err = float(np.max(np.abs(out - ref)))
    self.assertLess(max_err, 5e-3, f"GEMV+SiLU max abs err {max_err}")

  def test_live_elw_and_reduce_sum(self):
    """Full F32 elementwise (elwadd + SFPU + reduce_sum) with auto-staging DRAM -> Dst -> DRAM on 4 cores."""
    from tinybh.kernel import ArgSpec, core_id, dst, elwadd, kernel, reduce_sum

    CORES = 4
    @kernel(cores=CORES)
    def elw_red(A, B, OutSum, OutElw):
      c = core_id()
      d = dst(1, dtype=dtypes.float32)
      d[:] = elwadd(A[c:c+1], B[c:c+1])
      OutElw[c:c+1] = d
      s = dst(reduce_sum(d, axis=(1, 2)))
      OutSum[c:c+1] = s

    prog = elw_red.compile(
      ArgSpec((CORES, 16, 16), dtypes.float32),
      ArgSpec((CORES, 16, 16), dtypes.float32),
      ArgSpec((CORES, 16, 16), dtypes.float32),
      ArgSpec((CORES, 16, 16), dtypes.float32),
    )
    rng = np.random.default_rng(7)
    A = rng.standard_normal((CORES, 16, 16)).astype(np.float32)
    B = rng.standard_normal((CORES, 16, 16)).astype(np.float32)
    mA, mB = self.card.alloc_dram(A.nbytes), self.card.alloc_dram(B.nbytes)
    mS, mE = self.card.alloc_dram(A.nbytes), self.card.alloc_dram(A.nbytes)
    out_s, out_e = np.zeros_like(A), np.zeros_like(A)
    self._run(prog, [mA, mB, mS, mE], copies_in=[(mA, A), (mB, B)], copies_out=[(out_s, mS), (out_e, mE)])
    np.testing.assert_allclose(out_e, A + B, rtol=1e-2, atol=1e-2)  # FPU TF32 precision
    for c in range(CORES):
      expected_sum = float(np.sum(out_e[c]))
      np.testing.assert_allclose(out_s[c], expected_sum, rtol=1e-5, atol=1e-4)

  def test_live_mcast_and_ring_shift(self):
    """True 2-column (20-core) DRAM->L1 mcast_rows (Share), L1 bcast_all, and NoC1 ring_shift (Send)."""
    from tinybh.kernel import ArgSpec, bcast_all, core_id, core_y, kernel, l1, mcast_rows, ring_shift

    CORES = 20  # 2 columns x 10 rows -> 2 cores per multicast row!
    @kernel(cores=CORES)
    def mcast_ring(X, Y, Z, OutM, OutR, OutB):
      c, ry = core_id(), core_y()
      xm = l1(mcast_rows(X[ry:ry+1]))
      OutM[c:c+1] = xm
      src = l1(Y[c:c+1])
      shifted = ring_shift(src, step=1)
      OutR[c:c+1] = shifted
      zb = l1(Z[c:c+1])
      bcast_all(zb)
      OutB[c:c+1] = zb

    prog = mcast_ring.compile(
      ArgSpec((10, 16, 16), dtypes.float32),
      ArgSpec((CORES, 16, 16), dtypes.float32),
      ArgSpec((CORES, 16, 16), dtypes.float32),
      ArgSpec((CORES, 16, 16), dtypes.float32),
      ArgSpec((CORES, 16, 16), dtypes.float32),
      ArgSpec((CORES, 16, 16), dtypes.float32),
    )
    X = np.arange(10 * 256, dtype=np.float32).reshape(10, 16, 16)
    Y = (np.arange(CORES * 256, dtype=np.float32) * 2.0 + 1.0).reshape(CORES, 16, 16)
    Z = (np.arange(CORES * 256, dtype=np.float32) * 3.0 + 7.0).reshape(CORES, 16, 16)
    mX, mY, mZ = (self.card.alloc_dram(a.nbytes) for a in (X, Y, Z))
    mOM, mOR, mOB = (self.card.alloc_dram(Y.nbytes) for _ in range(3))
    out_m, out_r, out_b = (np.zeros_like(Y) for _ in range(3))
    self._run(prog, [mX, mY, mZ, mOM, mOR, mOB],
              copies_in=[(mX, X), (mY, Y), (mZ, Z)], copies_out=[(out_m, mOM), (out_r, mOR), (out_b, mOB)])
    for c in range(CORES):
      np.testing.assert_array_equal(out_m[c], X[c % 10])
      np.testing.assert_array_equal(out_b[c], Z[0])
    np.testing.assert_array_equal(out_r, np.roll(Y, 1, axis=0))

  def test_tensor_direct_kernel_launch_and_disasm(self):
    """End-to-end Tensor -> @kernel execution -> numpy() + binary disassembler (zero UOps anywhere)."""
    from tinybh import Tensor, core_id, dst, kernel, silu
    from tinybh.hw.disasm import disassemble

    @kernel(cores=2)
    def act_silu(X, Y):
      c = core_id()
      d = dst(X[c:c+1])
      d[:] = silu(d)
      Y[c:c+1] = d

    arr = np.linspace(-2.0, 2.0, 512, dtype=np.float32).reshape(2, 16, 16)
    x = Tensor.from_numpy(arr, device=self.card)
    y = Tensor.empty(arr.shape, dtypes.float32, device=self.card)
    prog = act_silu(x, y)
    np.testing.assert_allclose(y.numpy(), arr / (1.0 + np.exp(-arr)), rtol=1e-5, atol=1e-5)
    tabs = disassemble(prog.image)
    self.assertEqual(len(tabs), 6)  # Overview + 5 RISCs
    self.assertIn("TRISC1 math", [t["name"] for t in tabs])

if __name__ == "__main__":
  unittest.main()
