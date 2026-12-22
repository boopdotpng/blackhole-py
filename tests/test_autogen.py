"""Unit tests for Phase 0 & Phase 1: autogen/tt ConfigState, dtype table, MOP/REPLAY/SFPLOADMACRO, and boundary specs."""
import unittest
from tinybh.runtime.autogen.tt import cfg, tensix as tt

class TestTTAutogen(unittest.TestCase):
  def test_dtype_table(self):
    self.assertNotIn("fp8e5m2", cfg.DTYPE_FMT)
    fp8 = cfg.DTYPE_FMT["fp8e4m3"]
    self.assertEqual((fp8.l1_fmt, fp8.src_fmt, fp8.lf8_e4m3, fp8.exp_bits), (cfg.DataFormat.LF8, cfg.DataFormat.LF8, 1, 5))
    self.assertEqual(cfg.DTYPE_FMT["float"].src_fmt, cfg.DataFormat.TF32)
    self.assertEqual(cfg.bfp_bytes(512, "bfp8"), 544)
    self.assertEqual(cfg.bfp_bytes(512, "bfp4"), 288)
    self.assertEqual(cfg.pack_write_bytes(256, "float", "bfloat16"), 512)
    self.assertEqual(cfg.pack_write_bytes(256, "float", "half"), 512)
    self.assertEqual(cfg.fidelity_plan("fp8e4m3", "fp8e4m3"), (1, 0))
    self.assertEqual(cfg.fidelity_plan("bfloat16", "bfloat16"), (3, 1))
    self.assertEqual(cfg.fidelity_plan("bfloat16", "bfloat16", exact=True), (4, 1))

  def test_config_state_dedup_and_stall(self):
    st = cfg.ConfigState(role=0)
    ins1 = st.diff([cfg.UNPACK[0].in_fmt(cfg.DataFormat.FLOAT16_B), cfg.UNPACK[0].out_fmt(cfg.DataFormat.FLOAT16_B),
                    cfg.UNPACK[0].tileize_mode(1)])
    self.assertTrue(len(ins1) >= 2 and all(isinstance(w, tt.RmwCib) for w in ins1))
    # Identical request emits zero writes
    self.assertEqual(st.diff([cfg.UNPACK[0].in_fmt(cfg.DataFormat.FLOAT16_B), cfg.UNPACK[0].tileize_mode(1)]), [])
    # After UNPACK0 runs, changing an UNPACK0 field emits STALLWAIT(CFG, UNPACK0)
    st.mark_ran(tt.Wait.UNPACK0)
    ins2 = st.diff([cfg.UNPACK[0].tileize_mode(0)])
    self.assertIsInstance(ins2[0], tt.StallWait)
    self.assertEqual(ins2[0].stall, tt.Stall.CFG)
    self.assertEqual(ins2[0].wait, tt.Wait.UNPACK0)
    self.assertEqual(st.dirty_readers, 0)

  def test_config_state_owner_assert(self):
    st0 = cfg.ConfigState(role=0)
    with self.assertRaises(ValueError):
      st0.diff([cfg.PACK.read_32b(1)])
    with self.assertRaises(ValueError):
      st0.diff([cfg.MATH.srca_fmt(cfg.DataFormat.FLOAT16_B)])
    # srca_unsigned is owned by TRISC0 (read by unpacker 0)
    self.assertTrue(len(st0.diff([cfg.MATH.srca_unsigned(1)])) == 1)

  def test_config_state_volatile_and_join(self):
    st = cfg.ConfigState(role=1)
    # Volatile field is always emitted, never cached
    w1 = st.diff([cfg.THREAD.dst_offset(16)])
    w2 = st.diff([cfg.THREAD.dst_offset(16)])
    self.assertEqual(len(w1), 1)
    self.assertEqual(len(w2), 1)
    # Branch join keeps agreeing bits and drops disagreeing bits
    st.diff([cfg.MATH.srca_fmt(cfg.DataFormat.FLOAT16_B), cfg.MATH.srcb_fmt(cfg.DataFormat.FLOAT16_B)])
    other = st.copy()
    st.diff([cfg.MATH.srcb_fmt(cfg.DataFormat.TF32)])
    st.join(other)
    self.assertEqual(st.diff([cfg.MATH.srca_fmt(cfg.DataFormat.FLOAT16_B)]), [])
    self.assertTrue(len(st.diff([cfg.MATH.srcb_fmt(cfg.DataFormat.FLOAT16_B)])) == 1)

  def test_config_state_thread_whole_word(self):
    st = cfg.ConfigState(role=1)
    insns = st.diff(cfg.mvmul_addr_sets(3))
    self.assertTrue(all(isinstance(w, tt.SetC16) for w in insns))
    self.assertEqual(st.diff(cfg.mvmul_addr_sets(3)), [])
    self.assertTrue(all(w.check_hw() is None for w in insns))

  def test_sfpu_nops_and_mop_repeat(self):
    # 2-cycle MAD writing L0 followed by unchecked reader SFPSWAP(L0, L1, mode=1) needs SFPNOP
    mad = tt.SFPMAD(a=0, b=1, c=2, dest=0)
    swp = tt.SFPSWAP(src=1, dest=0, mode=1)
    fixed = tt.insert_sfp_nops([mad, swp])
    self.assertEqual([w.op for w in fixed], [tt.TensixOp.SFPMAD, tt.TensixOp.SFPNOP, tt.TensixOp.SFPSWAP])
    # Cyclic check catches backedge hazard
    cyc = tt.insert_sfp_nops([swp, mad], cyclic=True)
    self.assertEqual(cyc[-1].op, tt.TensixOp.SFPNOP)
    # MOP repeat: 1-word, 2-word, and 4-word (REPLAY)
    c1, r1, e1 = tt.mop_repeat_words(8, [tt.MVMUL(addr_mod=4)])
    self.assertIsNotNone(c1); self.assertEqual(r1, []); self.assertEqual(e1[0].op, tt.TensixOp.MOP)
    c2, r2, e2 = tt.mop_repeat_words(8, [tt.MVMUL(addr_mod=4), tt.MVMUL(addr_mod=5)])
    self.assertIsNotNone(c2); self.assertEqual(r2, []); self.assertEqual(e2[0].op, tt.TensixOp.MOP)
    c4, r4, e4 = tt.mop_repeat_words(4, [tt.MVMUL(addr_mod=4), tt.MVMUL(addr_mod=5), tt.MVMUL(addr_mod=3), tt.MVMUL(addr_mod=6)])
    self.assertIsNotNone(c4); self.assertEqual(r4[0].op, tt.TensixOp.REPLAY); self.assertEqual(len(r4), 4)
    for w in (*r4, *e4): self.assertIsNone(w.check_hw())

  def test_renderer_and_image(self):
    from tinybh.helpers import Target
    from tinybh.renderer.tt import TTRenderer
    from tinybh.runtime.support.tt.program import Image
    self.assertNotIn("fp8e5m2", [d.name for d in TTRenderer(Target("TT")).supported_dtypes()])
    img = Image(138)
    pc = img.put(b"\x13\x00\x00\x00")
    self.assertGreaterEqual(len(img.binary((pc, pc, pc, pc, pc))), 64)

if __name__ == "__main__": unittest.main()
