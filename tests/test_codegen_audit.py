"""Unit and integration tests for the Post-Codegen Assembly & Sync Auditor (audit_codegen.py).

Covers:
  1. Every Tensix hazard detector (positive + negative synthetic cases)
  2. Every Tensix perf detector (positive + negative synthetic cases)
  3. Every RV32 hazard & perf detector (positive + negative synthetic cases)
  4. Real tinybh kernels across micro-kernels, gdn, matmul_peak, d4drc,
     train_llama3, inkling, and qwen38 (asserting ZERO hazards)
  5. FileCheck-style golden codegen assertions on canonical micro-kernels

Pure CPU / offline compilation only — never touches /dev/tenstorrent.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parent
for p in (str(_TESTS_DIR), str(_REPO_ROOT)):
  if p not in sys.path:
    sys.path.insert(0, p)

os.environ.setdefault("TT_QUIET", "1")

import audit_codegen as ac
from tinybh import Tile, bfp8, bf16, dram, dst, exp, f16, f32, fpu, kernel, loop, noc, pack, sfpu, unpack
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.program import KERNEL_CTRL
from tinybh.kernel.asm import A0, A1, GP, GPR, RA, RInst, S0, S1, SP, T1, T2, ZERO
S2, T3, T4 = GPR[18], GPR[28], GPR[29]
from tinybh.kernel.ir import BRISC, MATH, NCRISC, PACK, UNPACK
from tinybh.kernel.streams import lower_kernel
from tinybh.kernel.sym import Const, Var
from tinybh.kernel.tensix import (
  TxConfig, TxConfigDyn, TxDrain, TxLoop, TxMopLoad, TxRecord,
  TxSfpuDrain, TxWhen, TxWord, tx,
)

W, S = tt.Wait, tt.Stall


def _cats(findings: list[ac.Finding], severity: str | None = None) -> list[str]:
  return [f.category for f in findings if severity is None or f.severity == severity]


class TestTensixHazardDetectors(unittest.TestCase):
  """Verify every Tensix hazard detector has zero false negatives and zero false positives."""

  def test_missing_sfpnop_straight_line(self):
    # SFPMAD writes L0 (2-cycle MAD); SFPIADD(mode=0) has unchecked read on dest=L0
    mad = tt.SFPMAD(a=1, b=2, c=3, dest=0, mode=0)
    iadd_bad = tt.SFPIADD(imm=0, src=1, dest=0, mode=0)
    iadd_other = tt.SFPIADD(imm=0, src=1, dest=2, mode=0)

    # Broken: missing SFPNOP
    fnds, _ = ac.audit_trisc(tx(mad, iadd_bad), MATH, "sfp_bad", check_local_sems=False)
    self.assertIn("missing_sfpnop", _cats(fnds, "hazard"))

    # Fixed: SFPNOP inserted
    fnds, _ = ac.audit_trisc(tx(mad, tt.SFPNOP(), iadd_bad), MATH, "sfp_ok", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

    # Fixed: STALLWAIT(SFPU) drains pipeline
    fnds, _ = ac.audit_trisc(tx(mad, tt.STALLWAIT(stall=S.SFPU, wait=W.SFPU), iadd_bad), MATH, "sfp_stall", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

    # Good: different register (no hazard)
    fnds, _ = ac.audit_trisc(tx(mad, iadd_other), MATH, "sfp_disjoint", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

  def test_missing_sfpnop_post_sfpconfig(self):
    cfg_op = tt.SFPCONFIG(target=4, imm=0, mode=0)
    load = tt.SFPLOAD(lreg=0, format=0, addr=0)
    fnds, _ = ac.audit_trisc(tx(cfg_op, load), MATH, "cfg_bad", check_local_sems=False)
    self.assertIn("missing_sfpnop", _cats(fnds, "hazard"))

    fnds, _ = ac.audit_trisc(tx(cfg_op, tt.SFPNOP(), load), MATH, "cfg_ok", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

  def test_missing_sfpnop_across_loop_backedge_and_when(self):
    v = Var("i", 0, 3, "loop")
    cond = Var("c", 0, 1, "param", slot=0)
    mad = tt.SFPMAD(a=1, b=2, c=3, dest=0, mode=0)
    iadd = tt.SFPIADD(imm=0, src=1, dest=0, mode=0)

    # Loop back-edge: iter k ends with SFPMAD(L0), iter k+1 starts with SFPIADD(L0)
    bad_loop = [TxLoop(v, 4, tx(iadd, mad))]
    fnds, _ = ac.audit_trisc(bad_loop, MATH, "loop_back_bad", check_local_sems=False)
    self.assertIn("missing_sfpnop", _cats(fnds, "hazard"))

    ok_loop = [TxLoop(v, 4, tx(iadd, mad, tt.SFPNOP()))]
    fnds, _ = ac.audit_trisc(ok_loop, MATH, "loop_back_ok", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

    # TxWhen exit/rejoin: SFPMAD inside may-skip branch followed by unchecked SFPIADD
    bad_when = [TxWhen(cond, tx(mad)), *tx(iadd)]
    fnds, _ = ac.audit_trisc(bad_when, MATH, "when_bad", check_local_sems=False)
    self.assertIn("missing_sfpnop", _cats(fnds, "hazard"))

    ok_when = [TxWhen(cond, tx(mad, tt.SFPNOP())), *tx(iadd)]
    fnds, _ = ac.audit_trisc(ok_when, MATH, "when_ok", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

  def test_missing_sfpnop_inside_mop_backedge(self):
    mad = tt.SFPMAD(a=1, b=2, c=3, dest=0, mode=0)
    iadd = tt.SFPIADD(imm=0, src=1, dest=0, mode=0)
    bad_tmpl = tt.mop_cfg_t1(1, 4, iadd, loop1=mad)
    fnds, _ = ac.audit_trisc([TxMopLoad(bad_tmpl), TxWord(tt.MOP(template=1))], MATH, "mop_sfp_bad", check_local_sems=False)
    self.assertIn("missing_sfpnop", _cats(fnds, "hazard"))

    # With SFPNOP inside replay
    rec = (int(iadd), int(mad))
    ok_tmpl = tt.mop_cfg_t1(4, 1, tt.SFPNOP(), start=tt.replay_exec(2, 0))
    fnds, _ = ac.audit_trisc([TxRecord(0, rec), TxMopLoad(ok_tmpl), TxWord(tt.MOP(template=1))], MATH, "mop_sfp_ok", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

  def test_missing_stallwait_dst_overlap_zeroacc_sempost(self):
    mvmul = tt.MVMUL(dst=0)
    sfpload = tt.SFPLOAD(lreg=0, format=0, addr=0)
    pacr = tt.PACR(rows=15, last=1)
    zeroacc = tt.ZEROACC(mode=1, fp32=1, where=0)
    sempost = tt.SEMPOST(sems=1)

    # 1. Overlapping dst_mask between MATH and SFPU -> hazard
    bad_ov = [TxWord(mvmul, dst_mask=0xFF), TxWord(sfpload, dst_mask=0x0F)]
    fnds, _ = ac.audit_trisc(bad_ov, MATH, "ov_bad", check_local_sems=False)
    self.assertIn("missing_stallwait", _cats(fnds, "hazard"))

    # Disjoint dst_mask -> NO hazard!
    ok_disj = [TxWord(mvmul, dst_mask=0x00FF), TxWord(sfpload, dst_mask=0xFF00)]
    fnds, _ = ac.audit_trisc(ok_disj, MATH, "ov_disjoint", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

    # Overlapping with STALLWAIT -> NO hazard!
    ok_stall = [TxWord(mvmul, dst_mask=0xFF), TxWord(tt.STALLWAIT(stall=S.SFPU, wait=W.MATH)), TxWord(sfpload, dst_mask=0x0F)]
    fnds, _ = ac.audit_trisc(ok_stall, MATH, "ov_stalled", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

    # 2. ZEROACC while SFPU or PACK0 busy -> hazard even with disjoint dst_mask
    bad_zero = [TxWord(sfpload, dst_mask=0xFF00), TxWord(zeroacc, dst_mask=0x00FF)]
    fnds, _ = ac.audit_trisc(bad_zero, MATH, "zero_bad", check_local_sems=False)
    self.assertIn("missing_stallwait", _cats(fnds, "hazard"))

    ok_zero = [TxWord(sfpload, dst_mask=0xFF00), TxWord(tt.STALLWAIT(stall=S.MATH, wait=W.SFPU)), TxWord(zeroacc, dst_mask=0x00FF)]
    fnds, _ = ac.audit_trisc(ok_zero, MATH, "zero_ok", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

    # 3. SEMPOST while units busy -> hazard
    bad_post = [TxWord(pacr, dst_mask=0xFF), TxWord(sempost)]
    fnds, _ = ac.audit_trisc(bad_post, PACK, "post_bad", check_local_sems=False)
    self.assertIn("missing_stallwait", _cats(fnds, "hazard"))

    ok_post = [TxWord(pacr, dst_mask=0xFF), TxWord(tt.STALLWAIT(stall=S.SYNC, wait=W.PACK0)), TxWord(sempost)]
    fnds, _ = ac.audit_trisc(ok_post, PACK, "post_ok", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

  def test_missing_mop_drain(self):
    tmpl1 = tt.mop_cfg_t1(1, 4, tt.NOP())
    tmpl2 = tt.mop_cfg_t1(1, 8, tt.NOP())
    rec = (int(tt.NOP()), int(tt.NOP()))

    # Missing TxDrain before TxMopLoad after MOP
    bad_load = [TxMopLoad(tmpl1), TxWord(tt.MOP(template=1)), TxMopLoad(tmpl2), TxWord(tt.MOP(template=1))]
    fnds, _ = ac.audit_trisc(bad_load, MATH, "drain_load_bad", check_local_sems=False)
    self.assertIn("missing_mop_drain", _cats(fnds, "hazard"))

    # Missing TxDrain before TxRecord after MOP
    bad_rec = [TxMopLoad(tmpl1), TxWord(tt.MOP(template=1)), TxRecord(0, rec)]
    fnds, _ = ac.audit_trisc(bad_rec, MATH, "drain_rec_bad", check_local_sems=False)
    self.assertIn("missing_mop_drain", _cats(fnds, "hazard"))

    # Missing TxDrain across loop back-edge
    v = Var("i", 0, 3, "loop")
    bad_loop = [TxLoop(v, 4, [TxMopLoad(tmpl1), TxWord(tt.MOP(template=1))])]
    fnds, _ = ac.audit_trisc(bad_loop, MATH, "drain_loop_bad", check_local_sems=False)
    self.assertIn("missing_mop_drain", _cats(fnds, "hazard"))

    # Fixed with TxDrain(8)
    ok_stream = [TxMopLoad(tmpl1), TxWord(tt.MOP(template=1)), TxDrain(8), TxRecord(0, rec), TxMopLoad(tmpl2), TxWord(tt.MOP(template=1))]
    fnds, _ = ac.audit_trisc(ok_stream, MATH, "drain_ok", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

  def test_illegal_hw_encoding(self):
    # Direct TxWord violations
    bad_words = [
      tt.PACR(flush=1, rows=15),
      tt.SETC16(word=0, value=1),
      tt.UNPACR(unpacker=1, ctx=2),
      tt.STALLWAIT(stall=S.MATH, wait=W.XMOV),
      tt.SFPLOAD(lreg=0, format=0, addr=1024),
      tt.MVMUL(dst=1024),
      tt.ZEROACC(mode=1, fp32=1, where=32),
    ]
    for w in bad_words:
      with self.subTest(word=str(w)):
        fnds, _ = ac.audit_trisc([TxWord(w)], MATH, "hw_bad", check_local_sems=False)
        self.assertIn("illegal_hw_encoding", _cats(fnds, "hazard"))

    # Invalid word inside TxRecord + overflow > 32 slots
    fnds, _ = ac.audit_trisc([TxRecord(0, (int(tt.PACR(flush=1)),))], PACK, "rec_bad", check_local_sems=False)
    self.assertIn("illegal_hw_encoding", _cats(fnds, "hazard"))
    fnds, _ = ac.audit_trisc([TxRecord(30, (int(tt.NOP()),) * 4)], MATH, "rec_ovf", check_local_sems=False)
    self.assertIn("illegal_hw_encoding", _cats(fnds, "hazard"))

    # Unrecorded REPLAY slots executed by MOP
    bad_mop = tt.mop_cfg_t1(4, 1, tt.NOP(), start=tt.replay_exec(3, 10))
    fnds, _ = ac.audit_trisc([TxMopLoad(bad_mop), TxWord(tt.MOP(template=1))], MATH, "mop_unrec", check_local_sems=False)
    self.assertIn("illegal_hw_encoding", _cats(fnds, "hazard"))

    # Valid depth=1 FP32 dst < 512 and BF16 dst < 1024 must NOT false-positive
    ok_depth1 = [
      TxWord(tt.RMWCIB3(mask=0x20, data=0x20, word=1)),  # fp32_dst_acc=1
      TxWord(tt.MVMUL(dst=320)),
      TxWord(tt.ZEROACC(mode=1, fp32=1, where=20)),
    ]
    fnds, _ = ac.audit_trisc(ok_depth1, MATH, "hw_depth1_ok", check_local_sems=False)
    self.assertEqual(_cats(fnds, "hazard"), [])

    # FP32 dst >= 512 IS a real hazard when fp32_dst_acc=1
    bad_fp32_ovf = [
      TxWord(tt.RMWCIB3(mask=0x20, data=0x20, word=1)),  # fp32_dst_acc=1
      TxWord(tt.MVMUL(dst=512)),
    ]
    fnds, _ = ac.audit_trisc(bad_fp32_ovf, MATH, "hw_fp32_ovf", check_local_sems=False)
    self.assertIn("illegal_hw_encoding", _cats(fnds, "hazard"))

  def test_sem_mismatch_local_and_cross_trisc(self):
    wait0 = tt.SEMWAIT(stall=S.MATH, sems=1, cond=tt.SemWait.STALL_ON_ZERO)
    get0 = tt.SEMGET(sems=1)
    post0 = tt.SEMPOST(sems=1)

    # Local wait with no init and no producer -> hazard
    fnds, _ = ac.audit_trisc(tx(wait0, get0), MATH, "sem_local_bad", check_local_sems=True)
    self.assertIn("sem_mismatch", _cats(fnds, "hazard"))

    # Cross-TRISC valid producer/consumer (firmware zeroes sem0 at boot) -> 0 hazards
    fnds = ac.audit_semaphores({UNPACK: [], MATH: tx(post0), PACK: tx(wait0, get0)}, "sem_cross_ok")
    self.assertEqual(fnds, [])

    # Cross-TRISC wait with no producer & no SEMINIT(>0) -> hazard
    fnds = ac.audit_semaphores({UNPACK: [], MATH: [], PACK: tx(wait0, get0)}, "sem_cross_bad")
    self.assertIn("sem_mismatch", _cats(fnds, "hazard"))

    # Malformed SEMINIT init > max -> hazard
    fnds = ac.audit_semaphores({UNPACK: tx(tt.SEMINIT(max=2, init=5, sems=1)), MATH: [], PACK: []}, "sem_init_bad")
    self.assertIn("sem_mismatch", _cats(fnds, "hazard"))


class TestTensixPerfDetectors(unittest.TestCase):
  """Verify every Tensix perf detector catches inefficiencies without false positives."""

  def test_unhoisted_cfg(self):
    v = Var("i", 0, 3, "loop")
    # Unlowered TxConfig inside loop -> perf
    bad = [TxLoop(v, 4, [TxConfig((cfg.MATH.fp32_dst_acc(1),)), TxWord(tt.MVMUL(dst=0))])]
    fnds, _ = ac.audit_trisc(bad, MATH, "cfg_unhoist", check_local_sems=False)
    self.assertIn("unhoisted_cfg", _cats(fnds, "perf"))

    # Lowered SETC16 inside loop -> perf
    bad_low = [TxLoop(v, 4, [TxWord(tt.SETC16(word=12, value=7)), TxWord(tt.MVMUL(dst=0))])]
    fnds, _ = ac.audit_trisc(bad_low, MATH, "setc16_unhoist", check_local_sems=False)
    self.assertIn("unhoisted_cfg", _cats(fnds, "perf"))

    # Mutated by CFGSHIFTMASK -> NOT loop-invariant (NO false positive!)
    ok_shift = [TxLoop(v, 4, [
      TxWord(tt.RMWCIB0(mask=0xFF, data=1, word=76)),
      TxWord(tt.CFGSHIFTMASK(keep_old=1, operation=3, mask_width=31, rotate=0, scratch=0, word=76)),
    ])]
    fnds, _ = ac.audit_trisc(ok_shift, UNPACK, "cfg_shift_ok", check_local_sems=False)
    self.assertNotIn("unhoisted_cfg", _cats(fnds, "perf"))

    # Loop-variant TxConfigDyn -> NOT loop-invariant (NO false positive!)
    ok_dyn = [TxLoop(v, 4, [TxConfigDyn(cfg.THREAD.dst_offset, (v & 1) * 256)])]
    fnds, _ = ac.audit_trisc(ok_dyn, MATH, "cfg_dyn_ok", check_local_sems=False)
    self.assertNotIn("unhoisted_cfg", _cats(fnds, "perf"))

  def test_redundant_cfg(self):
    bad = [
      TxConfig((cfg.MATH.fp32_dst_acc(1),)),
      TxConfig((cfg.MATH.fp32_dst_acc(1),)),
    ]
    fnds, _ = ac.audit_trisc(bad, MATH, "rcfg_bad", check_local_sems=False)
    self.assertIn("redundant_cfg", _cats(fnds, "perf"))

    bad_low = [
      TxWord(tt.SETC16(word=12, value=5)),
      TxWord(tt.SETC16(word=12, value=5)),
    ]
    fnds, _ = ac.audit_trisc(bad_low, MATH, "rcfg_low_bad", check_local_sems=False)
    self.assertIn("redundant_cfg", _cats(fnds, "perf"))

    # Changing value -> NO perf finding
    ok = [TxWord(tt.SETC16(word=12, value=5)), TxWord(tt.SETC16(word=12, value=6))]
    fnds, _ = ac.audit_trisc(ok, MATH, "rcfg_ok", check_local_sems=False)
    self.assertNotIn("redundant_cfg", _cats(fnds, "perf"))

  def test_redundant_stallwait(self):
    # Waiting on idle MATH unit
    bad_idle = [TxWord(tt.STALLWAIT(stall=S.SFPU, wait=W.MATH))]
    fnds, _ = ac.audit_trisc(bad_idle, MATH, "sw_idle", check_local_sems=False)
    self.assertIn("redundant_stallwait", _cats(fnds, "perf"))

    # Consecutive duplicate STALLWAITs
    bad_dup = [
      TxWord(tt.MVMUL(dst=0)),
      TxWord(tt.STALLWAIT(stall=S.SFPU, wait=W.MATH)),
      TxWord(tt.STALLWAIT(stall=S.SFPU, wait=W.MATH)),
    ]
    fnds, _ = ac.audit_trisc(bad_dup, MATH, "sw_dup", check_local_sems=False)
    self.assertIn("redundant_stallwait", _cats(fnds, "perf"))

    # Valid: waiting on SRCA_VLD (cross-TRISC bank valid) and THCON (after SETDMAREG)
    ok_valid = [
      TxWord(tt.STALLWAIT(stall=S.MATH, wait=W.SRCA_VLD)),
      TxWord(tt.SETDMAREG(half_reg=8, imm=1)),
      TxWord(tt.STALLWAIT(stall=S.CFG, wait=W.THCON)),
      TxWord(tt.WRCFG(gpr=4, word=76)),
    ]
    fnds, _ = ac.audit_trisc(ok_valid, UNPACK, "sw_valid", check_local_sems=False)
    self.assertNotIn("redundant_stallwait", _cats(fnds, "perf"))

  def test_redundant_sfpnop(self):
    load = tt.SFPLOAD(lreg=0, format=0, addr=0)
    store = tt.SFPSTORE(lreg=0, format=0, addr=0)

    # Unnecessary SFPNOP between SFPLOAD and SFPSTORE
    fnds, _ = ac.audit_trisc(tx(load, tt.SFPNOP(), store), MATH, "nop_bad", check_local_sems=False)
    self.assertIn("redundant_sfpnop", _cats(fnds, "perf"))

    # Necessary SFPNOP between SFPMAD and SFPIADD -> NO perf finding
    mad = tt.SFPMAD(a=1, b=2, c=3, dest=0, mode=0)
    iadd = tt.SFPIADD(imm=0, src=1, dest=0, mode=0)
    fnds, _ = ac.audit_trisc(tx(mad, tt.SFPNOP(), iadd), MATH, "nop_ok", check_local_sems=False)
    self.assertNotIn("redundant_sfpnop", _cats(fnds, "perf"))

    # Necessary SFPNOP under TxSfpuDrain -> NO perf finding
    fnds, _ = ac.audit_trisc([TxWord(load), TxSfpuDrain(2), *tx(tt.SFPNOP(), tt.SFPNOP(), store)], MATH, "nop_drain_ok", check_local_sems=False)
    self.assertNotIn("redundant_sfpnop", _cats(fnds, "perf"))

  def test_mop_load_replay_in_loop_and_fallback(self):
    v = Var("i", 0, 3, "loop")
    tmpl = tt.mop_cfg_t1(1, 4, tt.NOP())
    rec = (int(tt.NOP()), int(tt.NOP()))

    in_loop = [TxLoop(v, 4, [TxDrain(8), TxRecord(0, rec), TxMopLoad(tmpl), TxWord(tt.MOP(template=1))])]
    fnds, m = ac.audit_trisc(in_loop, MATH, "mop_in_loop", check_local_sems=False)
    self.assertIn("replay_reload_in_loop", _cats(fnds, "perf"))
    self.assertIn("mop_load_in_loop", _cats(fnds, "perf"))
    self.assertEqual(m["replay_reloads_in_loops"], 1)
    self.assertEqual(m["mop_loads_in_loops"], 1)

    # Fixed-word loop >= 4 total words left un-MOPped -> mop_fallback
    fallback = [TxLoop(v, 4, tx(tt.MVMUL(dst=0), tt.MVMUL(dst=8)))]
    fnds, m = ac.audit_trisc(fallback, MATH, "mop_fb", check_local_sems=False)
    self.assertIn("mop_fallback", _cats(fnds, "perf"))
    self.assertEqual(m["mop_fallbacks"], 1)


class TestRV32Detectors(unittest.TestCase):
  """Verify every RV32 hazard & perf detector on synthetic RInst streams."""

  def test_rv32_licm_li_lw_arith(self):
    # Bad loop: li PC_BUF, lw kernarg (S0), lw CORE_ID, pure addi on invariant reg
    bad_insts = [
      RInst("addi", rd=S1, rs1=ZERO, imm=0),
      RInst("li", rd=S2, imm=8),
      RInst("label", label="loop_0"),
      RInst("li", rd=T1, imm=cfg.PC_BUF),              # rv32_licm_li
      RInst("lw", rd=T2, rs1=S0, imm=16),              # rv32_licm_lw (kernarg)
      RInst("lw", rd=T3, rs1=ZERO, imm=cfg.CORE_ID),   # rv32_licm_lw (CORE_ID)
      RInst("addi", rd=T4, rs1=S2, imm=4),             # rv32_licm_arith
      RInst("addi", rd=S1, rs1=S1, imm=1),             # loop-variant IV (must NOT flag)
      RInst("blt", rs1=S1, rs2=S2, label="loop_0"),
      RInst("ret"),
    ]
    fnds, m = ac.audit_rv32(bad_insts, MATH, "rv_licm_bad")
    cats = _cats(fnds, "perf")
    self.assertIn("rv32_licm_li", cats)
    self.assertIn("rv32_licm_lw", cats)
    self.assertIn("rv32_licm_arith", cats)
    self.assertEqual(m["loop_invariant_li"], 1)
    self.assertEqual(m["loop_invariant_lw"], 2)

    # Good loop: all hoisted above loop_0; volatile sync counter load inside loop is NOT flagged
    ok_insts = [
      RInst("li", rd=T1, imm=cfg.PC_BUF),
      RInst("lw", rd=T2, rs1=S0, imm=16),
      RInst("lw", rd=T3, rs1=ZERO, imm=cfg.CORE_ID),
      RInst("li", rd=S2, imm=8),
      RInst("addi", rd=T4, rs1=S2, imm=4),
      RInst("addi", rd=S1, rs1=ZERO, imm=0),
      RInst("label", label="loop_0"),
      RInst("lw", rd=A0, rs1=ZERO, imm=KERNEL_CTRL),   # volatile sync counter -> OK!
      RInst("add", rd=A1, rs1=S1, rs2=T4),             # depends on IV S1 -> OK!
      RInst("addi", rd=S1, rs1=S1, imm=1),
      RInst("blt", rs1=S1, rs2=S2, label="loop_0"),
      RInst("ret"),
    ]
    fnds, m = ac.audit_rv32(ok_insts, MATH, "rv_licm_ok")
    self.assertEqual(fnds, [])
    self.assertEqual(m["loop_invariant_li"], 0)
    self.assertEqual(m["loop_invariant_lw"], 0)

  def test_rv32_duplicates_and_dma_sw(self):
    bad = [
      RInst("fence"),
      RInst("fence"),                                  # redundant_fence
      RInst("mv", rd=T1, rs1=T1),                      # redundant_mv
      RInst("li", rd=T2, imm=12345),
      RInst("li", rd=T3, imm=12345),                   # redundant_li
      RInst("sw", rs1=ZERO, rs2=T2, imm=KERNEL_CTRL),
      RInst("call", imm=cfg.FW_STREAM),
      RInst("sw", rs1=ZERO, rs2=T2, imm=KERNEL_CTRL),  # redundant_dma_sw
      RInst("ret"),
    ]
    fnds, m = ac.audit_rv32(bad, BRISC, "rv_dup_bad", dma_desc_range=(KERNEL_CTRL, KERNEL_CTRL + 80))
    cats = _cats(fnds, "perf")
    self.assertIn("redundant_fence", cats)
    self.assertIn("redundant_mv", cats)
    self.assertIn("redundant_li", cats)
    self.assertIn("redundant_dma_sw", cats)
    self.assertEqual(m["redundant_fences"], 1)

  def test_rv32_code_size_and_spills(self):
    # Prologue/epilogue SP saves must NOT count as spills; body SP load/store MUST count
    with_spill = [
      RInst("addi", rd=SP, rs1=SP, imm=-16),
      RInst("sw", rs1=SP, rs2=RA, imm=0),
      RInst("sw", rs1=SP, rs2=S1, imm=4),
      RInst("sw", rs1=SP, rs2=T1, imm=8),   # spill #1
      RInst("lw", rd=T2, rs1=SP, imm=8),    # spill #2
      RInst("lw", rd=S1, rs1=SP, imm=4),
      RInst("lw", rd=RA, rs1=SP, imm=0),
      RInst("addi", rd=SP, rs1=SP, imm=16),
      RInst("ret"),
    ]
    fnds, m = ac.audit_rv32(with_spill, MATH, "rv_spill")
    self.assertEqual(m["spills"], 2)
    self.assertEqual(_cats(fnds, "hazard"), [])

    # Size > 28 KiB -> warning (perf); > 32 KiB -> hazard
    fnds_warn, _ = ac.audit_rv32([RInst("ret")], MATH, "sz_warn", code_bytes=29 * 1024)
    self.assertIn("code_size_warning", _cats(fnds_warn, "perf"))
    self.assertEqual(_cats(fnds_warn, "hazard"), [])

    fnds_ovf, _ = ac.audit_rv32([RInst("ret")], MATH, "sz_ovf", code_bytes=33 * 1024)
    self.assertIn("code_size_overflow", _cats(fnds_ovf, "hazard"))


class TestRealKernelAudits(unittest.TestCase):
  """Audit representative real tinybh kernels offline and assert ZERO hazards."""

  def test_micro_kernels_zero_hazards(self):
    @kernel(cores=1)
    def simple_matmul(a: Tile[bf16, 8, 4], b: Tile[bf16, 8, 4]):
      out = dram.alloc(Tile[f32, 4, 4])
      acc = dst.alloc(Tile[f32, 4, 4], 0.)
      for k in loop(8):
        fpu.mvmul(acc, unpack.b(noc.read(a[k], stages=2)), unpack.a(noc.read(b[k], stages=2)))
      noc.write(pack(acc), to=out)
      return out

    @kernel(cores=1)
    def sfpu_chain(x: Tile[f32, 4]):
      out = dram.alloc(Tile[f32, 4])
      v = unpack.dst(noc.read(x))
      y = exp(v * 2.0 + 1.0)
      noc.write(pack(y), to=out)
      return out

    @kernel(cores=1)
    def bfp8_cfgshiftmask(a: Tile[bfp8, 8, 4], b: Tile[bfp8, 8, 4]):
      la, lb = noc.read(a), noc.read(b)
      out = dram.alloc(Tile[bf16, 4, 4])
      acc = dst.alloc(Tile[f32, 4, 4], 0.)
      for k in loop(8):
        fpu.mvmul(acc, unpack.b(la[k]), unpack.a(lb[k]), fidelity=1)
      noc.write(pack(acc, dtype=bf16), to=out)
      return out

    for name, fn in (("simple_matmul", simple_matmul), ("sfpu_chain", sfpu_chain), ("bfp8_cfgshiftmask", bfp8_cfgshiftmask)):
      with self.subTest(kernel=name):
        res = ac.audit_kernel(fn.trace(), name=name)
        self.assertEqual(res.hazards, [], f"unexpected hazards in {name}: {[f.fmt() for f in res.hazards]}")

  def test_golden_micro_kernel_codegen(self):
    """FileCheck-style golden codegen assertions on a tight canonical FPU inner loop."""
    @kernel(cores=1)
    def tight_gemm(a: Tile[bf16, 8, 4], b: Tile[bf16, 8, 4]):
      la, lb = noc.read(a), noc.read(b)
      out = dram.alloc(Tile[bf16, 4, 4])
      acc = dst.alloc(Tile[f32, 4, 4], 0.)
      for k in loop(8):
        fpu.mvmul(acc, unpack.b(la[k]), unpack.a(lb[k]), fidelity=2)
      noc.write(pack(acc, dtype=bf16), to=out)
      return out

    res = ac.audit_kernel(tight_gemm.trace(), name="tight_gemm")
    self.assertEqual(res.hazards, [])
    # Inner k-loop must compress cleanly into MOP/REPLAY with zero fallbacks and zero reloads
    self.assertEqual(res.metrics["mop_fallbacks"], 0)
    self.assertEqual(res.metrics["replay_reloads_in_loops"], 0)
    self.assertEqual(res.metrics["mop_loads_in_loops"], 0)
    # Configs must be hoisted out of the tight inner k-loop
    self.assertEqual(res.metrics["inner_loop_cfg_writes"], 0)
    self.assertNotIn("unhoisted_cfg", _cats(res.perfs, "perf"))
    # Zero duplicate fences, self-moves, or stack spills
    self.assertEqual(res.metrics["redundant_fences"], 0)
    self.assertNotIn("redundant_mv", _cats(res.perfs, "perf"))
    self.assertEqual(res.metrics["spills"], 0)
    # Tight image footprint (< 4 KiB) and tight inner loop (0 residual RV32 loop insts when MOPped)
    self.assertLess(res.metrics["code_bytes"], 4096)
    self.assertLessEqual(res.metrics["inner_loop_rv32_insts"], 8)

  def test_canonical_example_suites_zero_hazards(self):
    """Audit representative real kernels from gdn, matmul_peak, d4drc, train_llama3, inkling, qwen38."""
    # 1. gdn
    from examples.gdn import gdn_step_sfpu
    res = ac.audit_kernel(gdn_step_sfpu.trace(), name="gdn:gdn_step_sfpu")
    self.assertEqual(res.hazards, [], [f.fmt() for f in res.hazards])

    # 2. matmul_peak (fp16 HiFi4 + bfp8 LoFi/HiFi2)
    from examples import matmul_peak as mp
    for c in (mp.CONFIGS[0], mp.CONFIGS[5], mp.CONFIGS[7]):
      sa = Tile[c.in_dtype, mp.ROWS, mp.RM, mp.KT, 4]
      sb = Tile[c.in_dtype, mp.COLS, mp.RN, mp.KT, 4]
      sc = Tile[c.out_dtype, mp.WORKERS, mp.RM, mp.RN, 4, 4]
      ir = mp.matmul_peak.trace(
        sa, sb, sc, slab=c.slab, slab_last=c.slab_last,
        b_stages=c.b_stages, a_stages=c.a_stages, fidelity=c.fidelity, write_c=True,
      )
      res = ac.audit_kernel(ir, name=f"matmul_peak:{c.name}")
      self.assertEqual(res.hazards, [], [f.fmt() for f in res.hazards])

    # 3. d4drc (all kernels in offline trace)
    from examples.d4drc import D4DRCBlackhole
    g_d4 = D4DRCBlackhole.trace_offline(H=10, W=10, phases=2, fast_sfpu=False)
    for label, ir in ac._unique_graph_kernels([g_d4], "d4drc"):
      with self.subTest(kernel=label):
        res = ac.audit_kernel(ir, name=label)
        self.assertEqual(res.hazards, [], [f.fmt() for f in res.hazards])

    # 4. train_llama3 (representative forward/backward/opt kernels)
    from examples.train_llama3 import LLAMA3_TINY, Llama3Trainer
    g_ll = Llama3Trainer(cfg=LLAMA3_TINY, bs=2, seq_len=64, wd=0.01, chunk_tiles=4, fused_opt=True, offline=True).trace_offline()
    ll_pick = {"rmsnorm_fwd", "rope_apply", "attn_fwd", "swiglu_fwd", "gemm_4x4", "adam_step"}
    seen_ll = set()
    for label, ir in ac._unique_graph_kernels([g_ll], "train_llama3"):
      if ir.name in ll_pick and ir.name not in seen_ll:
        seen_ll.add(ir.name)
        with self.subTest(kernel=label):
          res = ac.audit_kernel(ir, name=label)
          self.assertEqual(res.hazards, [], [f.fmt() for f in res.hazards])
    self.assertEqual(seen_ll, ll_pick)

    # 5. inkling (representative decode kernels)
    from examples.inkling import Inkling2Mini
    body_g, head_g, _ = Inkling2Mini.trace_offline(max_ctx=1024, compile_kernels=False, tp=1)
    ink_pick = {"embed", "qkv_project", "kv_attend", "route_topk8", "moe_down", "unembed"}
    seen_ink = set()
    for label, ir in ac._unique_graph_kernels([body_g, head_g], "inkling"):
      if ir.name in ink_pick and ir.name not in seen_ink:
        seen_ink.add(ir.name)
        with self.subTest(kernel=label):
          res = ac.audit_kernel(ir, name=label)
          self.assertEqual(res.hazards, [], [f.fmt() for f in res.hazards])
    self.assertEqual(seen_ink, ink_pick)

    # 6. qwen38 (representative decode + prefill kernels)
    from examples.qwen38 import Qwen38
    dec_g, pre_gs, _ = Qwen38.trace_offline(tp=1, slots=1, max_ctx=4096, prefill_buckets=(64,))
    q_pick = {"gdn_decode", "attn_decode", "qk_rope_decode", "gdn_conv_prefill", "attn_prefill"}
    seen_q = set()
    for label, ir in ac._unique_graph_kernels([dec_g, *pre_gs.values()], "qwen38"):
      if ir.name in q_pick and ir.name not in seen_q:
        seen_q.add(ir.name)
        with self.subTest(kernel=label):
          res = ac.audit_kernel(ir, name=label)
          self.assertEqual(res.hazards, [], [f.fmt() for f in res.hazards])
    self.assertEqual(seen_q, q_pick)

  def test_tinybh_check_hw_full_dst_bounds(self):
    """Verify tinybh/hw/tensix.py check_hw() accepts legal depth=1/16-bit full-Dst encodings and rejects OOB."""
    self.assertIsNone(tt.MVMUL(dst=256).check_hw())
    self.assertIsNone(tt.MOVB2D(dst=336).check_hw())
    self.assertIsNone(tt.MOVA2D(dst=512).check_hw())
    self.assertIsNone(tt.ZEROACC(mode=1, fp32=1, where=16).check_hw())
    self.assertIsNone(tt.ZEROACC(mode=1, fp32=0, where=63).check_hw())
    self.assertIsNotNone(tt.MVMUL(dst=1024).check_hw())
    self.assertIsNotNone(tt.MOVB2D(dst=1024).check_hw())
    self.assertIsNotNone(tt.MOVA2D(dst=1024).check_hw())
    self.assertIsNotNone(tt.ZEROACC(mode=1, fp32=1, where=32).check_hw())
    self.assertIsNotNone(tt.ZEROACC(mode=1, fp32=0, where=64).check_hw())


if __name__ == "__main__":
  unittest.main()
