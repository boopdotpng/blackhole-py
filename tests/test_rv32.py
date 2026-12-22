"""Unit tests for tinygrad/renderer/rv32.py (ISARenderer subclass, regalloc, inline words, calls, branch relaxation)."""
import struct, unittest
from tinybh.dtype import AddrSpace, dtypes
from tinybh.compiler import rv32
from tinybh.compiler.rv32 import FENCE, RV32Renderer, RVOps, fw_call, inline_words, mem_ld, mem_st, push_word, rodata
from tinybh.hw import cfg, tensix as tt
from tinybh.ir.ops import AxisType, Ops, UOp

def _words(blob:bytes) -> list[int]: return list(struct.unpack(f"<{len(blob) // 4}I", blob))

class TestRV32Renderer(unittest.TestCase):
  def test_boot_jal_encoding(self):
    # Used by ops_tt.py boot sequence: jal x0, 0x200 -> 0x2000006f
    self.assertEqual(rv32.jal(rd=0, imm=0x200), 0x2000006F)
    self.assertEqual(rv32.jal(rd=0, imm=0x2200), 0x2000206F)

  def test_inline_words_and_push_word(self):
    ren = RV32Renderer()
    t0 = tt.inline(int(tt.NOP()))
    t1 = tt.inline(int(tt.SETRWC(mask=15)))
    dyn = UOp.const(0x12345678, dtypes.int32)
    blob = ren.assemble([inline_words((t0, t1)), push_word(dyn)], tp_base=cfg.INSTRN_BUF)
    ws = _words(blob)
    # Must contain both inline Tensix words verbatim, TP setup (lui tp, 0xffe40), sw to 0(tp), and ret
    self.assertIn(t0, ws)
    self.assertIn(t1, ws)
    self.assertIn(rv32.lui(4, 0xFFE40), ws)
    self.assertEqual(ws[-1], rv32.jalr(0, 1, 0))

  def test_value_used_after_a_gate(self):
    # core_y is read in the gate's body and after it: the load has to come before the branch
    x, y = (UOp.special(n, f"core_{a}").cast(dtypes.int32) for n,a in ((14, "x"), (10, "y")))
    r = UOp.range(x, 0, AxisType.IF, dtype=dtypes.int32)
    ws = _words(RV32Renderer().assemble([r, mem_st(0x100, y), UOp(Ops.NOOP).end(r), mem_st(0x104, y)],
                                        special={"core_x": cfg.CORE_X, "core_y": cfg.CORE_Y}))
    load, branch = next(i for i,w in enumerate(ws) if w >> 20 == cfg.CORE_Y and w & 0x7F == 3), next(i for i,w in enumerate(ws) if w & 0x7F == 0x63)
    self.assertLess(load, branch)

  def test_loads_run_again(self):
    # two waits on one register are two loads, though they are the same UOp
    wait = UOp.ins(RVOps.ANDI, (mem_ld(0x100), UOp.cconst(0, dtypes.int32)), dtypes.uint32)
    ws = _words(RV32Renderer().assemble([wait, FENCE, wait]))
    self.assertEqual(sum(w & 0x7F == 3 for w in ws), 2)

  def test_loop_and_gp_relative_mem(self):
    ren = RV32Renderer()
    r = UOp.range(8, 0, dtype=dtypes.int32)
    ctrl_addr = 0x3600
    body = [mem_st(ctrl_addr, r + UOp.const(1, dtypes.int32)), inline_words((tt.inline(int(tt.MVMUL(addr_mod=4))),))]
    blob = ren.assemble([r, *body, UOp(Ops.NOOP).end(r)], gp_base=ctrl_addr + 0x800)
    ws = _words(blob)
    # GP loaded once (0x3e00 -> lui gp, 4; addi gp, gp, -512) and store uses gp (rs1=3)
    self.assertTrue(any((w & 0x7F) == 0x23 and ((w >> 15) & 31) == 3 for w in ws))
    # Loop has a conditional branch and a backward jump
    self.assertTrue(any((w & 0x7F) == 0x63 for w in ws))
    self.assertTrue(any((w & 0x7F) == 0x6F for w in ws))

  def test_fw_call_and_rodata(self):
    ren = RV32Renderer()
    ro: dict[bytes, int] = {}
    def put_ro(data:bytes) -> int:
      return ro.setdefault(data, 0x1000200 + 32 * len(ro))
    desc = rodata(struct.pack("<5I", 512, 16, 1024, 512, cfg.NO_LIMIT))
    c = fw_call(cfg.FW_DMA2D, UOp.const(0x10000, dtypes.int32), desc, UOp.const(0x20000, dtypes.int32))
    blob = ren.assemble([c, FENCE], base=0x1000040, put_rodata=put_ro)
    ws = _words(blob)
    # Calls FW_DMA2D directly via jalr ra, zero, 0x204 and emits auipc for rodata
    self.assertIn(rv32.jalr(1, 0, cfg.FW_DMA2D), ws)
    self.assertTrue(any((w & 0x7F) == 0x17 for w in ws))
    self.assertIn(rv32.fence(), ws)
    self.assertEqual(len(ro), 1)

  def test_branch_relaxation_over_4kb(self):
    ren = RV32Renderer()
    r = UOp.range(UOp.special(14, "core_x"), 0, AxisType.IF, dtype=dtypes.int32)
    # 1200 inline words = 4800 bytes > 4094 signed 13-bit branch limit
    big = inline_words(tuple(tt.inline(int(tt.NOP())) for _ in range(1200)))
    blob = ren.assemble([r, big, UOp(Ops.NOOP).end(r)], special={"core_x": cfg.CORE_X})
    ws = _words(blob)
    # Relaxed branch emits inverted branch (+8) followed by jal x0, target: lw(1) + bne(1) + jal(1) + 1200 + ret(1) = 1204
    self.assertTrue(any((w & 0x7F) == 0x63 and (((w >> 8) & 0xF) << 1) == 8 for w in ws))
    self.assertEqual(len(ws), 1204)

  def test_poll_backedge_and_spills(self):
    ren = RV32Renderer()
    # Force >17 live registers across a firmware call to exercise LinearScanRegallocContext spilling
    vals = [mem_ld(0x10000 + 4 * i) for i in range(22)]
    acc = vals[0]
    for v in vals[1:]: acc = acc + v
    loop = UOp.range(UOp(Ops.NOOP), 99, dtype=dtypes.void)
    polled = mem_ld(0x3600)
    stream = [loop, FENCE, polled, UOp(Ops.NOOP).backedge(loop, polled.ne(UOp.const(1, dtypes.uint32))),
              *vals, fw_call(cfg.FW_WAIT, 0, 0), mem_st(0x3604, acc)]
    blob = ren.assemble(stream)
    ws = _words(blob)
    # Stack frame allocated (sp decremented at entry and restored before ret)
    self.assertEqual((ws[0] & 0x7F), 0x13)  # addi sp, sp, -frame
    self.assertEqual(((ws[0] >> 7) & 31), 2)  # rd == sp
    self.assertEqual(ws[-1], rv32.jalr(0, 1, 0))

  def test_argument_registers_between_calls(self):
    # 22 values at once take more than what a call leaves alone, but none is live across one: no spill. Those that are don't get a0 to a7
    vals = [mem_ld(0x10000 + 4 * i) for i in range(22)]
    acc = vals[0]
    for v in vals[1:]: acc = acc + v
    call = fw_call(cfg.FW_WAIT, 0, 0)
    ws = _words(RV32Renderer().assemble([call, *vals, mem_st(0x3604, acc), call]))
    stored = [w for w in ws if w & 0x7F == 0x23 and (w >> 15) & 31 == 2]
    saved = [w for w in stored if (w >> 20) & 31 in (1, 8, 9, *range(18, 28))]
    self.assertEqual(len(stored), len(saved))

  def test_kernarg_global_and_alu_params(self):
    p_buf = UOp.param(0, dtypes.float32, 256, addrspace=AddrSpace.GLOBAL)
    p_pos = UOp.param(1, dtypes.int32, (), addrspace=AddrSpace.ALU)
    ws = _words(RV32Renderer().assemble([fw_call(cfg.FW_DMA, p_buf, p_pos * 1024, 0x20000, 1024, 0, 0)], kernargs={0: 0, 1: 8}))
    # S0 saved from a0, ADDI(S0, 0) for global ptr, LW(S0, 8) for ALU scalar
    self.assertTrue(any((w & 0x7F) == 0x03 and ((w >> 15) & 31) == 8 and (w >> 20) == 8 for w in ws))
    self.assertTrue(any((w & 0x7F) == 0x13 and ((w >> 15) & 31) == 8 and (w >> 20) == 0 for w in ws))

if __name__ == "__main__": unittest.main()
