import struct, unittest
from tinybh.autogen.rv32 import jalr
from tinybh.asm import A0, A1, ARGS, Effect, RA, RInst, RV32Builder, S0, SAVED, SERVICES, SP, T1, ZERO, assemble_rv32
from tinybh.runtime import Program, abi
from tinybh.tools.disasm import disassemble

class TestWorkerABI(unittest.TestCase):
  def test_services(self):
    for addr, method, args in (
      (abi.FW_WAIT, "wait", (32, 1)),
      (abi.FW_ATOMIC, "atomic", (32, 45, 7, 64)),
      (abi.FW_BCAST, "bcast", (32, 64, 45, 48, 1)),
      (abi.FW_SEND, "send", (45, 32, 64, 16, 48, 1)),
      (abi.FW_STREAM, "stream", (32, 2)),
      (abi.FW_EXCHANGE, "exchange", (32, 48, 16, 2, 64)),
    ):
      with self.subTest(method=method):
        b = RV32Builder()
        getattr(b.fw, method)(*args)
        self.assertIs(b.insts[-1].service, SERVICES[addr])
        code, ops = assemble_rv32(b.insts)
        self.assertEqual([(i.rd, i.imm) for i in ops[:-1]], list(zip(ARGS, args)))
        self.assertEqual(code[-4:], struct.pack("<I", jalr(0, 0, addr)))
        self.assertIs(ops[-1].service, SERVICES[addr])
    self.assertIn(Effect.LINK, SERVICES[abi.FW_EXCHANGE].effects)
    self.assertNotIn(Effect.LINK, SERVICES[abi.FW_SEND].effects)

  def test_bad_call(self):
    with self.assertRaisesRegex(ValueError, "FW_ATOMIC takes 4"):
      assemble_rv32([RInst("call", imm=abi.FW_ATOMIC, args=(A0, A1))])
    with self.assertRaisesRegex(ValueError, "unknown firmware service"):
      assemble_rv32([RInst("call", imm=abi.WORKER_BASE)])
    fw = RV32Builder().fw
    with self.assertRaises(TypeError): fw.stream("desc")
    with self.assertRaises(ValueError): fw.atomic(33, 12)
    with self.assertRaises(ValueError): fw.atomic(32, 1 << 16)
    with self.assertRaises(ValueError): fw.atomic(32, 12, response=36)

  def test_tail_and_listing(self):
    b = RV32Builder()
    b.fw.drain()
    b.emit(RInst("ret"))
    code, ops = assemble_rv32(b.insts)
    self.assertEqual(len(code), 8)
    self.assertEqual([i.op for i in ops], ["mv", "tail"])
    ret = assemble_rv32([])[0]
    prog = Program.pack((code, ret, ret, ret, ret))
    src = disassemble(prog.image)[1]["src"]
    self.assertIn("tail FW_WAIT", src)
    self.assertNotIn("00000000", src)

  def test_saved_return(self):
    b = RV32Builder()
    b.fw.drain()
    b.emit(RInst("fence"))
    code, ops = assemble_rv32(b.insts)
    self.assertEqual(ops[0], RInst("mv", SAVED[-1], RA))
    self.assertEqual(code[-4:], struct.pack("<I", jalr(0, SAVED[-1].idx)))
    self.assertFalse(any(i.rs1 == SP for i in ops))
    b.fw.drain()
    _, ops = assemble_rv32(b.insts)
    self.assertEqual(ops[-2], RInst("mv", RA, SAVED[-1]))
    self.assertEqual(ops[-1].op, "tail")

  def test_loop_liveness_and_far_branch(self):
    from tinybh.autogen.rv32 import rv_decode

    b = RV32Builder()
    carry = b.ld(S0, 0)
    b.emit(RInst("label", label="top"))
    b.st(S0, carry, 4)
    tmp = b.ld(S0, 8)
    b.words(*(0x13,) * 1024)
    b.emit(RInst("bne", rs1=tmp, rs2=ZERO, label="top"))
    code, ops = assemble_rv32(b.insts)
    first, second = (i.rd for i in ops if i.op == "lw")
    self.assertNotEqual(first, second)
    branch, jump, _ = (rv_decode(w) for w in struct.unpack("<3I", code[-12:]))
    self.assertEqual((branch[0], branch[1].imm), ("beq", 8))
    self.assertEqual((jump[0], jump[1].imm), ("jal", -4 * (1024 + 3)))

  def test_pressure(self):
    for count in (12, 17, 24):
      b = RV32Builder()
      vals = [b.ld(S0, 4*i) for i in range(count)]
      b.fw.drain()
      for i, v in enumerate(vals): b.st(S0, v, 4*i)
      _, ops = assemble_rv32(b.insts)
      saves = [i.rs2 for i in ops if i.op == "sw" and i.rs1 == SP]
      self.assertIn(RInst("mv", S0, A0), ops)
      if count == 12: self.assertEqual(saves, [])
      if count == 17: self.assertEqual(saves, [RA])
      if count == 24:
        self.assertGreater(len(saves), 1)
        self.assertEqual(ops[0].imm % 16, 0)
        self.assertEqual(ops[0].imm, -ops[-2].imm)
        self.assertEqual(ops[-3].rd, RA)

  def test_physical_sources(self):
    b = RV32Builder()
    b.fw.wait(A1, A0)
    b.fw.wait(T1, SAVED[-1])
    _, ops = assemble_rv32(b.insts)
    self.assertNotEqual(ops[0].rd, SAVED[-1])
    self.assertNotIn(T1, [i.rd for i in ops])
    regs = {r:r for r in (A0, A1, T1, SAVED[-1], RA)}
    calls = []
    for i in ops:
      if i.op == "mv": regs[i.rd] = regs[i.rs1]
      if i.op in ("call", "tail"): calls.append((regs[A0], regs[A1]))
    self.assertEqual(calls, [(A1, A0), (T1, SAVED[-1])])
    self.assertEqual(regs[RA], RA)

  def test_early_exit_and_spilled_link(self):
    b = RV32Builder()
    b.fw.wait(ZERO, ZERO)
    b.emit(RInst("beq", rs1=S0, rs2=ZERO, label="more"))
    b.emit(RInst("ret"))
    b.emit(RInst("label", label="more"))
    b.words(0x00000013)  # Opaque RV32 words may overwrite a saved register.
    b.fw.drain()
    _, ops = assemble_rv32(b.insts)
    for idx in [i for i, op in enumerate(ops) if op.op in ("ret", "tail")]:
      self.assertEqual(ops[idx-2], RInst("lw", RA, SP))
      self.assertEqual(ops[idx-1], RInst("addi", SP, SP, imm=16))

if __name__ == "__main__": unittest.main()
