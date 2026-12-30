"""Worker firmware service ABI, RV32 register allocation, and tail-call lowering tests."""
from __future__ import annotations

import struct

import pytest

from tinybh.asm import A0, A1, ARGS, Effect, RA, RInst, RV32Builder, S0, SAVED, SERVICES, SP, T1, ZERO, assemble_rv32
from tinybh.autogen.rv32 import jalr, rv_decode
from tinybh.runtime import abi
from tinybh.runtime.abi import Program
from tinybh.tools.disasm import disassemble


@pytest.mark.parametrize("addr,method,args", [
  (abi.FW_WAIT, "wait", (32, 1)),
  (abi.FW_ATOMIC, "atomic", (32, 45, 64)),
  (abi.FW_BCAST, "bcast", (32, 64, 45, 48, 1)),
  (abi.FW_MCAST, "mcast", (32, 64, 45, 48, 1, 128, 9)),
  (abi.FW_PUT, "put", (45, 32, 64, 16, 48, 1)),
  (abi.FW_SEND, "send", (45, 32, 64, 16, 48, 1)),
  (abi.FW_DMA, "dma", (32, 0, 64, 512, 48, 1, 0, 1, 0)),
  (abi.FW_EXCHANGE, "exchange", (32, 48, 16)),
], ids=["wait", "atomic", "bcast", "mcast", "put", "send", "dma", "exchange"])
def test_services(addr, method, args):
  b = RV32Builder()
  getattr(b.fw, method)(*args)
  assert b.insts[-1].service is SERVICES[addr]
  code, ops = assemble_rv32(b.insts)
  expected = (*args[:7], args[8]) if method == "dma" else args
  assert [(i.rd, i.imm) for i in ops[:-1]] == list(zip(ARGS, expected))
  assert code[-4:] == struct.pack("<I", jalr(0, 0, addr))
  assert ops[-1].service is SERVICES[addr]


def test_dma_2d_and_effects():
  b = RV32Builder()
  b.fw.dma(32, 0, 64, 512, rows=4, pitch=2048)
  _, ops = assemble_rv32(b.insts)
  assert [(i.rd, i.imm) for i in ops[:-1]] == list(zip(ARGS, (32, 0, 64, (4 << 20) | 512, 0, 0, 0, 2048)))
  assert Effect.LINK in SERVICES[abi.FW_EXCHANGE].effects
  assert Effect.LINK not in SERVICES[abi.FW_SEND].effects


def test_bad_call():
  with pytest.raises(ValueError, match="FW_ATOMIC takes 3"):
    assemble_rv32([RInst("call", imm=abi.FW_ATOMIC, args=(A0, A1))])
  with pytest.raises(ValueError, match="unknown firmware service"):
    assemble_rv32([RInst("call", imm=abi.WORKER_BASE)])
  fw = RV32Builder().fw
  with pytest.raises(TypeError): fw.dma("ptr", 0, 64, 512)
  with pytest.raises(ValueError): fw.dma(32, 0, 64, 512, rows=4, pitch=0)
  with pytest.raises(ValueError): fw.atomic(36, 12)
  with pytest.raises(ValueError): fw.atomic(32, 1 << 16)
  with pytest.raises(ValueError): fw.atomic(32, 12, response=36)


def test_tail_and_listing():
  b = RV32Builder()
  b.fw.drain()
  b.emit(RInst("ret"))
  code, ops = assemble_rv32(b.insts)
  assert len(code) == 8
  assert [i.op for i in ops] == ["mv", "tail"]
  ret = assemble_rv32([])[0]
  prog = Program.pack((code, ret, ret, ret, ret))
  src = disassemble(prog.image)[1]["src"]
  assert "tail FW_WAIT" in src
  assert "00000000" not in src


def test_saved_return():
  b = RV32Builder()
  b.fw.drain()
  b.emit(RInst("fence"))
  code, ops = assemble_rv32(b.insts)
  assert ops[0] == RInst("mv", SAVED[-1], RA)
  assert code[-4:] == struct.pack("<I", jalr(0, SAVED[-1].idx))
  assert not any(i.rs1 == SP for i in ops)
  b.fw.drain()
  _, ops = assemble_rv32(b.insts)
  assert ops[-2] == RInst("mv", RA, SAVED[-1])
  assert ops[-1].op == "tail"


def test_loop_liveness_and_far_branch():
  b = RV32Builder()
  carry = b.ld(S0, 0)
  b.emit(RInst("label", label="top"))
  b.st(S0, carry, 4)
  tmp = b.ld(S0, 8)
  b.words(*(0x13,) * 1024)
  b.emit(RInst("bne", rs1=tmp, rs2=ZERO, label="top"))
  code, ops = assemble_rv32(b.insts)
  first, second = (i.rd for i in ops if i.op == "lw")
  assert first != second
  branch, jump, _ = (rv_decode(w) for w in struct.unpack("<3I", code[-12:]))
  assert (branch[0], branch[1].imm) == ("beq", 8)
  assert (jump[0], jump[1].imm) == ("jal", -4 * (1024 + 3))


@pytest.mark.parametrize("count", [12, 17, 24])
def test_pressure(count):
  b = RV32Builder()
  vals = [b.ld(S0, 4 * i) for i in range(count)]
  b.fw.drain()
  for i, v in enumerate(vals): b.st(S0, v, 4 * i)
  _, ops = assemble_rv32(b.insts)
  saves = [i.rs2 for i in ops if i.op == "sw" and i.rs1 == SP]
  assert RInst("mv", S0, A0) in ops
  if count == 12: assert saves == []
  elif count == 17: assert saves == [RA]
  else:
    assert len(saves) > 1
    assert ops[0].imm % 16 == 0
    assert ops[0].imm == -ops[-2].imm
    assert ops[-3].rd == RA


def test_physical_sources():
  b = RV32Builder()
  b.fw.wait(A1, A0)
  b.fw.wait(T1, SAVED[-1])
  _, ops = assemble_rv32(b.insts)
  assert ops[0].rd != SAVED[-1]
  assert T1 not in [i.rd for i in ops]
  regs = {r: r for r in (A0, A1, T1, SAVED[-1], RA)}
  calls = []
  for i in ops:
    if i.op == "mv": regs[i.rd] = regs[i.rs1]
    if i.op in ("call", "tail"): calls.append((regs[A0], regs[A1]))
  assert calls == [(A1, A0), (T1, SAVED[-1])]
  assert regs[RA] == RA


def test_early_exit_and_spilled_link():
  b = RV32Builder()
  b.fw.wait(ZERO, ZERO)
  b.emit(RInst("beq", rs1=S0, rs2=ZERO, label="more"))
  b.emit(RInst("ret"))
  b.emit(RInst("label", label="more"))
  b.words(0x00000013)  # Opaque RV32 words may overwrite a saved register.
  b.fw.drain()
  _, ops = assemble_rv32(b.insts)
  for idx in [i for i, op in enumerate(ops) if op.op in ("ret", "tail")]:
    assert ops[idx - 2] == RInst("lw", RA, SP)
    assert ops[idx - 1] == RInst("addi", SP, SP, imm=16)
