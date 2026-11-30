"""Tiny raw RV32 helpers for hand-written test kernels (stand-in until the BHTPU assembler lands)."""
import struct
from hw import isa

RA, T1, T2, A0 = 1, 6, 7, 10

def li(rd:int, value:int) -> list[int]:
  value &= 0xFFFFFFFF
  lo = (value & 0xFFF) - ((value & 0x800) << 1)
  hi = ((value - lo) >> 12) & 0xFFFFF
  return ([isa.lui(rd=rd, imm=hi)] if hi else []) + ([isa.addi(rd=rd, rs1=rd if hi else 0, imm=lo)] if lo or not hi else [])

def call(fn:int, *args:int) -> list[int]:
  """Call a resident firmware function (fw.FN_*) through the low-memory jump table with args in a0..a7."""
  return [*(w for i, a in enumerate(args) for w in li(A0 + i, a)), isa.jalr(rd=RA, rs1=0, imm=fn)]

def assemble(words:list[int]) -> bytes: return struct.pack(f"<{len(words)}I", *words)
