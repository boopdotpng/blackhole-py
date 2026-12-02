"""Tiny raw RV32 helpers for hand-written test kernels (stand-in until the BHTPU assembler lands)."""
import struct
from compiler import isa

T1, T2 = 6, 7

def li(rd:int, value:int) -> list[int]:
  value &= 0xFFFFFFFF
  lo = (value & 0xFFF) - ((value & 0x800) << 1)
  hi = ((value - lo) >> 12) & 0xFFFFF
  return ([isa.lui(rd=rd, imm=hi)] if hi else []) + ([isa.addi(rd=rd, rs1=rd if hi else 0, imm=lo)] if lo or not hi else [])

def assemble(words:list[int]) -> bytes: return struct.pack(f"<{len(words)}I", *words)
