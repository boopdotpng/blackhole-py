"""RV32IM instruction encoders, immediate helpers, and decoder used by the Blackhole assembler and disassembler."""
from __future__ import annotations
from types import SimpleNamespace

REG_NAMES = ("zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1",
             *(f"a{i}" for i in range(8)), *(f"s{i}" for i in range(2, 12)), *(f"t{i}" for i in range(3, 7)))

R_TBL = {"add": (0, 0), "sub": (0, 0x20), "sll": (1, 0), "slt": (2, 0), "sltu": (3, 0), "xor": (4, 0),
         "srl": (5, 0), "sra": (5, 0x20), "or": (6, 0), "and": (7, 0),
         "mul": (0, 1), "mulhu": (3, 1), "div": (4, 1), "divu": (5, 1), "rem": (6, 1), "remu": (7, 1)}
I_TBL = {"addi": 0, "slti": 2, "sltiu": 3, "xori": 4, "ori": 6, "andi": 7}
SH_TBL = {"slli": (1, 0), "srli": (5, 0), "srai": (5, 0x20)}
LD_TBL = {"lb": 0, "lh": 1, "lw": 2, "lbu": 4, "lhu": 5}
ST_TBL = {"sb": 0, "sh": 1, "sw": 2}
BR_TBL = {"beq": 0, "bne": 1, "blt": 4, "bge": 5, "bltu": 6, "bgeu": 7}

def enc_r(op:int, f3:int, f7:int, rd:int=0, rs1:int=0, rs2:int=0) -> int:
  """Encode an R-type RV32 instruction word."""
  return op | (rd << 7) | (f3 << 12) | (rs1 << 15) | (rs2 << 20) | (f7 << 25)
def enc_i(op:int, f3:int, rd:int=0, rs1:int=0, imm:int=0) -> int:
  """Encode an I-type RV32 instruction word with 12-bit signed immediate `imm`."""
  return op | (rd << 7) | (f3 << 12) | (rs1 << 15) | ((imm & 0xFFF) << 20)
def enc_s(f3:int, rs1:int=0, rs2:int=0, imm:int=0) -> int:
  """Encode an S-type RV32 store instruction word (`sb`/`sh`/`sw`)."""
  return 0x23 | ((imm & 0x1F) << 7) | (f3 << 12) | (rs1 << 15) | (rs2 << 20) | (((imm >> 5) & 0x7F) << 25)
def enc_b(f3:int, rs1:int=0, rs2:int=0, imm:int=0) -> int:
  """Encode a B-type RV32 conditional branch instruction word with PC-relative byte offset `imm`."""
  return 0x63 | (((imm >> 11) & 1) << 7) | (((imm >> 1) & 0xF) << 8) | (f3 << 12) | (rs1 << 15) | (rs2 << 20) | \
         (((imm >> 5) & 0x3F) << 25) | (((imm >> 12) & 1) << 31)
def enc_u(op:int, rd:int=0, imm:int=0) -> int:
  """Encode a U-type RV32 instruction word (`lui`/`auipc`) with 20-bit upper immediate `imm`."""
  return op | (rd << 7) | ((imm & 0xFFFFF) << 12)
def jal(rd:int=0, imm:int=0) -> int:
  """Encode a J-type RV32 `jal rd, imm` jump-and-link instruction word."""
  return 0x6F | (rd << 7) | (((imm >> 12) & 0xFF) << 12) | (((imm >> 11) & 1) << 20) | (((imm >> 1) & 0x3FF) << 21) | (((imm >> 20) & 1) << 31)
def jalr(rd:int=0, rs1:int=0, imm:int=0) -> int:
  """Encode an RV32 `jalr rd, imm(rs1)` indirect jump-and-link instruction word."""
  return enc_i(0x67, 0, rd, rs1, imm)
def lui(rd:int=0, imm:int=0) -> int:
  """Encode an RV32 `lui rd, imm` load-upper-immediate instruction word."""
  return enc_u(0x37, rd, imm)
def auipc(rd:int=0, imm:int=0) -> int:
  """Encode an RV32 `auipc rd, imm` add-upper-immediate-to-PC instruction word."""
  return enc_u(0x17, rd, imm)
def fence(imm:int=0xFF) -> int:
  """Encode an RV32 `fence` memory-ordering instruction word."""
  return enc_i(0x0F, 0, 0, 0, imm)

def s32(v:int) -> int:
  """Sign-extend the low 32 bits of `v` into a Python signed integer in `[-2^31, 2^31 - 1]`."""
  return ((v + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
def fits12(v:int) -> bool:
  """Return True if `s32(v)` fits in a signed 12-bit RV32 immediate `[-2048, 2047]`."""
  return -2048 <= s32(v) <= 2047
def split_addr(v:int) -> tuple[int, int]:
  """Split a 32-bit value `v` into `(hi20, lo12)` for `lui` + signed 12-bit `addi`/load/store."""
  s = s32(v)
  lo = ((s + 2048) & 4095) - 2048
  return ((s - lo) >> 12) & 0xFFFFF, lo
def li_words(rd:int, val:int) -> list[int]:
  """Materialize 32-bit constant `val` into register `rd` as 0, 1, or 2 RV32 instruction words."""
  if rd == 0: return []
  v = s32(val)
  if -2048 <= v <= 2047: return [enc_i(0x13, 0, rd, 0, v)]
  hi, lo = split_addr(v)
  return [lui(rd, hi)] + ([enc_i(0x13, 0, rd, rd, lo)] if lo else [])

_R_REV = {v: k for k, v in R_TBL.items()}
_SH_REV = {v: k for k, v in SH_TBL.items()}
_IMM_REV = {(op, v): k for op, tbl in ((0x03, LD_TBL), (0x13, I_TBL), (0x23, ST_TBL), (0x63, BR_TBL)) for k, v in tbl.items()}

def rv_decode(w:int) -> tuple[str, SimpleNamespace] | None:
  """Decode a 32-bit RV32IM instruction word into `(mnemonic, fields)` or `None` if unrecognized."""
  op, rd, f, a, b, hi = w & 127, (w >> 7) & 31, (w >> 12) & 7, (w >> 15) & 31, (w >> 20) & 31, w >> 25
  def signed(v:int, sign:int): return v - ((v & sign) << 1)
  i = SimpleNamespace(rd=rd, rs1=a, rs2=b, imm=signed(w >> 20, 2048), shamt=b)
  if op == 0x33: name = _R_REV.get((f, hi))
  elif op == 0x13 and f in (1, 5): name = _SH_REV.get((f, hi))
  elif op in (0x17, 0x37): name, i.imm = ("lui" if op == 0x37 else "auipc"), w >> 12
  elif op == 0x6f:
    name, i.imm = "jal", signed((w & 0xff000) | ((w >> 20) & 1) << 11 | ((w >> 21) & 1023) << 1 | (w >> 31) << 20, 1 << 20)
  elif op == 0x67 and f == 0: name = "jalr"
  elif op == 0xf: name = "fence"
  else:
    name = _IMM_REV.get((op, f))
    if op == 0x23: i.rd, i.imm = 0, signed((hi << 5) | rd, 2048)
    if op == 0x63: i.rd, i.imm = 0, signed(((hi & 64) << 6) | ((rd & 1) << 11) | ((hi & 63) << 5) | (rd & 30), 4096)
  return (name, i) if name else None
