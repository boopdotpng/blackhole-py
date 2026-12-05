"""BRISC (NoC0) and NCRISC (NoC1) lowering. The NoC work itself (DRAM/host DMA) is in the resident worker firmware
(fw/kernel_noc.c); a kernel puts the arguments in a0..a7 and calls the firmware's entry through its fixed jump table
(fw.KAPI_*)."""
from __future__ import annotations
from tinygrad.uop.ops import UOp
from .. import fw
from . import isa
from .alloc import Layout
from .rv import A0, A1, A2, A3, A4, A5, A6, A7, RA, RvAsm, Scalar, T0, T1, T2, ZERO, l1_ptr
from .ttops import Param, Role, TTOps, code, operands, param_of, src0, value

# What a firmware call may overwrite: the RISC-V calling convention's caller-saved registers, minus t3..t6, which the
# worker firmware is built never to touch (fw.WORKER_FIXED_REGS). The allocator keeps live values elsewhere.
CALL_CLOBBERS = (RA, T0, T1, T2, A0, A1, A2, A3, A4, A5, A6, A7)
ROLE: tuple[Role, Role] = ("brisc", "ncrisc")
DMA = (TTOps.DRAM_TO_L1, TTOps.L1_TO_DRAM)

def call(a: RvAsm, entry: int):
  assert 0 <= entry < 2048, f"firmware entry {entry:#x} is not reachable from x0"
  a.emit(isa.jalr(rd=RA, rs1=ZERO, imm=entry))

def _mov(a: RvAsm, rd: int, v: Scalar):
  if isinstance(v, int): a.li(rd, v); return
  if (r := a.reg(v, rd)) != rd: a.emit(isa.addi(rd=rd, rs1=r, imm=0))

def emit_noc_init(a: RvAsm, niu: int):
  a.li(A0, niu); call(a, fw.KAPI_NOC_INIT)

def emit_dma(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """DRAM_TO_L1 (offset, nbytes, slot) or L1_TO_DRAM (slot, offset, nbytes): one synchronous transfer of the tile
  between the argument at `offset` and this core's ring slot."""
  is_wr = code(u) is TTOps.L1_TO_DRAM
  o = operands(u)
  slot, off, nbytes = (o[0], o[1], o[2]) if is_wr else (o[2], o[0], o[1])
  l1_ptr(a, layout, layout.ring(slot), 0, A2, ROLE[niu] if is_wr else None)
  _mov(a, A0, off)
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=params[param_of(src0(u)).arg.slot].offset))
  _mov(a, A3, int(value(nbytes)))
  a.li(A4, 0)   # tid 0: synchronous
  a.li(A5, int(is_wr)); a.li(A6, niu)
  call(a, fw.KAPI_DMA)
