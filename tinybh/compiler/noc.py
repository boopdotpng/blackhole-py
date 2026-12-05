"""BRISC (NoC0) and NCRISC (NoC1) lowering. The NoC work itself (DRAM/host DMA) is in the resident worker firmware
(fw/kernel_noc.c); a kernel puts the arguments in a0..a7 and calls the firmware's entry through its fixed jump table
(fw.KAPI_*)."""
from __future__ import annotations
from tinygrad.uop.ops import UOp
from .. import fw
from . import isa
from .alloc import Layout
from .rv import A0, A1, A2, A3, A4, A5, A6, A7, RA, RvAsm, Scalar, T0, T1, T2, ZERO, base, l1_ptr
from .ttops import Param, Role, TTOps, code, operands, param_of, ring_of, src0, value

# What a firmware call may overwrite: the RISC-V calling convention's caller-saved registers, minus t3..t6, which the
# worker firmware is built never to touch (fw.WORKER_FIXED_REGS). The allocator keeps live values elsewhere.
CALL_CLOBBERS = (RA, T0, T1, T2, A0, A1, A2, A3, A4, A5, A6, A7)
ROLE: tuple[Role, Role] = ("brisc", "ncrisc")
DMA = (TTOps.DRAM_TO_L1, TTOps.L1_TO_DRAM)
CALLS = (*DMA, TTOps.READ_SCALAR)   # what calls the firmware

def call(a: RvAsm, entry: int):
  assert 0 <= entry < 2048, f"firmware entry {entry:#x} is not reachable from x0"
  a.emit(isa.jalr(rd=RA, rs1=ZERO, imm=entry))

def _mov(a: RvAsm, rd: int, v: Scalar):
  if isinstance(v, int): a.li(rd, v); return
  if (r := a.reg(v, rd)) != rd: a.emit(isa.addi(rd=rd, rs1=r, imm=0))

def emit_noc_init(a: RvAsm, niu: int):
  a.li(A0, niu); call(a, fw.KAPI_NOC_INIT)

SCRATCH_BYTES = 192   # L1 after the rings (Layout.l1_end): unaligned DRAM reads land here first

def scratch(layout: Layout) -> int: return (layout.l1_end + 63) & ~63

def _dram_read(a: RvAsm, u: UOp, off_reg: int, l1: int, nbytes: int, params: dict[int, Param], niu: int):
  """Synchronous read of nbytes from u's argument at byte offset A0 (in off_reg's place) into L1 address `l1`."""
  if off_reg != A0: a.emit(isa.addi(rd=A0, rs1=off_reg, imm=0))
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=params[param_of(src0(u)).arg.slot].offset))
  a.li(A2, l1); a.li(A3, nbytes); a.li(A4, 0); a.li(A5, 0); a.li(A6, niu)
  call(a, fw.KAPI_DMA)

def _aligned_off(a: RvAsm, off: Scalar):
  """A0 = off rounded down to 64 bytes (DRAM reads need source and L1 destination congruent mod 64: NoC/Alignment.md)."""
  _mov(a, A0, off)
  a.emit(isa.andi(rd=A0, rs1=A0, imm=-64))

def _inner(a: RvAsm, rd: int, off: Scalar, layout: Layout):
  """rd = scratch + (off % 64): where a value read through the scratch area starts."""
  _mov(a, rd, off)
  a.emit(isa.andi(rd=rd, rs1=rd, imm=63))
  a.emit(isa.add(rd=rd, rs1=rd, rs2=a.const(scratch(layout), T2)))

def emit_read_scalar(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """READ_SCALAR (offset): the 64 bytes holding the value into the scratch area, then a load from it."""
  off = base(operands(u)[0])
  _aligned_off(a, off)
  _dram_read(a, u, A0, scratch(layout), 64, params, niu)
  _inner(a, T0, off, layout)
  rd = a.dst_reg(u, T1)
  a.emit(isa.lw(rd=rd, rs1=T0, imm=0))
  a.commit_dst(u, rd)

def emit_dma(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """DRAM_TO_L1 (offset, nbytes, gate, misaligned, slot bytes, slot) or L1_TO_DRAM (slot, offset, nbytes): one
  synchronous transfer between the argument at `offset` and this core's ring slot. A read under a gate fills the slot's
  nbytes with zeros where the gate is 0; a misaligned read goes through the scratch area (the 64-byte-aligned span
  holding it) and is copied into the slot word by word."""
  is_wr = code(u) is TTOps.L1_TO_DRAM
  o = operands(u)
  if is_wr: slot, off, nbytes = o[0], o[1], o[2]
  else: off, nbytes, gate, mis, slot = o[0], o[1], base(o[2]), int(value(o[3])), o[-1]
  n = int(value(nbytes))
  gated = not is_wr and not (isinstance(gate, int) and gate == 1)
  if not is_wr and (mis or gated):
    zero, done = a.new_label("dma_zero"), a.new_label("dma_done")
    if gated: a.j_cond(isa.beq, a.reg(gate, T0), ZERO, zero)
    if mis:
      assert n % 4 == 0 and n + 64 <= SCRATCH_BYTES, f"a misaligned read of {n} bytes"
      _aligned_off(a, base(off))
      _dram_read(a, u, A0, scratch(layout), (n + 127) & ~63, params, niu)
      l1_ptr(a, ring_of(slot), 0, A7, consumer=False)   # (uses T1, T2)
      _inner(a, T0, base(off), layout)
      for w in range(0, n, 4):
        a.emit(isa.lw(rd=T1, rs1=T0, imm=w)); a.emit(isa.sw(rs1=A7, rs2=T1, imm=w))
    else:
      l1_ptr(a, ring_of(slot), 0, A2, consumer=False)
      _mov(a, A0, off)
      a.emit(isa.addi(rd=A1, rs1=a.args, imm=params[param_of(src0(u)).arg.slot].offset))
      a.li(A3, n); a.li(A4, 0); a.li(A5, 0); a.li(A6, niu)
      call(a, fw.KAPI_DMA)
    if gated:
      a.j(done)
      a.label(zero)
      l1_ptr(a, ring_of(slot), 0, A7, consumer=False)
      for w in range(0, n, 4): a.emit(isa.sw(rs1=A7, rs2=ZERO, imm=w))
    a.label(done)
    return
  l1_ptr(a, ring_of(slot), 0, A2, consumer=is_wr)
  _mov(a, A0, off)
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=params[param_of(src0(u)).arg.slot].offset))
  _mov(a, A3, n)
  a.li(A4, 0)   # tid 0: synchronous
  a.li(A5, int(is_wr)); a.li(A6, niu)
  call(a, fw.KAPI_DMA)
