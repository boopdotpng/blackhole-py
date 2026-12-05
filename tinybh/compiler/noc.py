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

SCRATCH_BYTES = 192   # L1 after the rings (Layout.l1_end): unaligned DRAM reads land here first (BRISC)
STAGE_BYTES = 128     # after it: a row NCRISC writes from, at the destination's offset mod 16 (L1 -> DRAM: C16)

def scratch(layout: Layout) -> int: return (layout.l1_end + 63) & ~63
def stage(layout: Layout) -> int: return scratch(layout) + SCRATCH_BYTES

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

def _copy_bytes(a: RvAsm, dst: int, src: int, n: Scalar, total: int):
  """Bytes [0, total) of dst = src's where i < n, else 0 (a byte loop: any alignment). Uses T1, T2, A3 (n), A4, A5."""
  loop, put, nxt, done = (a.new_label(x) for x in ("cp", "cp_put", "cp_next", "cp_done"))
  _mov(a, A3, n)
  a.li(A5, total)
  a.li(T1, 0)
  a.label(loop)
  a.j_cond(isa.bge, T1, A5, done)
  a.li(A4, 0)
  a.j_cond(isa.bge, T1, A3, put)
  a.emit(isa.add(rd=T2, rs1=src, rs2=T1)); a.emit(isa.lbu(rd=A4, rs1=T2, imm=0))
  a.label(put)
  a.emit(isa.add(rd=T2, rs1=dst, rs2=T1)); a.emit(isa.sb(rs1=T2, rs2=A4, imm=0))
  a.label(nxt)
  a.emit(isa.addi(rd=T1, rs1=T1, imm=1))
  a.j(loop)
  a.label(done)

def _row_off(a: RvAsm, rd: int, off: Scalar, i: int, rstride: int):
  """rd = off + i * rstride: row i's byte offset in its argument."""
  _mov(a, rd, off)
  if i * rstride: a.emit(isa.add(rd=rd, rs1=rd, rs2=a.const(i * rstride, T2)))

def emit_dma_rows(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """A block of a linear argument, row by row (each `rbytes` in the slot, `rstride` apart in the argument). DRAM_TO_L1
  (offset, rbytes, gate, -, rows, rstride, valid bytes, valid rows, slot bytes, slot): each row through the scratch area
  (DRAM reads need C64), its valid bytes copied and the rest of the row zeroed; rows past the valid ones, and every row
  where the gate is 0, zeros. L1_TO_DRAM (slot, offset, rbytes, rows, rstride, valid bytes, valid rows): each valid row's
  valid bytes staged at the destination's offset mod 16 (C16) and written."""
  o = operands(u)
  is_wr = code(u) is TTOps.L1_TO_DRAM
  arg_off = params[param_of(src0(u)).arg.slot].offset
  if is_wr: slot, off, rbytes, rows, rstride, vbytes, vrows = o[0], base(o[1]), *(int(value(x)) for x in o[2:5]), base(o[5]), base(o[6])
  else:
    off, rbytes, gate, rows, rstride, vbytes, vrows, slot = base(o[0]), int(value(o[1])), base(o[2]), int(value(o[4])), int(value(o[5])), \
      base(o[6]), base(o[7]), o[-1]
  for i in range(rows):
    skip, zero, nxt = a.new_label("row_skip"), a.new_label("row_zero"), a.new_label("row_next")
    a.li(T0, i)
    a.j_cond(isa.bge, T0, a.reg(vrows, T1), zero if not is_wr else skip)
    if not is_wr and not (isinstance(gate, int) and gate == 1): a.j_cond(isa.beq, a.reg(gate, T0), ZERO, zero)
    if is_wr:
      # stage the row at the destination's offset mod 16, then write its valid bytes
      l1_ptr(a, ring_of(slot), 0, A7, consumer=True)   # (uses T1, T2)
      if i * rbytes: a.emit(isa.addi(rd=A7, rs1=A7, imm=i * rbytes))
      _row_off(a, A6, off, i, rstride)
      a.emit(isa.andi(rd=A6, rs1=A6, imm=15))
      a.emit(isa.add(rd=A6, rs1=A6, rs2=a.const(stage(layout), T2)))
      _copy_bytes(a, A6, A7, vbytes, rbytes)
      _row_off(a, A0, off, i, rstride)
      a.emit(isa.andi(rd=A2, rs1=A0, imm=15))
      a.emit(isa.add(rd=A2, rs1=A2, rs2=a.const(stage(layout), T2)))
      a.emit(isa.addi(rd=A1, rs1=a.args, imm=arg_off))
      _mov(a, A3, vbytes); a.li(A4, 0); a.li(A5, 1); a.li(A6, niu)
      call(a, fw.KAPI_DMA)
      a.label(skip)
      continue
    # read the 64-byte-aligned span holding the row into the scratch area, then copy it into the slot's row
    _row_off(a, A0, off, i, rstride)
    a.emit(isa.andi(rd=A0, rs1=A0, imm=-64))
    _dram_read(a, u, A0, scratch(layout), (rbytes + 127) & ~63, params, niu)
    _row_off(a, A6, off, i, rstride)
    a.emit(isa.andi(rd=A6, rs1=A6, imm=63))
    a.emit(isa.add(rd=A6, rs1=A6, rs2=a.const(scratch(layout), T2)))
    l1_ptr(a, ring_of(slot), 0, A7, consumer=False)
    if i * rbytes: a.emit(isa.addi(rd=A7, rs1=A7, imm=i * rbytes))
    _copy_bytes(a, A7, A6, vbytes, rbytes)
    a.j(nxt)
    a.label(zero)
    l1_ptr(a, ring_of(slot), 0, A7, consumer=False)
    for w in range(0, rbytes, 4): a.emit(isa.sw(rs1=A7, rs2=ZERO, imm=i * rbytes + w))
    a.label(nxt)

def emit_dma(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """DRAM_TO_L1 (offset, nbytes, gate, misaligned, slot bytes, slot) or L1_TO_DRAM (slot, offset, nbytes): one
  synchronous transfer between the argument at `offset` and this core's ring slot. A read under a gate fills the slot's
  nbytes with zeros where the gate is 0; a misaligned read goes through the scratch area (the 64-byte-aligned span
  holding it) and is copied into the slot word by word."""
  is_wr = code(u) is TTOps.L1_TO_DRAM
  o = operands(u)
  if len(o) > (3 if is_wr else 6): emit_dma_rows(a, u, layout, params, niu); return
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
