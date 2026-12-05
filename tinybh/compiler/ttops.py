"""The TT backend's machine instructions as tinygrad UOps.

An instruction is CALL(NATIVE(TTOps.X, src0), *operands), the form tinygrad uses for its ISA backends (the meetings of
11-10 and 11-24: instructions are UOps, everything is a CALL):

  src0       the UOp of the kernel graph the instruction implements (an INDEX for a tile load, an ADD for an SFPU add, the
             STORE for a pack). Dropping the NATIVE and rendering src0 is the computation the instruction does, which is
             how an instruction stream can be checked on the CPU. Ops that implement nothing (ring and semaphore
             handshakes, stalls) have a void PARAM there, as UOp.ins makes.
  operands   values first (other instructions, scalar UOps, CONST immediates), then NOOP(x) for each op x it must come
             after on its core: the program order the split keeps.

Values are produced, not stored: an UNPACK or SFPU_ADD is a value in Dst, a DRAM_TO_L1 or PACK a value in an L1 ring slot.
The Dst allocation (alloc.alloc_dst) then writes each Dst value's register into the instruction that makes it (d, a REG
PARAM whose slot is the first face, as tinygrad's ISA backends name registers) and, on each SFPU instruction, which of
its inputs it reads for the last time (last).

Pinned tinygrad (e00991b5b) builds CALL(NATIVE(code, PARAM(-1, dtype)), ...) in UOp.ins; we build the CALL directly
since `.call()` rejects a body whose src0 still has the kernel's ranges in it."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Literal, NamedTuple
from tinygrad.dtype import AddrSpace, dtypes as tdt
from tinygrad.uop import FastEnum, auto
from tinygrad.uop.ops import CallInfo, NativeInfo, Ops, UOp
from ..dtype import DType, dtypes

# ---- the worker's cores and the kernel's arguments ----

Role = Literal["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
ROLES: tuple[Role, ...] = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")

class Space(Enum):
  DRAM = "dram"
  HOST = "host"
  ARG  = "arg"

@dataclass(frozen=True, slots=True)
class Param:
  """A kernel argument: one u64 slot in the arg block (a Buffer address, or a u32 for Space.ARG)."""
  name: str; offset: int; space: Space; fmt: DType = dtypes.bf16
  def __repr__(self) -> str: return f"{self.space.value}:{self.name}"

# ---- instructions ----

class TTOps(FastEnum):
  # NoC DMA: BRISC reads on NoC 0, NCRISC writes on NoC 1
  DRAM_TO_L1 = auto()     # (offset, nbytes, gate, misaligned, slot bytes[, slot]) -> the tile in an L1 ring slot. gate: a
                          # scalar, zeros instead where it's 0 (a gated load); misaligned: the offset may not be 64-byte
                          # aligned (read through the scratch area and copied into the slot)
  READ_SCALAR = auto()    # (offset) -> the 32-bit value at that byte offset of src0's argument, in a BRISC register
  L1_TO_DRAM = auto()     # (tile in L1, offset, nbytes); after the split the tile is the RING_WAIT slot
  # rings: L1 circular buffers between two cores, added by the split
  RING = auto()           # (addr, ctrl, unit, depth): a ring and where it is (alloc.Rings); no code
  RING_RESERVE = auto()   # producer: wait for a free slot -> the slot
  RING_PUSH = auto()      # producer: publish the slot
  RING_WAIT = auto()      # consumer: wait for a filled slot -> the slot
  RING_POP = auto()       # consumer: free the slot
  # TRISC0: unpack L1 -> Dst (32-bit formats) or SrcA (16-bit and block formats)
  UNPACK = auto()         # (tile in L1, faces, d) -> Dst register d
  UNPACK_SRCA = auto()    # (tile in L1, faces[, transpose, row, valid]) -> SrcA from `row`; transpose: each 16x16 face lands
                          # transposed (only unpacker 0 can: a matmul's [N, K] weight as SrcA's K x N); valid 0: SrcA isn't
                          # handed to math yet (the first 8-row half of a T(8) weight face)
  UNPACK_SRCB = auto()    # (tile in L1, datums, byte offset in it) -> SrcB rows from 0 (16 datums a row): an operand to broadcast
  # TRISC1: FPU and SFPU on Dst
  SRCA_TO_DST = auto()    # (SrcA, faces, d) -> Dst register d
  MVMUL = auto()          # (acc, SrcA, SrcB, phases): acc += SrcB[8 x K16] @ SrcA[K16 x 16] in acc's own register (one face),
                          # in `phases` fidelity phases (1 LoFi, 2 HiFi2, 3 HiFi3, 4 HiFi4: each adds more of the operands' bits)
  SRCB_TO_DST = auto()    # (SrcB, broadcast, faces, d) -> Dst register d: SrcB row 0 down every 8 rows (isa.Broadcast.ROW),
                          # column 0 of each row across it (COLUMN), or both (SCALAR)
  SFPU_FILL = auto()      # (faces, d) -> Dst register d filled with src0's constant
  SFPU_ADD = auto(); SFPU_SUB = auto(); SFPU_MUL = auto(); SFPU_MAX = auto()   # (Dst, Dst or CONST, faces, d, last)
  SFPU_NEG = auto(); SFPU_EXP = auto(); SFPU_RECIP = auto(); SFPU_SQRT = auto(); SFPU_RSQRT = auto()   # (Dst, faces, d, last)
  SFPU_ACC_ADD = auto(); SFPU_ACC_MAX = auto()   # (acc, Dst or CONST, faces, last): acc += v in acc's own register (a reduction loop)
  SFPU_ROW_SUM = auto(); SFPU_ROW_MAX = auto()   # (Dst, faces, d, last) -> one face: each row's sum / max over all its columns, in every column
  SFPU_LT = auto()        # (Dst or CONST, Dst or CONST, faces, d, last) -> 1.0 where a < b, else 0.0
  SFPU_WHERE = auto()     # (Dst, Dst or CONST, Dst or CONST, faces, d, last) -> t where c != 0, else f
  SFPU_COL_INDEX = auto() # (faces, d) -> each value's column in its tile (0.0 .. 15.0)
  # TRISC2: pack Dst -> L1
  PACK = auto()           # (Dst, faces, edge mask or -1, nbytes[, slot]) -> the tile in an L1 ring slot
  # a value another TRISC made (in Dst: its register d; or SrcA): no code, src0 is the producer's src0 (added by the split)
  RECV = auto()
  # the TRISCs' Dst handoff and Tensix sync, added by the split; implement nothing
  SEM_POST = auto(); SEM_GET = auto(); SEM_WAIT_ZERO = auto(); SEM_WAIT_MAX = auto()   # (sem, stall)
  STALL = auto()          # (stall, wait): isa.Stall / isa.Wait flags
  DRAIN = auto()          # wait until this TRISC's Tensix instructions are done
  RELEASE_SRCA = auto()   # math is done with SrcA
  RELEASE_SRCB = auto()   # math is done with SrcB

SFPU_BINARY = (TTOps.SFPU_ADD, TTOps.SFPU_SUB, TTOps.SFPU_MUL, TTOps.SFPU_MAX)
SFPU_UNARY = (TTOps.SFPU_NEG, TTOps.SFPU_EXP, TTOps.SFPU_RECIP, TTOps.SFPU_SQRT, TTOps.SFPU_RSQRT)
SFPU_ACC = (TTOps.SFPU_ACC_ADD, TTOps.SFPU_ACC_MAX)
SFPU_ROW = (TTOps.SFPU_ROW_SUM, TTOps.SFPU_ROW_MAX)
SFPU_SELECT = (TTOps.SFPU_LT, TTOps.SFPU_WHERE)   # compares and selects: lanewise, fused into SFPU runs
TO_DST = (TTOps.UNPACK, TTOps.SRCA_TO_DST, TTOps.SRCB_TO_DST, TTOps.SFPU_FILL, *SFPU_BINARY, *SFPU_UNARY, *SFPU_ROW, *SFPU_SELECT,
          TTOps.SFPU_COL_INDEX)   # make a value in Dst
FPU_MOVES = (TTOps.SRCA_TO_DST, TTOps.SRCB_TO_DST)   # Src -> Dst on the matrix unit
FPU = (*FPU_MOVES, TTOps.MVMUL)                       # everything on the matrix unit
MATH = (*FPU_MOVES, TTOps.MVMUL, TTOps.SFPU_FILL, *SFPU_BINARY, *SFPU_UNARY, *SFPU_ACC, *SFPU_ROW, *SFPU_SELECT, TTOps.SFPU_COL_INDEX)

SCALAR_TT = (TTOps.READ_SCALAR,)   # instructions whose value is a scalar register (on their core)
CORE: dict[TTOps, Role] = {TTOps.DRAM_TO_L1: "brisc", TTOps.READ_SCALAR: "brisc", TTOps.L1_TO_DRAM: "ncrisc", TTOps.UNPACK: "trisc0",
                           TTOps.UNPACK_SRCA: "trisc0", TTOps.UNPACK_SRCB: "trisc0", TTOps.PACK: "trisc2", **{op: "trisc1" for op in MATH}}

class Ring(NamedTuple):
  """A RING's operands: `depth` slots of `unit` bytes at L1 `addr`, its byte counters at `ctrl` (the producer's at +0,
  the consumer's at +16)."""
  addr: int; ctrl: int; unit: int; depth: int
  @property
  def ring(self) -> int: return self.unit * self.depth   # addresses wrap here

def tt(op: TTOps, src0: UOp | None, *operands: UOp, after: tuple[UOp, ...] = ()) -> UOp:
  """The instruction `op` implementing `src0`, on `operands`, ordered after `after` on its core."""
  body = UOp(Ops.NATIVE, src=(src0 if src0 is not None else UOp.param(-1, tdt.void),), arg=NativeInfo(op))
  return UOp(Ops.CALL, src=(body, *operands, *(UOp(Ops.NOOP, src=(a,)) for a in after)), arg=CallInfo())

def imm(v: int | float) -> UOp: return UOp.const(v)

def is_tt(u: UOp) -> bool: return u.op is Ops.CALL and u.src[0].op is Ops.NATIVE and isinstance(u.src[0].arg.code, TTOps)
def code(u: UOp) -> TTOps: return u.src[0].arg.code
def src0(u: UOp) -> UOp | None:
  s = u.src[0].src[0]
  return None if s.op is Ops.PARAM and s.arg.slot == -1 else s
def operands(u: UOp) -> tuple[UOp, ...]: return tuple(s for s in u.src[1:] if s.op is not Ops.NOOP)
def after(u: UOp) -> tuple[UOp, ...]: return tuple(s.src[0] for s in u.src[1:] if s.op is Ops.NOOP)
def with_operands(u: UOp, ops: tuple[UOp, ...], aft: tuple[UOp, ...]) -> UOp: return tt(code(u), src0(u), *ops, after=aft)

def param_of(s: UOp) -> UOp:
  """The kernel argument (PARAM) an instruction's src0 (an INDEX, or a STORE through one) touches."""
  ix = s.src[0] if s.op is Ops.STORE else s
  assert ix.op is Ops.INDEX and ix.src[0].op is Ops.PARAM, f"no argument behind {s.op}"
  return ix.src[0]

def is_dst_reg(u: UOp) -> bool: return u.op is Ops.PARAM and u.arg.addrspace is AddrSpace.REG
def dst_reg(base: int, faces: int) -> UOp:
  """The Dst register of `faces` 8x16 FP32 faces from face `base`: what the Dst allocation writes into an instruction."""
  return UOp.param(base, tdt.float32, faces * 128, addrspace=AddrSpace.REG, name=f"d{base}")
def dst_of(u: UOp) -> UOp:
  """The Dst register of a Dst value: the instruction that made it, or a RECV of it."""
  return next(o for o in operands(u) if is_dst_reg(o))
def dst_base(u: UOp) -> int: return dst_of(u).arg.slot
def last_reads(u: UOp) -> int:
  """An SFPU instruction's inputs read for the last time here: bit i for input i (set by the Dst allocation)."""
  return int(value(operands(u)[-1]))

def ring(r: Ring) -> UOp: return tt(TTOps.RING, None, *(imm(x) for x in r))
def is_ring(u: UOp) -> bool: return is_tt(u) and code(u) is TTOps.RING
def ring_of(u: UOp) -> Ring:
  """The ring of a RING or of a slot in it (RING_RESERVE / RING_WAIT)."""
  if code(u) is not TTOps.RING: u = operands(u)[0]
  return Ring(*(int(value(o)) for o in operands(u)))
def is_imm(u: UOp) -> bool:
  while u.op is Ops.CAST: u = u.src[0]
  return u.op is Ops.CONST

def value(u: UOp) -> int | float:
  """A CONST immediate (through the CASTs UOp.const puts on it)."""
  while u.op is Ops.CAST: u = u.src[0]
  assert u.op is Ops.CONST, f"not an immediate: {u.op}"
  return u.arg

def render(u: UOp) -> str:
  """One instruction as a line: `sfpu_add  recv 1.0 1   # add`, src0's op as the comment."""
  from . import isa
  def flags(v, kind) -> str: return "|".join(f.name.lower() for f in kind if f.bit_count() == 1 and int(value(v)) & f) or "-"
  def name(x: UOp) -> str:
    if is_ring(x): return f"l1@{ring_of(x).addr:#x}"
    if is_tt(x): return code(x).name.lower()
    if x.op is Ops.CONST or (x.op is Ops.CAST and x.src[0].op is Ops.CONST): return str(value(x))
    if x.op is Ops.PARAM and x.arg.name: return x.arg.name
    return x.op.name.lower()
  k, o, s = code(u), operands(u), src0(u)
  if k is TTOps.STALL: args = f"{flags(o[0], isa.Stall)} until {flags(o[1], isa.Wait)}"
  elif k.name.startswith("SEM_"): args = f"sem{value(o[0])}" + (f" stall={flags(o[1], isa.Stall)}" if "WAIT" in k.name else "")
  else: args = " ".join(name(x) for x in o)
  return f"{k.name.lower():14s} {args}" + (f"   # {s.op.name.lower()}" if s is not None else "")
