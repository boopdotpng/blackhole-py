"""Per-core machine ops: what the lowering produces for each of the five cores and what the emitters (rv, noc, tensix,
sfpu) turn into RV32IM + Tensix code. Nothing here is traced or written by kernel authors; kernels are UOp graphs (uir.py)."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Literal
from ..dtype import DType, dtypes

Role = Literal["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
ROLES: tuple[Role, ...] = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")

# ---- Enums (no stringly-typed ops) ----

class Space(Enum):
  DRAM = "dram"
  HOST = "host"
  ARG  = "arg"

class Reduce(Enum):
  ADD = "add"
  MAX = "max"

class WaitMode(Enum):
  GE  = "ge"
  EQ  = "eq"
  DEC = "dec"

class Cmp(Enum):
  EQ = "eq"
  NE = "ne"
  LT = "lt"
  LE = "le"
  GT = "gt"
  GE = "ge"

class FpuOp(Enum):
  ADD = "add"
  SUB = "sub"
  MUL = "mul"

class VecUnary(Enum):
  NEG      = "neg"
  NOT      = "not"
  EXP      = "exp"
  RCP      = "rcp"
  RSQRT    = "rsqrt"
  SQRT     = "sqrt"
  RND_BF16 = "rnd_bf16"

class VecBin(Enum):
  ADD  = "add"
  SUB  = "sub"
  MUL  = "mul"
  MIN  = "min"
  MAX  = "max"
  AND  = "and"
  OR   = "or"
  IADD = "iadd"
  ISUB = "isub"

class SrcReg(Enum):
  A = "srca"
  B = "srcb"


# ---- Declarations (memory spaces & registers) ----

@dataclass(frozen=True, slots=True)
class Param:
  """A kernel argument: one u64 slot in the arg block (a Buffer address, or a u32 for Space.ARG). Calls check the
  Buffer's dtype against `fmt` and, when given, its shape against `shape`."""
  name: str; offset: int; space: Space; fmt: DType = dtypes.bf16
  def __repr__(self) -> str: return f"{self.space.value}:{self.name}"

@dataclass(frozen=True, slots=True)
class L1Buf:
  name: str; nbytes: int; depth: int = 1; grid: bool = False; at: int | None = None; dtype: DType | None = None
  @property
  def unit(self) -> int: return (self.nbytes + 63) & ~63   # bytes one load / store of this buffer moves through it
  @property
  def ring(self) -> int: return self.unit * self.depth      # ring size: CB counters count bytes, addresses wrap here
  def __repr__(self) -> str: return f"l1:{self.name}" + (f"[x{self.depth}]" if self.depth > 1 else "")

@dataclass(frozen=True, slots=True)
class SFlag:
  name: str; count: int = 1; grid: bool = False; at: int | None = None
  def __repr__(self) -> str: return f"sf:{self.name}"

class DstBuf:
  """A virtual FP32/INT32 Dst register slice (N x 8x16 faces); the allocator gives it a base face."""
  __slots__ = ("name", "faces", "base", "fmt")
  def __init__(self, name: str, faces: int, base: int | None = None, fmt: DType = dtypes.fp32):
    self.name, self.faces, self.base, self.fmt = name, faces, base, fmt
  def __repr__(self) -> str: return f"d:{self.name}({self.faces}f" + (f"@{self.base}" if self.base is not None else "") + ")"
  def __hash__(self) -> int: return hash(self.name)
  def __eq__(self, other: object) -> bool: return isinstance(other, DstBuf) and self.name == other.name

@dataclass(frozen=True, slots=True)
class Rect:
  x0: SVal | int; y0: SVal | int; x1: SVal | int; y1: SVal | int
  def __repr__(self) -> str: return f"@({self.x0}..{self.x1},{self.y0}..{self.y1})"

class SVal:
  """A virtual 32-bit scalar register of one core's program (rv.alloc_scalars maps it to a GPR or a spill slot)."""
  __slots__ = ("id", "name", "mut")
  def __init__(self, sid: int, name: str = "", mut: bool = False): self.id, self.name, self.mut = sid, name or f"s{sid}", mut
  def __repr__(self) -> str: return self.name
  def __hash__(self) -> int: return hash(self.id)

Scalar = SVal | int
VecSrc = DstBuf | float | int | SVal

# ---- Operations ----

@dataclass(slots=True)
class SMov: dst: SVal; val: Scalar
@dataclass(slots=True)
class SArg: dst: SVal; offset: int
@dataclass(slots=True)
class SCore: dst: SVal; field: Literal["x", "y", "id"]
@dataclass(slots=True)
class SBin: dst: SVal; op: str; a: Scalar; b: Scalar

@dataclass(slots=True)
class Loop: iv: SVal; start: Scalar; end: Scalar; step: int; body: list = field(default_factory=list)
@dataclass(slots=True)
class If: cond: SVal; then_body: list = field(default_factory=list); else_body: list = field(default_factory=list)

# Async DMA & cross-core sync (BRISC = NoC0, NCRISC = NoC1)
class BatchTid(IntEnum):
  READ = 1
  WRITE = 2

@dataclass(slots=True)
class DmaRd: l1: L1Buf; l1_off: Scalar; ext: Param; ext_off: Scalar; nbytes: Scalar; stride: tuple[Scalar, Scalar, Scalar] | None = None; noc: int = 0; tid: Scalar | None = None; ahead: Scalar = 0
# DmaRd / DmaWr.ahead: on a CB ring, the transfer's slot is `ahead` bytes past the producer (read) / consumer (write)
# pointer: the pipelined transfers the split issues before publishing the earlier ones.
@dataclass(slots=True)
class StreamFill:
  """BRISC, one fill of a shared stream's ring slot `l1` (firmware k_stream_fill): `rows` pieces of `nbytes`, `stride`
  apart from ext + ext_off, read by the group's leader and multicast to `rect`; `flag` holds the fill state."""
  l1: L1Buf; ext: Param; ext_off: Scalar; nbytes: int; rows: int; stride: int; flag: SFlag; rect: Rect
  leader: tuple[Scalar, Scalar]; members: Scalar

@dataclass(slots=True)
class DmaWait: tid: Scalar; noc: int = 0; bufs: tuple[L1Buf, ...] = (); rd_bufs: tuple[L1Buf, ...] = (); wait_wr: bool = False; sent_only: bool = False   # writes: wait until they left L1 (not for their acks)
@dataclass(slots=True)
class DmaWr: ext: Param; ext_off: Scalar; l1: L1Buf; l1_off: Scalar; nbytes: Scalar; stride: tuple[Scalar, Scalar, Scalar] | None = None; noc: int = 1; tid: Scalar | None = None; auto_route: bool = False; ahead: Scalar = 0
@dataclass(slots=True)
class DmaMcast: l1_dst: L1Buf; l1_src: L1Buf; rect: Rect; nbytes: Scalar; flag: SFlag | None; val: Scalar; noc: int = 0; include_self: bool = True; off: Scalar = 0; idx: Scalar = 0; dst_off: Scalar | None = None
@dataclass(slots=True)
class SyncSet: flag: SFlag; idx: Scalar; val: Scalar; role: Role = "brisc"
@dataclass(slots=True)
class Wait: flag: SFlag; idx: Scalar; mode: WaitMode; val: Scalar; role: Role | None = None   # None: every role

# Unified L1 <-> Register <-> Register moves
@dataclass(slots=True)
class Load: dst: DstBuf | SrcReg; l1: L1Buf; off: Scalar; fmt: DType; n: int; xpose: bool = False; stride: Scalar = 0
@dataclass(slots=True)
class Store: l1: L1Buf; off: Scalar; src: DstBuf; fmt: DType; n: int; acc: bool = False; untilize: bool = False; datums: Scalar | None = None; edge: Scalar | None = None
# Store.edge: column mask for the last face (bit c keeps column c, the rest are written as zeros); other faces whole
@dataclass(slots=True)
class Move: dst: DstBuf | SrcReg; src: DstBuf | SrcReg; n: int; face0: int = 0   # face0: first Dst face written

# Matrix / FPU (TRISC1)
@dataclass(slots=True)
class Zero: dst: DstBuf; n: int
@dataclass(slots=True)
class Mvmul:
  """dst (one 8x16 face) += sum over t < n of SrcB rows [8t, 8t+8) @ SrcA rows [16t, 16t+16): n K steps of one MVMUL
  each (n <= 4: a SrcA bank is 64 rows), repeated over `fid` fidelity phases (4: exact for bf16 x bf16)."""
  dst: DstBuf; n: int; fid: int = 4; keep_a: bool = False; keep_b: bool = False
@dataclass(slots=True)
class FpuElw:
  op: FpuOp; dst: DstBuf; n: int; acc: bool = False
  keep_a: bool = False; keep_b: bool = False

# Vector / SFPU (TRISC1; LRegs l0..l7 are hidden inside sfpu.py)
@dataclass(slots=True)
class VImm: dst: DstBuf; val: float | int | SVal; n: int; fmt: DType = dtypes.fp32
@dataclass(slots=True)
class VUnary: op: VecUnary; dst: DstBuf; src: DstBuf; n: int
@dataclass(slots=True)
class VBin: op: VecBin; dst: DstBuf; a: DstBuf; b: VecSrc; n: int
@dataclass(slots=True)
class VSel: dst: DstBuf; cmp: Cmp; lhs: DstBuf; rhs: VecSrc; t: VecSrc; f: VecSrc; n: int
@dataclass(slots=True)
class VRowReduce: op: Reduce; dst: DstBuf; src: DstBuf; n: int   # 8-row blocks: n faces -> 1 face, row result in all 16 columns
@dataclass(slots=True)
class VExpand: dst: DstBuf; src: DstBuf; n: int   # 1 face -> n faces

# Cross-core handshakes and Tensix sync, inserted by the lowering
@dataclass(slots=True)
class CbOp:
  """Byte-FIFO handshake on a ring buffer (see L1Buf.ring): reserve waits for n free bytes, push publishes n bytes,
  wait waits for n filled bytes, pop frees n bytes. n None: one unit (the buffer's aligned nbytes)."""
  kind: Literal["reserve", "push", "wait", "pop"]; buf: L1Buf; role: Role = "brisc"; n: Scalar | None = None
@dataclass(slots=True)
class StallOp: stall: str; wait: str
@dataclass(slots=True)
class SemOp: kind: Literal["post", "get", "wait_zero", "wait_max"]; sem: int; stall: str = "math|sync"
@dataclass(slots=True)
class BankOp: kind: Literal["dvalid_a", "dvalid_b", "rel_a", "rel_b", "flip_dst", "drain"]
