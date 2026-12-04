"""Single-stream Blackhole IR: one Python stream that lowers mechanically to 5 RV32IM+Tensix cores."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum, IntEnum, StrEnum
from typing import Literal, overload
from ..dtype import DType, dtypes
from ..layout import Layout

Role = Literal["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
ROLES: tuple[Role, ...] = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")

class Core(StrEnum):
  """The 5 RISC-V cores in a Tensix tile. Equal to the role strings, so Core.TRISC1 == "trisc1"."""
  BRISC  = "brisc"    # data movement, NoC 0
  NCRISC = "ncrisc"   # data movement, NoC 1
  TRISC0 = "trisc0"   # unpack: L1 -> SrcA / SrcB / Dst
  TRISC1 = "trisc1"   # math: FPU + SFPU
  TRISC2 = "trisc2"   # pack: Dst -> L1

# ---- Enums (no stringly-typed ops) ----

class Space(Enum):
  DRAM = "dram"
  HOST = "host"
  ARG  = "arg"

class Axis(Enum):
  ROW = "row"
  COL = "col"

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

class Broadcast(Enum):
  NONE   = "none"
  ROW    = "row"
  COL    = "col"
  SCALAR = "scalar"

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

class Tensor:
  """A tiled tensor argument. `t.shape` is its logical (unpadded) shape, `t.tiles` its tile grid (row tiles, column
  tiles; leading dims fold into the rows), and indices are tile coordinates: for T(8) a tile is 8 rows x 16 columns.
  Pad columns are zero in memory: stores write zeros there, so reductions over columns can include them. `t[i, j]` loads one tile into a Dst value,
  `t[i, j:j + w]` loads w tiles of one band (w a Python int), `t[i, j] = v` stores v's tiles from column tile j."""
  __slots__ = ("k", "param", "layout", "tiles", "shape", "l1", "shared", "origin")
  def __init__(self, k: Kernel, param: Param, layout: Layout, tiles: tuple[int, int], shape: tuple[int, ...],
               l1: L1Buf | None = None, shared: tuple[Group, int] | None = None):
    self.k, self.param, self.layout, self.tiles, self.shape, self.l1 = k, param, layout, tiles, shape, l1   # l1: a copy in L1
    self.shared = shared   # (group, ring slots): loads are read once per group and multicast (Kernel.stream)
  def __repr__(self) -> str: return f"tensor:{self.param.name}{list(self.shape)}{self.layout}" + (" (L1)" if self.l1 else "")
  @property
  def dtype(self) -> DType: return self.param.fmt
  @property
  def tile_bytes(self) -> int: return self.layout.elems * self.param.fmt.itemsize
  def _slice(self, j, extent: int) -> tuple[Scalar, int | None]:
    if not isinstance(j, slice): return j, None
    if j.step not in (None, 1): raise IndexError(f"{self}: slices must be contiguous")
    start = 0 if j.start is None else j.start
    stop = extent if j.stop is None else j.stop
    w = stop - start
    if not isinstance(w, int):
      if isinstance(stop, SVal) and isinstance(start, SVal) and (d := self.k._sdef.get(stop.id)) and d[0] == "add" and d[1] is start and isinstance(d[2], int): w = d[2]
      else: raise IndexError(f"{self}: a slice needs a compile-time width (j:j + w)")
    return start, w
  def _index(self, idx) -> tuple[Scalar, Scalar, int | None, int | None]:
    if not (isinstance(idx, tuple) and len(idx) == 2): raise IndexError(f"{self}: index with [row tile, column tile]")
    (i, h), (j, w) = self._slice(idx[0], self.tiles[0]), self._slice(idx[1], self.tiles[1])
    return i, j, h, w
  def __getitem__(self, idx) -> TileView:
    i, j, h, w = self._index(idx)
    return TileView(self, i, j, 1 if h is None else h, 1 if w is None else w)
  def __setitem__(self, idx, value):
    i, j, h, w = self._index(idx)
    if h not in (None, 1): raise IndexError(f"{self}: stores write one row of tiles")
    self.k.store_tiles(self, i, j, self.k._val(value), w)

class TileView:
  """Tiles [i, i+h) x [j, j+w) of a Tensor, not loaded yet: arithmetic loads them into Dst (once), `@` feeds them to
  the matrix unit instead (activations to SrcB, weights to SrcA)."""
  __slots__ = ("t", "i", "j", "h", "w", "_v")
  def __init__(self, t: Tensor, i: Scalar, j: Scalar, h: int, w: int):
    self.t, self.i, self.j, self.h, self.w, self._v = t, i, j, h, w, None
  def __repr__(self) -> str: return f"{self.t.param.name}[{self.i}+{self.h}, {self.j}+{self.w}]"
  def value(self) -> DstBuf:
    if self._v is None:
      if self.h != 1: raise ValueError(f"{self}: only one row of tiles loads into Dst (more is for `@`)")
      self._v = self.t.k.load_tiles(self.t, self.i, self.j, self.w)
    return self._v
  def __matmul__(self, o: TileView) -> MatProduct: return MatProduct(self, o)
  def __add__(self, o): return self.value() + o
  def __radd__(self, o): return o + self.value()
  def __sub__(self, o): return self.value() - o
  def __rsub__(self, o): return o - self.value()
  def __mul__(self, o): return self.value() * o
  def __rmul__(self, o): return o * self.value()
  def __neg__(self): return -self.value()
  @property
  def faces(self) -> int: return self.value().faces

class MatProduct:
  """a @ b, not computed yet: `acc += a @ b` accumulates into acc's Dst tile; anywhere else it becomes a new tile."""
  __slots__ = ("a", "b")
  def __init__(self, a: TileView, b: TileView): self.a, self.b = a, b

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
  """Virtual FP32/INT32 Dst register slice (N x 8x16 faces). Python vector operators emit SFPU ops into its Kernel."""
  __slots__ = ("name", "faces", "base", "fmt", "_k")
  def __init__(self, name: str, faces: int, base: int | None = None, fmt: DType = dtypes.fp32, k: Kernel | None = None):
    self.name, self.faces, self.base, self.fmt, self._k = name, faces, base, fmt, k
  def __repr__(self) -> str: return f"d:{self.name}({self.faces}f" + (f"@{self.base}" if self.base is not None else "") + ")"
  def __hash__(self) -> int: return hash(self.name)
  def __eq__(self, other: object) -> bool: return isinstance(other, DstBuf) and self.name == other.name

  @property
  def k(self) -> Kernel:
    if self._k is None: raise RuntimeError(f"DstBuf {self.name} is not attached to a Kernel")
    return self._k
  def __add__(self, o: VecSrc) -> DstBuf: return self.k._binary(VecBin.ADD, self, o)
  def __radd__(self, o: VecSrc) -> DstBuf: return self.k._binary(VecBin.ADD, self, o)
  def __matmul__(self, o): raise TypeError("`@` takes tensor tiles (t[i, j:j + w]), not values already in Dst")
  def __sub__(self, o: VecSrc) -> DstBuf: return self.k._binary(VecBin.SUB, self, o)
  def __rsub__(self, o: float | int) -> DstBuf: return self.k._binary(VecBin.ADD, -self, o)
  def __mul__(self, o: VecSrc) -> DstBuf: return self.k._binary(VecBin.MUL, self, o)
  def __rmul__(self, o: VecSrc) -> DstBuf: return self.k._binary(VecBin.MUL, self, o)
  def __neg__(self) -> DstBuf: return self.k._unary(VecUnary.NEG, self)
  def __and__(self, o: VecSrc) -> DstBuf: return self.k._binary(VecBin.AND, self, o)
  def __or__(self, o: VecSrc) -> DstBuf: return self.k._binary(VecBin.OR, self, o)
  def __iadd__(self, o: VecSrc) -> DstBuf: return self.k._binary(VecBin.ADD, self, o, self)
  def __isub__(self, o: VecSrc) -> DstBuf: return self.k._binary(VecBin.SUB, self, o, self)
  def __imul__(self, o: VecSrc) -> DstBuf: return self.k._binary(VecBin.MUL, self, o, self)

@dataclass(frozen=True, slots=True)
class Rect:
  x0: SVal | int; y0: SVal | int; x1: SVal | int; y1: SVal | int
  def __repr__(self) -> str: return f"@({self.x0}..{self.x1},{self.y0}..{self.y1})"

_COMMUTATIVE = {"add", "mul", "and", "or", "xor", "eq", "ne"}

class SVal:
  """Virtual 32-bit scalar value; Python arithmetic emits scalar IR ops into the owning Kernel."""
  __slots__ = ("_k", "id", "name", "mut")
  def __init__(self, k: Kernel, sid: int, name: str = "", mut: bool = False):
    self._k, self.id, self.name, self.mut = k, sid, name or f"s{sid}", mut
  def __repr__(self) -> str: return self.name
  def __hash__(self) -> int: return hash(self.id)
  def __bool__(self): raise TypeError(f"{self.name} is a device value; use it in a @bh.kernel / @bh.func `if`, or k.if_()")
  def _bin(self, op: str, other: SVal | int) -> SVal: return self._k._sbin(op, self, other)
  def __add__(self, o): return self._bin("add", o)
  def __radd__(self, o): return self._k._sbin("add", o, self)
  def __sub__(self, o): return self._bin("sub", o)
  def __rsub__(self, o): return self._k._sbin("sub", o, self)
  def __mul__(self, o): return self._bin("mul", o)
  def __rmul__(self, o): return self._k._sbin("mul", o, self)
  def __floordiv__(self, o): return self._bin("div", o)
  def __mod__(self, o): return self._bin("rem", o)
  def __and__(self, o): return self._bin("and", o)
  def __or__(self, o): return self._bin("or", o)
  def __xor__(self, o): return self._bin("xor", o)
  def __lshift__(self, o): return self._bin("shl", o)
  def __rshift__(self, o): return self._bin("shr", o)
  def eq(self, o): return self._bin("eq", o)
  def ne(self, o): return self._bin("ne", o)
  def lt(self, o): return self._bin("lt", o)
  def le(self, o): return self._bin("le", o)
  def gt(self, o): return self._bin("gt", o)
  def ge(self, o): return self._bin("ge", o)
  def set(self, val: Scalar) -> SVal:
    if not self.mut: raise ValueError(f"{self.name} is not mutable; create it with k.var()")
    self._k._emit(SMov(self, val)); return self

Scalar = SVal | int
VecSrc = DstBuf | float | int | SVal

def tile_row_off(r: Scalar, dtype: DType = dtypes.bf16) -> Scalar:
  """Byte offset of face-0/face-2 row `r` (0..31) inside a standard 32x32 Blackhole tile (cols 16..31 at +face_bytes)."""
  if dtype is dtypes.bf16: return (r >> 4) * 1024 + (r & 15) * 32
  if dtype is dtypes.fp32: return (r >> 4) * 2048 + (r & 15) * 64
  raise ValueError(f"tile_row_off supports bf16/fp32, got {dtype}")

def tile_elem_off(r: Scalar, c: Scalar, dtype: DType = dtypes.bf16) -> Scalar:
  """Byte offset of element `(r, c)` inside a horizontal strip of 32x32 Blackhole tiles."""
  if dtype is dtypes.bf16: return (c >> 5) * 2048 + (r >> 4) * 1024 + ((c >> 4) & 1) * 512 + (r & 15) * 32 + (c & 15) * 2
  if dtype is dtypes.fp32: return (c >> 5) * 4096 + (r >> 4) * 2048 + ((c >> 4) & 1) * 1024 + (r & 15) * 64 + (c & 15) * 4
  raise ValueError(f"tile_elem_off supports bf16/fp32, got {dtype}")

# ---- Operations ----

@dataclass(slots=True)
class SImm: dst: SVal; val: int
@dataclass(slots=True)
class SMov: dst: SVal; val: Scalar
@dataclass(slots=True)
class SArg: dst: SVal; offset: int
@dataclass(slots=True)
class SCore: dst: SVal; field: Literal["x", "y", "id", "device"]
@dataclass(slots=True)
class SBin: dst: SVal; op: str; a: Scalar; b: Scalar
@dataclass(slots=True)
class SLd: dst: SVal; buf: L1Buf; off: Scalar = 0; width: Literal[16, 32] = 32
@dataclass(slots=True)
class SSt: buf: L1Buf; off: Scalar; val: Scalar; width: Literal[16, 32] = 32; role: Role = "brisc"
@dataclass(slots=True)
class L1Copy:   # src None: zero fill
  dst: L1Buf; dst_off: Scalar; src: L1Buf | None; src_off: Scalar; nbytes: int; stride: int = 0; count: int = 1; role: Role = "brisc"

@dataclass(slots=True)
class Loop: iv: SVal; start: Scalar; end: Scalar; step: int; body: list = field(default_factory=list)
@dataclass(slots=True)
class If: cond: SVal; then_body: list = field(default_factory=list); else_body: list = field(default_factory=list)
@dataclass(slots=True)
class Raw: role: Role; body: list = field(default_factory=list)   # `with k.core(role):` ops for one core, as written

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

@dataclass(frozen=True)
class Group:
  """Cores that share data: the rectangles they occupy, the core that reads it for them, and how many they are."""
  rects: tuple[Rect, ...]; leader: tuple[Scalar, Scalar]; members: Scalar

@dataclass(slots=True)
class DmaWait: tid: Scalar; noc: int = 0; bufs: tuple[L1Buf, ...] = (); rd_bufs: tuple[L1Buf, ...] = (); wait_wr: bool = False; sent_only: bool = False   # writes: wait until they left L1 (not for their acks)
@dataclass(slots=True)
class DmaWr: ext: Param; ext_off: Scalar; l1: L1Buf; l1_off: Scalar; nbytes: Scalar; stride: tuple[Scalar, Scalar, Scalar] | None = None; noc: int = 1; tid: Scalar | None = None; auto_route: bool = False; ahead: Scalar = 0
@dataclass(slots=True)
class DmaMcast: l1_dst: L1Buf; l1_src: L1Buf; rect: Rect; nbytes: Scalar; flag: SFlag | None; val: Scalar; noc: int = 0; include_self: bool = True; off: Scalar = 0; idx: Scalar = 0; dst_off: Scalar | None = None; device: Scalar | None = None
@dataclass(slots=True)
class BroadcastReady:
  buf: L1Buf; rect: Rect; nbytes: Scalar; after: SFlag; delivered: SFlag; epoch: Scalar; multiple: Scalar
@dataclass(slots=True)
class DmaPut: l1_dst: L1Buf; l1_src: L1Buf; remote: tuple[Scalar, Scalar]; nbytes: Scalar; noc: int = 0; off: Scalar = 0; dst_off: Scalar | None = None; flag: SFlag | None = None; delta: Scalar = 1; idx: Scalar = 0; device: Scalar | None = None
@dataclass(slots=True)
class SyncSet: flag: SFlag; idx: Scalar; val: Scalar; role: Role = "brisc"
@dataclass(slots=True)
class SyncAdd: flag: SFlag; idx: Scalar; delta: Scalar; remote: tuple[Scalar, Scalar] | None = None; noc: int = 1; device: Scalar | None = None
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
class MatmulTile: dst: DstBuf; fid: int = 2; xpose_a: bool = False; keep_a: bool = False; keep_b: bool = False
@dataclass(slots=True)
class Mvmul:
  """dst (one 8x16 face) += sum over t < n of SrcB rows [8t, 8t+8) @ SrcA rows [16t, 16t+16): n K steps of one MVMUL
  each (n <= 4: a SrcA bank is 64 rows), repeated over `fid` fidelity phases (4: exact for bf16 x bf16)."""
  dst: DstBuf; n: int; fid: int = 4; keep_a: bool = False; keep_b: bool = False
@dataclass(slots=True)
class FpuElw:
  op: FpuOp; dst: DstBuf; n: int; bcast: Broadcast = Broadcast.NONE; acc: bool = False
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
class VReduce: op: Reduce; axis: Axis; dst: DstBuf; src: DstBuf; n: int
@dataclass(slots=True)
class VTileReduce: op: Reduce; width: Literal[16, 32]; dst: DstBuf; src: DstBuf
@dataclass(slots=True)
class VColMask: dst: DstBuf; cmp: Cmp; bound: Scalar; fill: float = float("-inf"); causal: bool = False
@dataclass(slots=True)
class VColInsert: dst: DstBuf; src: DstBuf; col: Scalar
@dataclass(slots=True)
class VColBcast: dst: DstBuf; src: DstBuf; col: Scalar
@dataclass(slots=True)
class VRelativeShift: dst: DstBuf; previous: DstBuf
@dataclass(slots=True)
class VBcast: axis: Axis; dst: DstBuf; src: DstBuf; n: int
@dataclass(slots=True)
class VRowReduce: op: Reduce; dst: DstBuf; src: DstBuf; n: int   # 8-row blocks: n faces -> 1 face, row result in all 16 columns
@dataclass(slots=True)
class VExpand: dst: DstBuf; src: DstBuf; n: int   # 1 face -> n faces

# Internal sync ops inserted mechanically by split.py (never written by users)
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

# ---- Kernel Builder ----

class Kernel:
  """Builds one kernel: call its methods in program order (`k.l1`, `k.dma_read`, `k.load`, `k.exp`, ...), then
  `k.compile()` (`@bh.kernel` does this and launches it). Ops go into one traced stream that split.py divides across the 5 cores and
  syncs; `with k.core(role):` blocks are hand-written for one core. tile_rows < 32 lets row-local ops skip padding rows."""
  def __init__(self, name: str = "kernel", grid: tuple[int, ...] | None = (14, 10), *, tile_rows: int = 32, worker_count: int | None = None):
    if tile_rows not in (4, 8, 16, 32): raise ValueError("tile_rows must be 4, 8, 16 or 32")
    self.name, self.grid, self.tile_rows = name, grid, tile_rows
    self._worker_count = worker_count
    self.dma_cap: int | None = None   # DRAM transfers in flight per core (None: split.dma_cap's measured default)
    self.params: list[Param] = []
    self.l1_bufs: list[L1Buf] = []
    self.sflags: list[SFlag] = []
    self.dst_bufs: list[DstBuf] = []
    self.body: list = []
    self._stack: list[list] = [self.body]
    # One entry per open scope: (CSE cache, node that owns the scope, barrier). Pure scalar ops are placed in the
    # outermost scope where their operands exist (hoisted out of loops/ifs) and reused by any scope inside it.
    self._scopes: list[tuple[dict, object, bool]] = [({}, None, False)]
    self._sdepth: dict[int, int] = {}   # SVal id -> scope depth it is defined at
    self._sdef: dict[int, tuple] = {}   # SVal id -> (op, a, b) of the SBin that made it
    self._next_s, self._next_arg = 0, 0
    self._next_l1, self._next_sf, self._next_dst = 0, 0, 0
    self._next_tid: dict[int, int] = {0: 4, 1: 4}   # TIDs 0..3 reserved for fw/sync_rd/sync_wr/mcast+atomic
    self._batch_tid: dict[int, int | None] = {0: None, 1: None}
    self._dma_batch: dict[int, tuple[int, list[L1Buf], list[L1Buf], list[int], list[bool]] | None] = {0: None, 1: None}
    self._core_cache: dict[str, SVal] = {}
    self._epilogue: list = []
    self._role: Role | None = None   # set inside `with k.core(...)`
    self._program = None   # set by compile(); the kernel is frozen after that

  @contextmanager
  def core(self, role: Core | Role):
    """Hand-written block: the ops inside run on this one core exactly as written, nothing is inserted inside it.
    It can sit anywhere in a traced kernel; split.py syncs it with the traced ops around it as one op of that core."""
    if self._role is not None: raise ValueError(f"core({role!r}) nested inside core({self._role!r})")
    node = self._emit(Raw(Core(role).value))
    self._role = node.role
    try:
      with self._scope(node.body, node, barrier=True): yield
    finally: self._role = None

  def on_exit(self, fn):
    """Call fn() at the end of the kernel body (when it compiles), e.g. to drain a broadcast's flags."""
    self._epilogue.append(fn)

  def run_epilogue(self):
    while self._epilogue:
      fns, self._epilogue = self._epilogue, []
      for fn in fns: fn()

  def alloc_tids(self, count: int, *, noc: int = 0) -> int:
    if count < 1: raise ValueError(f"alloc_tids requires count >= 1, got {count}")
    base = self._next_tid[noc]
    if base + count > 16: raise ValueError(f"NoC{noc} async TID pool exhausted ({base} + {count} > 16)")
    self._next_tid[noc] = base + count
    return base

  def _open(self):
    if self._program is not None: raise RuntimeError(f"kernel {self.name} is already compiled; build a new Kernel to change it")
  def _emit(self, op): self._open(); self._stack[-1].append(op); return op
  @contextmanager
  def _scope(self, body: list, node, barrier: bool = False, iv: SVal | None = None):
    self._stack.append(body); self._scopes.append(({}, node, barrier))
    if iv is not None: self._sdepth[iv.id] = len(self._stack) - 1
    try: yield
    finally: self._stack.pop(); self._scopes.pop()
  def _new_s(self, name: str = "") -> SVal:
    s = SVal(self, self._next_s, name); self._sdepth[s.id] = len(self._stack) - 1; self._next_s += 1; return s
  def _sbin(self, op: str, a: Scalar, b: Scalar) -> SVal:
    if op == "add":
      if b == 0 and isinstance(a, SVal): return a
      if a == 0 and isinstance(b, SVal): return b
    elif op == "sub" and b == 0 and isinstance(a, SVal): return a
    elif op == "mul":
      if b == 1 and isinstance(a, SVal): return a
      if a == 1 and isinstance(b, SVal): return b
    elif op in ("div", "shl", "shr") and b == (1 if op == "div" else 0) and isinstance(a, SVal): return a
    elif op in ("or", "xor"):
      if b == 0 and isinstance(a, SVal): return a
      if a == 0 and isinstance(b, SVal): return b
    if op == "sub" and isinstance(a, SVal) and isinstance(b, int): op, b = "add", -b
    if isinstance(a, SVal) and isinstance(b, int) and (da := self._sdef.get(a.id)) and isinstance(da[2], int):
      if op == da[0] == "mul": return self._sbin("mul", da[1], da[2] * b)       # (x*c1)*c2 -> x*(c1*c2)
      if op == da[0] == "add": return self._sbin("add", da[1], da[2] + b)       # (x+c1)+c2 -> x+(c1+c2)
    if isinstance(a, SVal) and a.mut or isinstance(b, SVal) and b.mut: d = self._new_s(); self._emit(SBin(d, op, a, b)); return d
    ka, kb = (("s", x.id) if isinstance(x, SVal) else ("i", x) for x in (a, b))
    key = (op, *sorted((ka, kb))) if op in _COMMUTATIVE else (op, ka, kb)
    if (d := next((sc[0][key] for sc in reversed(self._scopes) if key in sc[0]), None)) is not None: return d
    t = max([self._sdepth[x.id] for x in (a, b) if isinstance(x, SVal)] +
            [i for i, sc in enumerate(self._scopes) if sc[2]] + [0])
    t = next(i for i in range(len(self._stack) - 1, -1, -1) if i <= t or isinstance(self._scopes[i][1], If))
    d = self._new_s(); self._sdepth[d.id], self._sdef[d.id] = t, (op, a, b)
    self._scopes[t][0][key] = d
    if t == len(self._stack) - 1: self._emit(SBin(d, op, a, b))
    else:   # hoist: just before the construct that opened scope t+1
      self._open(); body, node = self._stack[t], self._scopes[t + 1][1]
      body.insert(max(i for i, x in enumerate(body) if x is node), SBin(d, op, a, b))
    return d

  # ---- Declarations ----
  def param(self, name: str, space: Space = Space.DRAM, dtype: DType = dtypes.bf16) -> Param:
    """A Buffer argument: one u64 slot (its address) in the arg block."""
    self._open()
    p = Param(name, self._next_arg, space, dtype); self._next_arg += 8; self.params.append(p); return p
  def arg_u32(self, name: str) -> SVal:
    """A 32-bit scalar argument (one u64 slot), read at this point of the program."""
    p = self.param(name, Space.ARG, dtypes.u32)
    d = self._new_s(name); self._emit(SArg(d, p.offset)); return d
  def l1(self, nbytes: int, *, depth: int = 1, grid: bool = False, at: int | None = None, name: str | None = None, dtype: DType | None = None) -> L1Buf:
    self._open()
    if name is None: name = f"l1_{self._next_l1}"; self._next_l1 += 1
    b = L1Buf(name, nbytes, depth, grid, at, dtype); self.l1_bufs.append(b); return b
  def tiles(self, dtype: DType, count: int = 1, *, depth: int = 1, grid: bool = False) -> L1Buf:
    """Allocate count physical tiles per L1 slot, including block-format exponents."""
    if not isinstance(count, int) or count < 1: raise ValueError("tile count must be a positive compile-time integer")
    return self.l1(count * dtype.tile_bytes, depth=depth, grid=grid, dtype=dtype)

  def read_tiles(self, src: Param, start: Scalar = 0, count: int = 1, *, dtype: DType | None = None) -> L1Buf:
    """Stage contiguous full tiles starting at a tile index in external memory."""
    fmt = dtype or src.fmt
    buf = self.tiles(fmt, count)
    self.dma_read(buf, src, buf.nbytes, ext_off=start * fmt.tile_bytes)
    return buf

  def write_tile(self, dst: Param, index: Scalar, value: DstBuf, *, dtype: DType | None = None, depth: int = 1):
    """Pack a full tile and write it at a tile index in external memory."""
    if value.faces != 8: raise ValueError("write_tile needs a full 32x32 tile")
    fmt = dtype or dst.fmt
    buf = self.tiles(fmt, depth=depth)
    self.store(buf, value)
    self.dma_write(dst, buf, buf.nbytes, ext_off=index * fmt.tile_bytes)

  def tensor(self, name: str, dtype: DType, layout: Layout, size: tuple[int, ...], space: Space = Space.DRAM) -> Tensor:
    """A tiled tensor argument (what a tiled Buffer becomes in a @bh.kernel)."""
    if layout.cols != 16 or layout.rows not in (8, 16): raise NotImplementedError(f"kernels use T(8) / T(16) tensors so far, got {layout}")
    if dtype not in (dtypes.bf16, dtypes.fp32): raise NotImplementedError(f"tensor dtype {dtype} (bf16 / fp32 so far)")
    return Tensor(self, self.param(name, space, dtype), layout, layout.tiles(size), tuple(size))
  def load_tiles(self, t: Tensor, i: Scalar, j: Scalar, w: int = 1) -> DstBuf:
    """Tiles (i, j..j+w) of a T(8) tensor as one w-face Dst value (staged through L1)."""
    tb = t.tile_bytes
    if t.l1 is not None: return self.load(t.l1, t.dtype, faces=w * t.layout.rows // 8, off=(i * t.tiles[1] + j) * tb)
    if t.shared is not None:
      buf = self._fill(t, w * tb, 1, 0, (i * t.tiles[1] + j) * tb)
      return self.load(buf, t.dtype, faces=w * t.layout.rows // 8)
    buf = self.l1(w * tb, depth=4, dtype=t.dtype)
    self.dma_read(buf, t.param, w * tb, ext_off=(i * t.tiles[1] + j) * tb)
    return self.load(buf, t.dtype, faces=w * t.layout.rows // 8)
  def _tiles_to(self, v: TileView, reg: SrcReg) -> None:
    """Unpack the tiles of a view into SrcA / SrcB, in order (row-major over the view), staged through L1 unless
    the tensor is already there."""
    t, tb = v.t, v.t.tile_bytes
    faces = v.h * v.w * t.layout.rows // 8
    if t.l1 is not None:
      if v.h != 1: raise NotImplementedError(f"{v}: multi-row views of an L1 tensor")
      self.load(t.l1, t.dtype, faces=faces, off=(v.i * t.tiles[1] + v.j) * tb, out=reg); return
    if t.shared is not None:
      buf = self._fill(t, v.w * tb, v.h, t.tiles[1] * tb, (v.i * t.tiles[1] + v.j) * tb)
      self.load(buf, t.dtype, faces=faces, out=reg); return
    buf = self.l1(v.h * v.w * tb, depth=4, dtype=t.dtype)
    for r in range(v.h):   # each row of tiles is contiguous; rows are a band apart
      self.dma_read(buf, t.param, v.w * tb, l1_off=r * v.w * tb, ext_off=((v.i + r) * t.tiles[1] + v.j) * tb)
    self.load(buf, t.dtype, faces=faces, out=reg)

  def matmul(self, acc: DstBuf, p: MatProduct, *, fid: int = 4) -> DstBuf:
    """acc (one 8x16 tile) += a @ b: a = x[i, k:k + n] (T(8): 8 rows x 16n of K), b = w[k:k + n, j] (T(16): 16n of K x
    16 columns), n <= 4. a unpacks to SrcB, b to SrcA, one MVMUL per K tile."""
    a, b = p.a, p.b
    if a.t.layout.rows != 8 or b.t.layout.rows != 16: raise ValueError(f"{a} @ {b}: x must be T(8), w T(16)")
    if a.h != 1 or b.w != 1 or a.w != b.h: raise ValueError(f"{a} @ {b}: need x[i, k:k + n] @ w[k:k + n, j]")
    if not 1 <= a.w <= 4: raise ValueError(f"{a} @ {b}: 1..4 K tiles per product (one SrcA bank)")
    if a.t.dtype is not dtypes.bf16 or b.t.dtype is not dtypes.bf16: raise NotImplementedError("bf16 operands so far")
    if acc.faces != 1: raise ValueError(f"matmul accumulates into one 8x16 tile, got {acc}")
    self._tiles_to(a, SrcReg.B)
    self._tiles_to(b, SrcReg.A)
    self._emit(Mvmul(acc, a.w, fid))
    return acc

  # ---- Groups: cores that share data, and the one that reads it for them ----
  def _gy(self) -> int: return self.grid[1] if self.grid is not None and len(self.grid) == 2 else 10
  @property
  def all(self) -> Group:
    """Every core of the launch; core (0, 0) reads (a partial last column is its own rectangle)."""
    gy = self._gy(); cols, rem = divmod(self.worker_count, gy)
    rects = ((Rect(0, 0, cols - 1, gy - 1),) if cols else ()) + ((Rect(cols, 0, cols, rem - 1),) if rem else ())
    return Group(rects, (0, 0), self.worker_count)
  @property
  def column(self) -> Group:
    """This core's launch column; its first row reads."""
    gy = self._gy(); cols, rem = divmod(self.worker_count, gy)
    x = self.core_x
    rows: Scalar = gy if not rem else gy - (gy - rem) * x.eq(cols)
    return Group((Rect(x, 0, x, rows - 1),), (x, 0), rows)
  @property
  def row(self) -> Group:
    """This core's launch row; its first column reads."""
    gy = self._gy(); cols, rem = divmod(self.worker_count, gy)
    y = self.core_y
    n: Scalar = cols if not rem else cols + y.lt(rem)
    return Group((Rect(0, y, n - 1, y),), (0, y), n)

  # ---- Placement: where a tensor's tiles live while the kernel uses them ----
  def copy(self, region: Tensor | TileView, group: Group | None = None) -> Tensor:
    """A copy of a tensor (or of one row band of it, `x[i, :]` / `x[i, j:j + w]`) in L1; indexing the result reads L1.
    group None: this core reads its own copy (one DMA; a 2-deep slot, so in a loop the next copy's read overlaps).
    group given: the group's first core reads it once and multicasts it into every member's L1 (NoC1, 16 KB pieces,
    one flag; bench/mcast.py: ~48-55 GB/s into each of 130 cores, vs ~4 when every core reads DRAM itself); a shared
    copy is made once, outside loops."""
    v = region if isinstance(region, TileView) else TileView(region, 0, 0, region.tiles[0], region.tiles[1])
    t = v.t
    if t.l1 is not None or t.shared is not None: raise ValueError(f"{t} is already in L1 or streamed")
    if not (v.h == 1 or (isinstance(v.j, int) and v.j == 0 and v.w == t.tiles[1])):
      raise ValueError(f"copy {v}: one row band, or whole bands (contiguous tiles)")
    tb = t.tile_bytes
    nbytes, ext_off = v.h * v.w * tb, (v.i * t.tiles[1] + v.j) * tb
    if group is None:
      buf = self.l1(nbytes, depth=2, dtype=t.dtype)
      self.dma_read(buf, t.param, nbytes, ext_off=ext_off)
    else:
      if len(self._stack) > 1: raise ValueError(f"copy {v} to a group: shared copies are made once, outside loops and ifs")
      buf = self._shared_copy(t, nbytes, ext_off, group)
    return Tensor(self, t.param, t.layout, (v.h, v.w), t.shape, buf)

  def _shared_copy(self, t: Tensor, total: int, ext_off: Scalar, group: Group, chunk: int = 16384, depth: int = 4) -> L1Buf:
    """The group's leader reads `total` bytes in `chunk` pieces on BRISC (`depth` in flight); its NCRISC multicasts each
    piece as it lands to the group's rectangles, payload only, then one flag after the last. Everyone waits here."""
    buf = self.l1(total, grid=True, dtype=t.dtype, name=f"copy_{t.param.name}_{self._next_l1}")
    full, tail = divmod(total, chunk)
    n = full + (tail > 0)
    landed, got = self.sflag(grid=True), self.sflag(grid=True)
    tid = self.alloc_tids(depth)
    def size(i):   # bytes of piece i: chunk, except the tail piece (i == full)
      if not tail: return chunk
      return chunk - (i // full) * (chunk - tail) if full else tail
    lx, ly = group.leader
    producer = self.core_x.eq(lx) & self.core_y.eq(ly)
    with self.core("brisc"):
      with self.if_(producer):
        with self.loop(0, n + depth - 1) as i:
          with self.if_(i.lt(n)):
            self.dma_read(buf, t.param, size(i), l1_off=i * chunk, ext_off=ext_off + i * chunk, tid=tid + i % depth)
          j = i - (depth - 1)
          with self.if_(j.ge(0)):
            self.dma_wait(tid + j % depth)
            self.sync_set(landed, j + 1)
    if not (isinstance(group.members, int) and group.members == 1):
      with self.core("ncrisc"):
        with self.if_(producer):
          with self.loop(0, n - 1) as i:   # every piece but the last: payload only
            self.wait(landed, i + 1, role="ncrisc")
            for r in group.rects: self.dma_mcast(buf, buf, r, chunk, None, 0, noc=1, off=i * chunk, include_self=False)
          self.wait(landed, n, role="ncrisc")
          for r in group.rects: self.dma_mcast(buf, buf, r, tail or chunk, got, 1, noc=1, off=(n - 1) * chunk, include_self=False)
    with self.if_(producer): self.wait(landed, n)
    with self.if_(producer.eq(0)): self.wait(got, 1)
    return buf

  def stream(self, t: Tensor, group: Group | None = None, *, slots: int = 4) -> Tensor:
    """t streamed through a ring in L1 as it is indexed. group None: each core reads its own (what plain indexing
    already does). group given: each load is read once by the group's first core and multicast into a ring of `slots`
    in every member's L1 (bench/ring.py: 13 column rings of 10 deliver ~34 GB/s into each core, DRAM-bound). Every
    member must make the same loads in the same order (indices and loop bounds independent of the member)."""
    if group is None: return t
    if t.l1 is not None or t.shared is not None: raise ValueError(f"{t} is already in L1 or streamed")
    if len(group.rects) != 1: raise NotImplementedError("streams to a group of more than one rectangle")
    return Tensor(self, t.param, t.layout, t.tiles, t.shape, shared=(group, slots))
  def _fill(self, t: Tensor, nbytes: int, rows: int, stride: int, ext_off: Scalar) -> L1Buf:
    group, slots = t.shared
    if nbytes % 64 or stride % 64 or stride // 64 >= 1 << 16 or nbytes >= 1 << 24 or rows >= 256:
      raise ValueError(f"stream fill of {rows} x {nbytes} B every {stride} B is out of range")
    buf = self.l1(rows * nbytes, depth=slots, dtype=t.dtype)
    flag = self.sflag(2 + slots, grid=True)
    self._emit(StreamFill(buf, t.param, ext_off, nbytes, rows, stride, flag, group.rects[0], group.leader, group.members))
    return buf

  # ---- Values ----
  def zeros(self, tiles: int = 1) -> DstBuf:
    """`tiles` 8x16 tiles of zeros in Dst (an accumulator)."""
    return self.vimm(0.0, tiles)
  def full(self, value: float | SVal, tiles: int = 1) -> DstBuf: return self.vimm(value, tiles)

  def store_tiles(self, t: Tensor, i: Scalar, j: Scalar, value: DstBuf, w: int | None = None):
    if w is not None and w != value.faces: raise ValueError(f"storing {value.faces} tiles into a {w}-tile slice of {t}")
    tb = t.tile_bytes
    buf = self.l1(value.faces * tb, depth=4, dtype=t.dtype)
    self.store(buf, value, t.dtype, edge=self._edge_mask(t, j, value.faces))
    self.dma_write(t.param, buf, value.faces * tb, ext_off=(i * t.tiles[1] + j) * tb)
  def _edge_mask(self, t: Tensor, j: Scalar, w: int) -> Scalar | None:
    """Pack mask keeping the real columns of the last column tile when this store reaches it (None: no padding)."""
    if not (r := t.shape[-1] % 16): return None
    m = (1 << r) - 1
    if isinstance(j, int): return m if j + w == t.tiles[1] else None
    return ((j + w).eq(t.tiles[1]) * (0xFFFF ^ m)) ^ 0xFFFF

  def sflag(self, count: int = 1, *, grid: bool = False, at: int | None = None, name: str | None = None) -> SFlag:
    self._open()
    if name is None: name = f"sf_{self._next_sf}"; self._next_sf += 1
    f = SFlag(name, count, grid, at); self.sflags.append(f); return f
  def dst(self, faces: int, *, base: int | None = None, dtype: DType = dtypes.fp32, name: str | None = None) -> DstBuf:
    self._open()
    if name is None: name = f"d_{self._next_dst}"; self._next_dst += 1
    d = DstBuf(name, faces, base, dtype, k=self); self.dst_bufs.append(d); return d
  def dst_zeros(self, faces: int, *, base: int | None = None, dtype: DType = dtypes.fp32, name: str | None = None) -> DstBuf:
    d = self.dst(faces, base=base, dtype=dtype, name=name); self.zero(d); return d

  # ---- Scalars & core identity (identity is hoisted to the kernel prologue so any branch/core can read it) ----
  def _core(self, field: Literal["x", "y", "id", "device"]) -> SVal:
    if self._role is not None:   # hand-written block: read it right here, in this core
      d = self._new_s(f"core_{field}"); self._emit(SCore(d, field)); return d
    if field not in self._core_cache:
      self._open(); d = self._new_s(f"core_{field}"); self.body.insert(0, SCore(d, field)); self._core_cache[field] = d
      self._sdepth[d.id] = 0
    return self._core_cache[field]
  @property
  def core_x(self) -> SVal: return self._core("x")
  @property
  def core_y(self) -> SVal: return self._core("y")
  @property
  def core_id(self) -> SVal:
    """This core's index in the launch, 0..num_cores-1 (column-major over the launch grid)."""
    if self.grid is not None and len(self.grid) == 2 and self.grid[1] != 10 and self._role is None:
      return self.core_x * self.grid[1] + self.core_y   # hardware CORE_ID counts 10 rows per column
    return self._core("id")
  @property
  def num_cores(self) -> int: return self.worker_count
  @property
  def core_device(self) -> SVal: return self._core("device")
  def imm(self, val: int, name: str = "") -> SVal: d = self._new_s(name); self._emit(SImm(d, val)); return d
  def var(self, init: Scalar = 0, name: str = "") -> SVal: d = self._new_s(name); d.mut = True; self._emit(SMov(d, init)); return d
  def sld(self, buf: L1Buf, off: Scalar = 0, name: str = "", *, width: Literal[16, 32] = 32) -> SVal:
    d = self._new_s(name); self._emit(SLd(d, buf, off, width)); return d
  def sld16(self, buf: L1Buf, off: Scalar = 0, name: str = "") -> SVal: return self.sld(buf, off, name, width=16)
  def sst(self, buf: L1Buf, off: Scalar, val: Scalar, *, width: Literal[16, 32] = 32, role: Role = "brisc"):
    return self._emit(SSt(buf, off, val, width, role))
  def sst16(self, buf: L1Buf, off: Scalar, val: Scalar, *, role: Role = "brisc"): return self.sst(buf, off, val, width=16, role=role)
  def l1_copy(self, dst: L1Buf, dst_off: Scalar, src: L1Buf, src_off: Scalar, nbytes: int, *,
              stride: int = 0, count: int = 1, role: Role = "brisc"):
    """Fast 4-wide pipelined L1->L1 word copy (`count` blocks of `nbytes`, `stride` apart)."""
    if nbytes <= 0 or nbytes % 4 != 0: raise ValueError(f"l1_copy nbytes={nbytes} must be positive multiple of 4")
    if count < 1: raise ValueError(f"l1_copy count={count} must be >= 1")
    return self._emit(L1Copy(dst, dst_off, src, src_off, nbytes, stride, count, role))
  def l1_zero(self, dst: L1Buf, dst_off: Scalar, nbytes: int, *, stride: int = 0, count: int = 1, role: Role = "brisc"):
    """Fast L1 word zero-fill (`count` blocks of `nbytes`, `stride` apart)."""
    if nbytes <= 0 or nbytes % 4 != 0: raise ValueError(f"l1_zero nbytes={nbytes} must be positive multiple of 4")
    if count < 1: raise ValueError(f"l1_zero count={count} must be >= 1")
    return self._emit(L1Copy(dst, dst_off, None, 0, nbytes, stride, count, role))

  # ---- Structured control flow ----
  @contextmanager
  def loop(self, start: Scalar, end: Scalar, step: int = 1, name: str = ""):
    iv = self._new_s(name or f"i{self._next_s}")
    node = Loop(iv, start, end, step)
    self._emit(node)
    with self._scope(node.body, node, iv=iv): yield iv

  def range(self, start: Scalar, end: Scalar | None = None, step: int = 1):
    """A device loop for code outside the @bh.kernel rewrite (inside kernels, plain `range` does the same)."""
    if end is None: start, end = 0, start
    with self.loop(start, end, step) as iv: yield iv

  @contextmanager
  def if_(self, cond: SVal):
    node = If(cond)
    self._emit(node)
    with self._scope(node.then_body, node): yield node

  @contextmanager
  def else_(self, if_node: If):
    with self._scope(if_node.else_body, if_node, barrier=True): yield   # ops may follow the If before else_


  @property
  def worker_count(self) -> int:
    """Number of workers in this launch. An offline trace defaults to the p150a grid."""
    if self._worker_count is not None: return self._worker_count
    if self.grid is None or self.grid == (14, 10): return 138
    return self.grid[0] if len(self.grid) == 1 else self.grid[0] * self.grid[1]

  # ---- DMA & sync (BRISC = NoC0, NCRISC = NoC1) ----
  @contextmanager
  def dma_batch(self, noc: int = 0):
    """Issue the dma_read()s inside on one NoC transaction id and wait once on exit (syncs non-grid buffers)."""
    if noc not in (0, 1): raise ValueError(f"dma_batch noc must be 0 or 1, got {noc}")
    if self._dma_batch[noc] is not None: raise ValueError(f"nested dma_batch(noc={noc}) is not supported")
    if self._batch_tid[noc] is None: self._batch_tid[noc] = self.alloc_tids(1, noc=noc)
    tid = self._batch_tid[noc]
    assert tid is not None
    bufs: list[L1Buf] = []
    rd_bufs: list[L1Buf] = []
    issued = [0]
    has_wr = [False]
    self._dma_batch[noc] = (tid, bufs, rd_bufs, issued, has_wr)
    try: yield tid
    finally:
      self._dma_batch[noc] = None
      if issued[0]: self._emit(DmaWait(tid, noc, tuple(bufs), tuple(rd_bufs), has_wr[0]))

  def dma_read(self, l1: L1Buf, ext: Param, nbytes: Scalar, *, l1_off: Scalar = 0, ext_off: Scalar = 0, stride=None, noc: int = 0,
               tid: Scalar | None = None):
    """Read nbytes into L1. Synchronous by default; with tid (a NoC transaction id in 4..15, may be runtime) the read is
    only issued, and dma_wait(tid) waits for every read issued with that id (grid buffers only: sync is manual)."""
    if isinstance(ext, Tensor): ext = ext.param
    if tid is None and (batch := self._dma_batch[noc]) is not None:
      btid, bufs, _rd_bufs, issued, _has_wr = batch
      tid = btid
      issued[0] += 1
      if not l1.grid and l1 not in bufs: bufs.append(l1)
    elif tid is not None and not l1.grid:
      raise ValueError("async dma_read (tid=) needs a grid=True L1 buffer (manual sync)")
    return self._emit(DmaRd(l1, l1_off, ext, ext_off, nbytes, stride, noc, tid))
  def dma_wait(self, tid: Scalar, *, noc: int = 0): return self._emit(DmaWait(tid, noc))
  def dma_write(self, ext: Param, l1: L1Buf, nbytes: Scalar, *, ext_off: Scalar = 0, l1_off: Scalar = 0, stride=None, noc: int | None = None,
                tid: Scalar | None = None):
    if isinstance(ext, Tensor): ext = ext.param
    auto_route = noc is None and tid is None and self._dma_batch[1] is None and self._role is None
    if noc is None: noc = 1
    if tid is None and (batch := self._dma_batch[noc]) is not None:
      btid, _bufs, rd_bufs, issued, has_wr = batch
      tid = btid
      issued[0] += 1
      has_wr[0] = True
      if not l1.grid and l1 not in rd_bufs: rd_bufs.append(l1)
    elif tid is not None and not l1.grid:
      raise ValueError("async dma_write (tid=) needs a grid=True L1 buffer (manual sync)")
    return self._emit(DmaWr(ext, ext_off, l1, l1_off, nbytes, stride, noc, tid, auto_route))
  def dma_mcast(self, l1_dst: L1Buf, l1_src: L1Buf, rect: Rect, nbytes: Scalar, flag: SFlag | None, val: Scalar, *, noc: int = 0,
                include_self: bool = True, off: Scalar = 0, idx: Scalar = 0, dst_off: Scalar | None = None,
                device: Scalar | None = None):
    return self._emit(DmaMcast(l1_dst, l1_src, rect, nbytes, flag, val, noc, include_self, off, idx, dst_off, device))
  def broadcast(self, buf: L1Buf, rect: Rect, nbytes: Scalar, *, sender: tuple[Scalar, Scalar], after: SFlag, epoch: Scalar = 1):
    """Broadcast a ready grid buffer in place. Each worker supplies its group's rectangle and sender.
    The payload fits one NoC burst. The sender waits for after >= epoch. Every participant can read the result on return.
    For repeated broadcasts at this site, use increasing epochs and release the buffer before reuse."""
    if not buf.grid: raise ValueError("broadcast requires a grid buffer")
    delivered = self.sflag(grid=True)
    multiple = (rect.x1 - rect.x0) | (rect.y1 - rect.y0)
    with self.if_(self.core_x.eq(sender[0]) & self.core_y.eq(sender[1])):
      self._emit(BroadcastReady(buf, rect, nbytes, after, delivered, epoch, multiple))
    self.wait(delivered, epoch)

  def dma_put(self, l1_dst: L1Buf, l1_src: L1Buf, remote: tuple[Scalar, Scalar], nbytes: Scalar, flag: SFlag | None = None, *,
              delta: Scalar = 1, off: Scalar = 0, dst_off: Scalar | None = None, idx: Scalar = 0, noc: int = 0,
              device: Scalar | None = None):
    """Acked unicast L1->L1 write to worker (x, y) (on this or another device), then optionally flag[idx] += delta there."""
    return self._emit(DmaPut(l1_dst, l1_src, remote, nbytes, noc, off, dst_off, flag, delta, idx, device))
  def sync_set(self, flag: SFlag, val: Scalar, idx: Scalar = 0, *, role: Role = "brisc"):
    return self._emit(SyncSet(flag, idx, val, role))
  def sync_add(self, flag: SFlag, delta: Scalar = 1, *, idx: Scalar = 0, remote=None, noc: int = 1,
               device: Scalar | None = None):
    """flag[idx] += delta locally (BRISC) or, with remote=(x, y) (and optional device=), as a NoC atomic on that worker."""
    return self._emit(SyncAdd(flag, idx, delta, remote, noc, device))
  def wait(self, flag: SFlag, val: Scalar, *, idx: Scalar = 0, mode: WaitMode = WaitMode.GE, role: Role | None = None):
    """Spin until flag[idx] reaches val. Every core waits (ordering all later work) unless role names one."""
    return self._emit(Wait(flag, idx, mode, val, role))

  # Raw sync, only inside `with k.core(...)` (traced code gets these from split.py)
  def _raw(self, what: str) -> Role:
    if self._role is None: raise ValueError(f"{what}() is only for hand-written blocks (inside `with k.core(...)`)")
    return self._role
  def stall(self, stall: str, wait: str): self._raw("stall"); return self._emit(StallOp(stall, wait))
  def sem(self, kind: Literal["post", "get", "wait_zero", "wait_max"], sem: int, stall: str = "math|sync"):
    self._raw("sem"); return self._emit(SemOp(kind, sem, stall))
  def bank(self, kind: Literal["dvalid_a", "dvalid_b", "rel_a", "rel_b", "flip_dst", "drain"]):
    self._raw("bank"); return self._emit(BankOp(kind))

  # ---- L1 <-> registers ----
  @overload
  def load(self, l1: L1Buf, fmt: DType = ..., *, faces: int | None = ..., off: Scalar = ..., xpose: bool = ..., stride: Scalar = ...,
           out: DstBuf | None = ...) -> DstBuf: ...
  @overload
  def load(self, l1: L1Buf, fmt: DType = ..., *, faces: int | None = ..., off: Scalar = ..., xpose: bool = ..., stride: Scalar = ...,
           out: SrcReg) -> SrcReg: ...
  def load(self, l1: L1Buf, fmt: DType | None = None, *, faces: int | None = None, off: Scalar = 0, xpose: bool = False,
           stride: Scalar = 0, out: DstBuf | SrcReg | None = None) -> DstBuf | SrcReg:
    """Unpack `faces` 8x16 faces from L1 into a new Dst value, or into `out` (a DstBuf, SrcReg.A or SrcReg.B)."""
    fmt = fmt or l1.dtype or dtypes.bf16
    if out is None:
      if faces is None and l1.dtype is not None: faces = 8
      if faces is None: raise ValueError("load() needs faces= when out= is not given")
      out = self.dst(faces)
    n = out.faces if isinstance(out, DstBuf) and faces is None else faces
    if n is None: raise ValueError("load() into SrcReg.A/B needs faces=")
    if xpose and out is not SrcReg.A: raise ValueError("hardware face transpose (xpose=True) is only supported on SrcReg.A")
    self._emit(Load(out, l1, off, fmt, n, xpose, stride))
    return out
  def store(self, l1: L1Buf, src: DstBuf, fmt: DType | None = None, *, faces: int | None = None, off: Scalar = 0,
            acc: bool = False, untilize: bool = False, datums: Scalar | None = None, edge: Scalar | None = None):
    return self._emit(Store(l1, off, src, fmt or l1.dtype or dtypes.bf16, src.faces if faces is None else faces, acc, untilize, datums, edge))

  # ---- Matrix unit (FPU) ----
  def zero(self, dst: DstBuf, faces: int | None = None): return self._emit(Zero(dst, dst.faces if faces is None else faces))
  def mvmul_tile(self, acc: DstBuf, *, a: tuple[L1Buf, Scalar, DType] | None = None, b: tuple[L1Buf, Scalar, DType] | None = None,
                 fid: int | None = None, keep_a: bool = False, keep_b: bool = False, xpose_a: bool = False) -> DstBuf:
    if acc.faces != 8: raise ValueError(f"mvmul_tile requires 8-face (32x32) DstBuf, got {acc.faces}")
    if b is not None: self.load(b[0], b[2], off=b[1], faces=4 if self.tile_rows <= 16 and b[2] is dtypes.bf16 else 8, out=SrcReg.B)
    if a is not None: self.load(a[0], a[2], off=a[1], faces=8, xpose=xpose_a, out=SrcReg.A)
    if fid is None:
      fmts = [x[2] for x in (a, b) if x is not None]
      fid = 1 if fmts and any(f is dtypes.bfp4 for f in fmts) else 2
    self._emit(MatmulTile(acc, fid, xpose_a, keep_a, keep_b))
    return acc
  def fpu_elw(self, op: FpuOp, dst: DstBuf, *, faces: int | None = None, bcast: Broadcast = Broadcast.NONE, acc: bool = False,
              keep_a: bool = False, keep_b: bool = False) -> DstBuf:
    self._emit(FpuElw(op, dst, dst.faces if faces is None else faces, bcast, acc, keep_a, keep_b))
    return dst
  def mul_bf16_tiles(self, a: L1Buf, b: L1Buf, *, a_off: Scalar = 0, b_off: Scalar = 0) -> DstBuf:
    """Full-fidelity elementwise BF16 product in FP32 Dst, using the matrix unit."""
    self.load(a, dtypes.bf16, faces=8, off=a_off, out=SrcReg.A)
    self.load(b, dtypes.bf16, faces=8, off=b_off, out=SrcReg.B)
    return self.fpu_elw(FpuOp.MUL, self.dst(8))

  # ---- Vector unit (SFPU): each op makes a new Dst value, or writes `out` ----
  def _out(self, x: DstBuf, out: DstBuf | None, faces: int | None = None) -> DstBuf:
    return self.dst(x.faces if faces is None else faces, dtype=x.fmt) if out is None else out
  def _val(self, x):
    """A Dst value from a value, a tile view (loaded now) or a matrix product (computed into a new tile)."""
    if isinstance(x, TileView): return x.value()
    if isinstance(x, MatProduct): return self.matmul(self.vimm(0.0, 1), x)
    return x
  def _unary(self, op: VecUnary, x: DstBuf, out: DstBuf | None = None) -> DstBuf:
    x = self._val(x)
    res = self._out(x, out); self._emit(VUnary(op, res, x, x.faces)); return res
  def _binary(self, op: VecBin, a: DstBuf, b: VecSrc, out: DstBuf | None = None) -> DstBuf:
    if isinstance(b, MatProduct) and op is VecBin.ADD and out is a: return self.matmul(a, b)   # acc += x @ w
    a, b = self._val(a), self._val(b)
    if isinstance(b, DstBuf) and b.faces != a.faces:   # a one-tile operand repeats across the other's tiles
      if b.faces == 1: b = self.expand(b, a.faces)
      elif a.faces == 1 and out is None: a = self.expand(a, b.faces)
      else: raise ValueError(f"vector op on {a.faces}- and {b.faces}-face values")
    res = self._out(a, out); self._emit(VBin(op, res, a, b, a.faces)); return res
  def expand(self, x: DstBuf, faces: int) -> DstBuf:
    """Repeat a one-tile (8x16) value `faces` times."""
    x = self._val(x)
    if x.faces != 1: raise ValueError(f"expand needs a one-face value, got {x.faces}")
    res = self.dst(faces, dtype=x.fmt); self._emit(VExpand(res, x, faces)); return res
  def row_sum(self, x: DstBuf) -> DstBuf:
    """Per-row sum over all columns of a band of 8x16 tiles: one tile, the row's sum in every column."""
    x = self._val(x)
    res = self.dst(1, dtype=x.fmt); self._emit(VRowReduce(Reduce.ADD, res, x, x.faces)); return res
  def row_max(self, x: DstBuf) -> DstBuf:
    x = self._val(x)
    res = self.dst(1, dtype=x.fmt); self._emit(VRowReduce(Reduce.MAX, res, x, x.faces)); return res
  def vimm(self, val: float | int | SVal, faces: int, *, dtype: DType = dtypes.fp32, out: DstBuf | None = None) -> DstBuf:
    res = self.dst(faces, dtype=dtype) if out is None else out
    self._emit(VImm(res, val, faces, dtype)); return res
  def exp(self, x: DstBuf, out: DstBuf | None = None) -> DstBuf: return self._unary(VecUnary.EXP, x, out)
  def rcp(self, x: DstBuf, out: DstBuf | None = None) -> DstBuf: return self._unary(VecUnary.RCP, x, out)
  def rsqrt(self, x: DstBuf, out: DstBuf | None = None) -> DstBuf: return self._unary(VecUnary.RSQRT, x, out)
  def sqrt(self, x: DstBuf, out: DstBuf | None = None) -> DstBuf: return self._unary(VecUnary.SQRT, x, out)
  def neg(self, x: DstBuf, out: DstBuf | None = None) -> DstBuf: return self._unary(VecUnary.NEG, x, out)
  def rnd_bf16(self, x: DstBuf, out: DstBuf | None = None) -> DstBuf: return self._unary(VecUnary.RND_BF16, x, out)
  def sigmoid(self, x: DstBuf) -> DstBuf: return self.rcp(1.0 + self.exp(self.minimum(-x, 80.0)))
  def tanh(self, x: DstBuf) -> DstBuf: return 1.0 - 2.0 * self.rcp(1.0 + self.exp(self.minimum(x * 2.0, 80.0)))
  def maximum(self, a: DstBuf, b: VecSrc, out: DstBuf | None = None) -> DstBuf: return self._binary(VecBin.MAX, a, b, out)
  def minimum(self, a: DstBuf, b: VecSrc, out: DstBuf | None = None) -> DstBuf: return self._binary(VecBin.MIN, a, b, out)
  def where(self, cmp: Cmp, lhs: DstBuf, rhs: VecSrc, t: VecSrc, f: VecSrc, out: DstBuf | None = None) -> DstBuf:
    res = self._out(lhs, out); self._emit(VSel(res, cmp, lhs, rhs, t, f, lhs.faces)); return res
  def sum(self, x: DstBuf, axis: Axis, out: DstBuf | None = None) -> DstBuf:
    res = self._out(x, out); self._emit(VReduce(Reduce.ADD, axis, res, x, x.faces)); return res
  def max(self, x: DstBuf, axis: Axis, out: DstBuf | None = None) -> DstBuf:
    res = self._out(x, out); self._emit(VReduce(Reduce.MAX, axis, res, x, x.faces)); return res
  def bcast(self, x: DstBuf, axis: Axis, out: DstBuf | None = None) -> DstBuf:
    res = self._out(x, out); self._emit(VBcast(axis, res, x, x.faces)); return res
  def _tile_reduce(self, op: Reduce, width: Literal[16, 32], x: DstBuf, out: DstBuf | None) -> DstBuf:
    res = self._out(x, out, 8)
    if x.faces != 8 or res.faces != 8: raise ValueError("tile reductions need 8-face (32x32) DstBufs")
    self._emit(VTileReduce(op, width, res, x)); return res
  def tile_sum(self, x: DstBuf, out: DstBuf | None = None) -> DstBuf: return self._tile_reduce(Reduce.ADD, 32, x, out)
  def tile_max(self, x: DstBuf, out: DstBuf | None = None) -> DstBuf: return self._tile_reduce(Reduce.MAX, 32, x, out)
  def face_sum(self, x: DstBuf, out: DstBuf | None = None) -> DstBuf: return self._tile_reduce(Reduce.ADD, 16, x, out)
  def col_mask(self, x: DstBuf, cmp: Cmp, bound: Scalar, fill: float = float("-inf"), *, causal: bool = False) -> DstBuf:
    """In place: columns where `col cmp bound` (per row with causal=True: bound + row) become `fill`."""
    if x.faces != 8: raise ValueError("col_mask requires an 8-face (32x32) DstBuf")
    self._emit(VColMask(x, cmp, bound, fill, causal)); return x
  def relative_shift(self, current: DstBuf, previous: DstBuf) -> DstBuf:
    """Skew two column-reversed relative-logit tiles into attention scores, in place.
    Output [r,j] reads [(r), (j-r) % 32] from current if j <= r or previous otherwise."""
    if current.faces != 8 or previous.faces != 8: raise ValueError("relative_shift needs two 32x32 tiles")
    self._emit(VRelativeShift(current, previous)); return current
  def col_insert(self, dst: DstBuf, src: DstBuf, col: Scalar) -> DstBuf:
    """Insert column `col` of `src` (32x32 FP32) into column `col` of `dst`, keeping its other columns."""
    if dst.faces != 8 or src.faces != 8: raise ValueError("col_insert requires 8-face (32x32) DstBufs")
    if isinstance(col, int) and not 0 <= col < 32: raise ValueError(f"col_insert col={col} out of range 0..31")
    self._emit(VColInsert(dst, src, col)); return dst
  def col_bcast(self, src: DstBuf, col: Scalar, out: DstBuf | None = None) -> DstBuf:
    """Broadcast column `col` of `src` (32x32 FP32) across all 32 columns."""
    res = self._out(src, out, 8)
    if res.faces != 8 or src.faces != 8: raise ValueError("col_bcast requires 8-face (32x32) DstBufs")
    if isinstance(col, int) and not 0 <= col < 32: raise ValueError(f"col_bcast col={col} out of range 0..31")
    self._emit(VColBcast(res, src, col)); return res

  def compile(self):
    """Compile to a Program (5 core images + listings). No card needed. Cached: the kernel is frozen afterwards."""
    if self._program is None:
      self.run_epilogue()
      from . import Program
      self._program = Program(self)
    return self._program

  def __repr__(self) -> str:
    def count(ops: list) -> int:
      return sum(count(op.body) if isinstance(op, (Loop, Raw)) else count(op.then_body) + count(op.else_body)
                 if isinstance(op, If) else 1 for op in ops)
    return (f"<Kernel {self.name} grid={self.grid} · {len(self.params)} params · {len(self.l1_bufs)} l1 · "
            f"{len(self.dst_bufs)} dst · {count(self.body)} ops>")

def format_ops(ops: list, indent: int = 0) -> str:
  pad, lines = " " * indent, []
  for op in ops:
    if isinstance(op, Loop):
      lines.append(f"{pad}loop {op.iv} in {op.start}..{op.end} step={op.step}:")
      lines.append(format_ops(op.body, indent + 2))
    elif isinstance(op, If):
      lines.append(f"{pad}if {op.cond}:")
      lines.append(format_ops(op.then_body, indent + 2))
      if op.else_body:
        lines.append(f"{pad}else:")
        lines.append(format_ops(op.else_body, indent + 2))
    else:
      lines.append(f"{pad}{op}")
  return "\n".join(lines)
