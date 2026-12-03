"""Single-stream Blackhole IR: one Python stream that lowers mechanically to 5 RV32IM+Tensix cores."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from typing import Literal
from ..dtype import DType, dtypes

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

class DstMode(Enum):
  DOUBLE = "double"
  FULL   = "full"

class VecUnary(Enum):
  NEG      = "neg"
  ABS      = "abs"
  NOT      = "not"
  EXP      = "exp"
  RCP      = "rcp"
  RSQRT    = "rsqrt"
  SQRT     = "sqrt"
  RND_BF16 = "rnd_bf16"
  CAST_F32 = "cast_f32"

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
  name: str; offset: int; space: Space; fmt: DType = dtypes.bf16; shape: tuple[int, ...] | None = None
  def __repr__(self) -> str: return f"{self.space.value}:{self.name}"

@dataclass(frozen=True, slots=True)
class L1Buf:
  name: str; nbytes: int; depth: int = 1; grid: bool = False; at: int | None = None
  def __repr__(self) -> str: return f"l1:{self.name}" + (f"[x{self.depth}]" if self.depth > 1 else "")

@dataclass(frozen=True, slots=True)
class SFlag:
  name: str; count: int = 1; grid: bool = False; at: int | None = None
  def __repr__(self) -> str: return f"sf:{self.name}"

class DstBuf:
  """Virtual FP32/INT32 Dst register slice (N x 8x16 faces). Supports Python vector operators."""
  __slots__ = ("name", "faces", "base", "layout", "fmt", "_k")
  def __init__(self, name: str, faces: int, base: int | None = None, layout: Literal["face", "tile32"] = "face",
               fmt: DType = dtypes.fp32, k: Kernel | None = None):
    self.name, self.faces, self.base, self.layout, self.fmt, self._k = name, faces, base, layout, fmt, k
  def __repr__(self) -> str: return f"d:{self.name}({self.faces}f" + (f"@{self.base}" if self.base is not None else "") + ")"
  def __hash__(self) -> int: return hash(self.name)
  def __eq__(self, other: object) -> bool: return isinstance(other, DstBuf) and self.name == other.name

  def _require_k(self) -> Kernel:
    if self._k is None: raise RuntimeError(f"DstBuf {self.name} is not attached to a Kernel")
    return self._k
  def _tmp(self) -> DstBuf: return self._require_k().dst(self.faces, fmt=self.fmt)
  def _vbin(self, op: VecBin, other: VecSrc, *, inplace: bool = False) -> DstBuf:
    k = self._require_k()
    out = self if inplace else self._tmp()
    k.vbin(op, out, self, other, self.faces)
    return out

  def __add__(self, o: VecSrc) -> DstBuf: return self._vbin(VecBin.ADD, o)
  def __radd__(self, o: VecSrc) -> DstBuf: return self._vbin(VecBin.ADD, o)
  def __sub__(self, o: VecSrc) -> DstBuf: return self._vbin(VecBin.SUB, o)
  def __rsub__(self, o: float | int) -> DstBuf:
    k = self._require_k()
    neg = self._tmp(); k.vunary(VecUnary.NEG, neg, self, self.faces)
    out = self._tmp(); k.vbin(VecBin.ADD, out, neg, o, self.faces)
    return out
  def __mul__(self, o: VecSrc) -> DstBuf: return self._vbin(VecBin.MUL, o)
  def __rmul__(self, o: VecSrc) -> DstBuf: return self._vbin(VecBin.MUL, o)
  def __neg__(self) -> DstBuf:
    out = self._tmp(); self._require_k().vunary(VecUnary.NEG, out, self, self.faces); return out
  def __and__(self, o: VecSrc) -> DstBuf: return self._vbin(VecBin.AND, o)
  def __or__(self, o: VecSrc) -> DstBuf: return self._vbin(VecBin.OR, o)
  def __iadd__(self, o: VecSrc) -> DstBuf: return self._vbin(VecBin.ADD, o, inplace=True)
  def __isub__(self, o: VecSrc) -> DstBuf: return self._vbin(VecBin.SUB, o, inplace=True)
  def __imul__(self, o: VecSrc) -> DstBuf: return self._vbin(VecBin.MUL, o, inplace=True)

@dataclass(frozen=True, slots=True)
class Rect:
  x0: SVal | int; y0: SVal | int; x1: SVal | int; y1: SVal | int
  def __repr__(self) -> str: return f"@({self.x0}..{self.x1},{self.y0}..{self.y1})"

class SVal:
  """Virtual 32-bit scalar value; Python arithmetic emits scalar IR ops into the owning Kernel."""
  __slots__ = ("_k", "id", "name")
  def __init__(self, k: Kernel, sid: int, name: str = ""): self._k, self.id, self.name = k, sid, name or f"s{sid}"
  def __repr__(self) -> str: return self.name
  def __hash__(self) -> int: return hash(self.id)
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
  def set(self, val: Scalar) -> SVal: self._k._emit(SMov(self, val)); return self

Scalar = SVal | int
VecSrc = DstBuf | float | int | SVal

# ---- Operations ----

@dataclass(slots=True)
class SImm: dst: SVal; val: int
@dataclass(slots=True)
class SMov: dst: SVal; val: Scalar
@dataclass(slots=True)
class SArg: dst: SVal; offset: int
@dataclass(slots=True)
class SCore: dst: SVal; field: Literal["x", "y", "id", "noc", "grid_x", "grid_y", "device", "num_devices"]
@dataclass(slots=True)
class SBin: dst: SVal; op: str; a: Scalar; b: Scalar
@dataclass(slots=True)
class SLd: dst: SVal; buf: L1Buf; off: Scalar = 0; width: Literal[16, 32] = 32
@dataclass(slots=True)
class SSt: buf: L1Buf; off: Scalar; val: Scalar; width: Literal[16, 32] = 32; role: Role = "brisc"
@dataclass(slots=True)
class L1Copy: dst: L1Buf; dst_off: Scalar; src: L1Buf; src_off: Scalar; nbytes: int; stride: int = 0; count: int = 1; role: Role = "brisc"
@dataclass(slots=True)
class L1Zero: dst: L1Buf; dst_off: Scalar; nbytes: int; stride: int = 0; count: int = 1; role: Role = "brisc"

@dataclass(slots=True)
class Loop: iv: SVal; start: Scalar; end: Scalar; step: int; body: list = field(default_factory=list)
@dataclass(slots=True)
class If: cond: SVal; then_body: list = field(default_factory=list); else_body: list = field(default_factory=list)
@dataclass(slots=True)
class DstScope: mode: DstMode; body: list = field(default_factory=list)

# Async DMA & cross-core sync (BRISC = NoC0, NCRISC = NoC1)
@dataclass(slots=True)
class DmaRd: l1: L1Buf; l1_off: Scalar; ext: Param; ext_off: Scalar; nbytes: Scalar; stride: tuple[Scalar, Scalar, Scalar] | None = None; noc: int = 0; tid: Scalar | None = None
@dataclass(slots=True)
class DmaWait: tid: Scalar; noc: int = 0; bufs: tuple[L1Buf, ...] = (); rd_bufs: tuple[L1Buf, ...] = (); wait_wr: bool = False
@dataclass(slots=True)
class DmaWr: ext: Param; ext_off: Scalar; l1: L1Buf; l1_off: Scalar; nbytes: Scalar; stride: tuple[Scalar, Scalar, Scalar] | None = None; noc: int = 1; tid: Scalar | None = None
@dataclass(slots=True)
class DmaMcast: l1_dst: L1Buf; l1_src: L1Buf; rect: Rect; nbytes: Scalar; flag: SFlag; val: Scalar; noc: int = 0; include_self: bool = True; off: Scalar = 0; idx: Scalar = 0; dst_off: Scalar | None = None; device: Scalar | None = None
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
class Store: l1: L1Buf; off: Scalar; src: DstBuf; fmt: DType; n: int; acc: bool = False; untilize: bool = False; datums: Scalar | None = None
@dataclass(slots=True)
class Move: dst: DstBuf | SrcReg; src: DstBuf | SrcReg; n: int

# Matrix / FPU (TRISC1)
@dataclass(slots=True)
class Zero: dst: DstBuf; n: int
@dataclass(slots=True)
class Matmul: dst: DstBuf; bm: int; bn: int; fid: int = 2; keep_a: bool = False; keep_b: bool = False
@dataclass(slots=True)
class MatmulTile: dst: DstBuf; fid: int = 2; xpose_a: bool = False; keep_a: bool = False; keep_b: bool = False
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
class VMad: dst: DstBuf; a: DstBuf; b: DstBuf; c: DstBuf; n: int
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

# Internal sync ops inserted mechanically by split.py (never written by users)
@dataclass(slots=True)
class CbOp: kind: Literal["reserve", "push", "wait", "pop"]; buf: L1Buf; role: Role = "brisc"
@dataclass(slots=True)
class StallOp: stall: str; wait: str
@dataclass(slots=True)
class SemOp: kind: Literal["post", "get", "wait_zero", "wait_max"]; sem: int; stall: str = "math|sync"
@dataclass(slots=True)
class BankOp: kind: Literal["dvalid_a", "dvalid_b", "rel_a", "rel_b", "flip_dst", "drain"]

# ---- Kernel Builder ----

class Kernel:
  def __init__(self, name: str = "kernel", grid: tuple[int, ...] | None = (14, 10)):
    self.name, self.grid = name, grid
    self.tile_rows = 32
    self.params: list[Param] = []
    self.l1_bufs: list[L1Buf] = []
    self.sflags: list[SFlag] = []
    self.dst_bufs: list[DstBuf] = []
    self.body: list = []
    self._stack: list[list] = [self.body]
    self._next_s, self._next_arg = 0, 0
    self._next_l1, self._next_sf, self._next_dst = 0, 0, 0
    self._next_tid: dict[int, int] = {0: 4, 1: 4}   # TIDs 0..3 reserved for fw/sync_rd/sync_wr/mcast+atomic
    self._batch_tid: dict[int, int | None] = {0: None, 1: None}
    self._dma_batch: dict[int, tuple[int, list[L1Buf], list[int]] | None] = {0: None, 1: None}
    self._core_cache: dict[str, SVal] = {}
    self._epilogue: list = []
    self.streams: dict[Role, list] | None = None   # hand-written per-core programs (see core())
    self._role: Core | None = None
    self._program = None   # set by compile(); the kernel is frozen after that

  @contextmanager
  def core(self, role: Core | Role):
    """Write `role`'s program directly: ops go straight into that core's stream, and the compiler inserts nothing
    (no CBs, semaphores, stalls or bank handoffs; scalars must be defined in every core that uses them)."""
    if self._role is not None: raise ValueError(f"core({role!r}) nested inside core({self._role!r})")
    if self.body: raise ValueError("a kernel is either one traced stream or hand-written per-core streams, not both")
    if self.streams is None: self.streams = {r: [] for r in ROLES}
    self._role = role = Core(role)
    self._stack.append(self.streams[role])
    try: yield
    finally: self._stack.pop(); self._role = None

  def on_exit(self, fn):
    """Register a callback invoked at the end of trace() to emit epilogue ops (e.g., multicast drains)."""
    self._epilogue.append(fn)

  def run_epilogue(self):
    while self._epilogue:
      fns, self._epilogue = self._epilogue, []
      for fn in fns: fn()

  def alloc_tids(self, count: int, *, noc: int = 0) -> int:
    """Allocate `count` contiguous NoC transaction IDs from the kernel's async pool (4..15)."""
    if count < 1: raise ValueError(f"alloc_tids requires count >= 1, got {count}")
    base = self._next_tid[noc]
    if base + count > 16: raise ValueError(f"NoC{noc} async TID pool exhausted ({base} + {count} > 16)")
    self._next_tid[noc] = base + count
    return base

  def _open(self):
    if self._program is not None: raise RuntimeError(f"kernel {self.name} is already compiled; build a new Kernel to change it")
  def _emit(self, op): self._open(); self._stack[-1].append(op); return op
  def _new_s(self, name: str = "") -> SVal:
    s = SVal(self, self._next_s, name); self._next_s += 1; return s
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
    d = self._new_s(); self._emit(SBin(d, op, a, b)); return d

  # Declarations
  def param(self, name: str, space: Space = Space.DRAM, fmt: DType = dtypes.bf16, shape: tuple[int, ...] | None = None,
            offset: int | None = None) -> Param:
    self._open()
    off = self._next_arg if offset is None else offset
    self._next_arg = max(self._next_arg, off + 8)
    p = Param(name, off, space, fmt, None if shape is None else tuple(shape)); self.params.append(p); return p
  def arg_u32(self, name: str, offset: int | None = None) -> SVal:
    p = self.param(name, Space.ARG, dtypes.u32, offset=offset)
    d = self._new_s(name); self._emit(SArg(d, p.offset)); return d
  def l1(self, nbytes: int, *, depth: int = 1, grid: bool = False, at: int | None = None, name: str | None = None) -> L1Buf:
    self._open()
    if name is None: name = f"l1_{self._next_l1}"; self._next_l1 += 1
    b = L1Buf(name, nbytes, depth, grid, at); self.l1_bufs.append(b); return b
  def sflag(self, count: int = 1, *, grid: bool = False, at: int | None = None, name: str | None = None) -> SFlag:
    self._open()
    if name is None: name = f"sf_{self._next_sf}"; self._next_sf += 1
    f = SFlag(name, count, grid, at); self.sflags.append(f); return f
  def dst(self, faces: int, *, base: int | None = None, layout: Literal["face", "tile32"] = "face",
          fmt: DType = dtypes.fp32, name: str | None = None) -> DstBuf:
    self._open()
    if name is None: name = f"d_{self._next_dst}"; self._next_dst += 1
    d = DstBuf(name, faces, base, layout, fmt, k=self); self.dst_bufs.append(d); return d

  # Scalar & Core identity (always hoisted to kernel prologue so any branch/core can read them)
  def _core(self, field: Literal["x", "y", "id", "noc", "grid_x", "grid_y", "device", "num_devices"]) -> SVal:
    if self._role is not None:   # hand-written stream: read it right here, in this core
      d = self._new_s(f"core_{field}"); self._emit(SCore(d, field)); return d
    if field not in self._core_cache:
      self._open(); d = self._new_s(f"core_{field}"); self.body.insert(0, SCore(d, field)); self._core_cache[field] = d
    return self._core_cache[field]
  @property
  def core_x(self) -> SVal: return self._core("x")
  @property
  def core_y(self) -> SVal: return self._core("y")
  @property
  def core_id(self) -> SVal: return self._core("id")
  @property
  def grid_x(self) -> SVal: return self._core("grid_x")
  @property
  def grid_y(self) -> SVal: return self._core("grid_y")
  @property
  def core_device(self) -> SVal: return self._core("device")
  @property
  def core_num_devices(self) -> SVal: return self._core("num_devices")
  def imm(self, val: int, name: str = "") -> SVal: d = self._new_s(name); self._emit(SImm(d, val)); return d
  def var(self, init: Scalar = 0, name: str = "") -> SVal: d = self._new_s(name); self._emit(SMov(d, init)); return d
  def sld(self, buf: L1Buf, off: Scalar = 0, name: str = "", *, width: Literal[16, 32] = 32) -> SVal:
    d = self._new_s(name); self._emit(SLd(d, buf, off, width)); return d
  def sst(self, buf: L1Buf, off: Scalar, val: Scalar, *, width: Literal[16, 32] = 32, role: Role = "brisc"):
    return self._emit(SSt(buf, off, val, width, role))
  def l1_copy(self, dst: L1Buf, dst_off: Scalar, src: L1Buf, src_off: Scalar, nbytes: int, *,
              stride: int = 0, count: int = 1, role: Role = "brisc"):
    if nbytes <= 0 or nbytes % 4 != 0: raise ValueError(f"l1_copy nbytes={nbytes} must be positive multiple of 4")
    if count < 1: raise ValueError(f"l1_copy count={count} must be >= 1")
    return self._emit(L1Copy(dst, dst_off, src, src_off, nbytes, stride, count, role))
  def l1_zero(self, dst: L1Buf, dst_off: Scalar, nbytes: int, *, stride: int = 0, count: int = 1, role: Role = "brisc"):
    if nbytes <= 0 or nbytes % 4 != 0: raise ValueError(f"l1_zero nbytes={nbytes} must be positive multiple of 4")
    if count < 1: raise ValueError(f"l1_zero count={count} must be >= 1")
    return self._emit(L1Zero(dst, dst_off, nbytes, stride, count, role))

  # Structured control flow
  @contextmanager
  def loop(self, start: Scalar, end: Scalar, step: int = 1, name: str = ""):
    iv = self._new_s(name or f"i{self._next_s}")
    node = Loop(iv, start, end, step)
    self._emit(node); self._stack.append(node.body)
    try: yield iv
    finally: self._stack.pop()

  @contextmanager
  def if_(self, cond: SVal):
    node = If(cond)
    self._emit(node); self._stack.append(node.then_body)
    try: yield node
    finally: self._stack.pop()

  @contextmanager
  def else_(self, if_node: If):
    self._stack.append(if_node.else_body)
    try: yield
    finally: self._stack.pop()

  @contextmanager
  def dst_scope(self, mode: DstMode = DstMode.DOUBLE):
    node = DstScope(mode)
    self._emit(node); self._stack.append(node.body)
    try: yield
    finally: self._stack.pop()

  # DMA & Sync
  @contextmanager
  def dma_batch(self, noc: int = 0):
    """Issue multiple independent dma_read()/dma_write()s asynchronously on one NoC TID and wait once on exit (auto-syncs non-grid CBs)."""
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

  def dma_rd(self, l1: L1Buf, ext: Param, nbytes: Scalar, *, l1_off: Scalar = 0, ext_off: Scalar = 0, stride=None, noc: int = 0,
             tid: Scalar | None = None):
    if tid is None and self._dma_batch[noc] is not None:
      btid, bufs, _rd_bufs, issued, _has_wr = self._dma_batch[noc]  # type: ignore[misc]
      tid = btid
      issued[0] += 1
      if not l1.grid and l1 not in bufs: bufs.append(l1)
    elif tid is not None and not l1.grid:
      raise ValueError("async dma_read (tid=) needs a grid=True L1 buffer (manual sync)")
    return self._emit(DmaRd(l1, l1_off, ext, ext_off, nbytes, stride, noc, tid))
  def dma_wait(self, tid: Scalar, *, noc: int = 0): return self._emit(DmaWait(tid, noc))
  def dma_wr(self, ext: Param, l1: L1Buf, nbytes: Scalar, *, ext_off: Scalar = 0, l1_off: Scalar = 0, stride=None, noc: int = 1,
             tid: Scalar | None = None):
    if tid is None and self._dma_batch[noc] is not None:
      btid, _bufs, rd_bufs, issued, has_wr = self._dma_batch[noc]  # type: ignore[misc]
      tid = btid
      issued[0] += 1
      has_wr[0] = True
      if not l1.grid and l1 not in rd_bufs: rd_bufs.append(l1)
    elif tid is not None and not l1.grid:
      raise ValueError("async dma_write (tid=) needs a grid=True L1 buffer (manual sync)")
    return self._emit(DmaWr(ext, ext_off, l1, l1_off, nbytes, stride, noc, tid))
  def dma_mcast(self, l1_dst: L1Buf, l1_src: L1Buf, rect: Rect, nbytes: Scalar, flag: SFlag, val: Scalar, *, noc: int = 0,
                include_self: bool = True, off: Scalar = 0, idx: Scalar = 0, dst_off: Scalar | None = None,
                device: Scalar | None = None):
    """Multicast l1_src[off:off+nbytes] to l1_dst[dst_off (default off):...] on every core of rect (optionally on another
    device), then set flag[idx] = val there."""
    return self._emit(DmaMcast(l1_dst, l1_src, rect, nbytes, flag, val, noc, include_self, off, idx, dst_off, device))
  def dma_put(self, l1_dst: L1Buf, l1_src: L1Buf, remote: tuple[Scalar, Scalar], nbytes: Scalar, *, noc: int = 0,
              off: Scalar = 0, dst_off: Scalar | None = None, flag: SFlag | None = None, delta: Scalar = 1,
              idx: Scalar = 0, device: Scalar | None = None):
    """Acked unicast L1-to-L1 write from l1_src[off:] to remote worker's l1_dst[dst_off (default off):] (optionally on
    another device), with optional fused remote atomic flag increment."""
    return self._emit(DmaPut(l1_dst, l1_src, remote, nbytes, noc, off, dst_off, flag, delta, idx, device))
  def sync_set(self, flag: SFlag, val: Scalar, idx: Scalar = 0, *, role: Role = "brisc"):
    return self._emit(SyncSet(flag, idx, val, role))
  def sync_add(self, flag: SFlag, delta: Scalar = 1, *, idx: Scalar = 0, remote=None, noc: int = 1,
               device: Scalar | None = None):
    return self._emit(SyncAdd(flag, idx, delta, remote, noc, device))
  def wait(self, flag: SFlag, val: Scalar, *, idx: Scalar = 0, mode: WaitMode = WaitMode.GE, role: Role | None = None):
    return self._emit(Wait(flag, idx, mode, val, role))
  def stall(self, stall: str, wait: str, role: Role = "trisc1"): return self._emit(StallOp(stall, wait))
  def sem(self, kind: Literal["post", "get", "wait_zero", "wait_max"], sem: int, stall: str = "math|sync"): return self._emit(SemOp(kind, sem, stall))
  def cb(self, kind: Literal["reserve", "push", "wait", "pop"], buf: L1Buf):
    """L1 circular-buffer credit op (hand-written streams only): producer reserve/push, consumer wait/pop."""
    if self._role is None: raise ValueError("cb() is only for hand-written streams (inside `with k.core(...)`)")
    return self._emit(CbOp(kind, buf, self._role))
  def bank(self, kind: Literal["dvalid_a", "dvalid_b", "rel_a", "rel_b", "flip_dst", "drain"]):
    """SrcA/SrcB/Dst bank handoff (hand-written streams only)."""
    if self._role is None: raise ValueError("bank() is only for hand-written streams (inside `with k.core(...)`)")
    return self._emit(BankOp(kind))

  # Unified L1 <-> Register <-> Register moves
  def ld(self, dst: DstBuf | SrcReg, l1: L1Buf, *, fmt: DType = dtypes.bf16, n: int | None = None, off: Scalar = 0,
         xpose: bool = False, stride: Scalar = 0):
    nf = dst.faces if isinstance(dst, DstBuf) and n is None else n
    assert nf is not None, "n (face count) required when loading into SrcReg.A/B"
    if xpose and dst is not SrcReg.A: raise ValueError("hardware face transpose (xpose=True) is only supported on SrcReg.A")
    return self._emit(Load(dst, l1, off, fmt, nf, xpose, stride))
  def st(self, l1: L1Buf, src: DstBuf, *, fmt: DType = dtypes.bf16, n: int | None = None, off: Scalar = 0, acc: bool = False,
         untilize: bool = False, datums: Scalar | None = None):
    return self._emit(Store(l1, off, src, fmt, src.faces if n is None else n, acc, untilize, datums))
  def mov(self, dst: DstBuf | SrcReg, src: DstBuf | SrcReg, n: int | None = None):
    nf = (dst.faces if isinstance(dst, DstBuf) else src.faces if isinstance(src, DstBuf) else None) if n is None else n
    assert nf is not None, "n required for mov"
    return self._emit(Move(dst, src, nf))

  # Matrix / FPU
  def zero(self, dst: DstBuf, n: int | None = None): return self._emit(Zero(dst, dst.faces if n is None else n))
  def mvmul(self, dst: DstBuf, bm: int, bn: int, *, a: tuple[L1Buf, Scalar, DType] | None = None, b: tuple[L1Buf, Scalar, DType] | None = None,
            fid: int | None = None, keep_a: bool = False, keep_b: bool = False, xpose_a: bool = False):
    """MVMUL Dst += SrcB[bm x 8x16] @ SrcA[bn x 16x16]. fid=None auto-selects inference fidelity (bfp4:1, bfp8/bf16:2; pass fid=4 for HiFi4)."""
    if b is not None: self.ld(SrcReg.B, b[0], off=b[1], fmt=b[2], n=bm)
    if a is not None: self.ld(SrcReg.A, a[0], off=a[1], fmt=a[2], n=bn, xpose=xpose_a)
    if fid is None:
      fmts = [x[2] for x in (a, b) if x is not None]
      fid = 1 if fmts and all(f is dtypes.bfp4 for f in fmts) else 2
    return self._emit(Matmul(dst, bm, bn, fid, keep_a, keep_b))
  def mvmul_tile(self, dst: DstBuf, *, a: tuple[L1Buf, Scalar, DType] | None = None, b: tuple[L1Buf, Scalar, DType] | None = None,
                 fid: int | None = None, keep_a: bool = False, keep_b: bool = False, xpose_a: bool = False):
    """32x32 tile matmul: Dst[32x32] += SrcB[32x32] @ SrcA[32x32] (or @ SrcA^T when xpose_a=True)."""
    if dst.faces != 8: raise ValueError(f"mvmul_tile requires 8-face (32x32) DstBuf, got {dst.faces}")
    if b is not None: self.ld(SrcReg.B, b[0], off=b[1], fmt=b[2], n=4 if self.tile_rows <= 16 and b[2] is dtypes.bf16 else 8)
    if a is not None: self.ld(SrcReg.A, a[0], off=a[1], fmt=a[2], n=4, xpose=xpose_a)
    if fid is None:
      fmts = [x[2] for x in (a, b) if x is not None]
      fid = 1 if fmts and any(f is dtypes.bfp4 for f in fmts) else 2
    return self._emit(MatmulTile(dst, fid, xpose_a, keep_a, keep_b))
  def fpu_elw(self, op: FpuOp, dst: DstBuf, n: int | None = None, *, bcast: Broadcast = Broadcast.NONE, acc: bool = False,
              keep_a: bool = False, keep_b: bool = False):
    return self._emit(FpuElw(op, dst, dst.faces if n is None else n, bcast, acc, keep_a, keep_b))

  # Vector / SFPU
  def vimm(self, dst: DstBuf, val: float | int | SVal, n: int | None = None, fmt: DType = dtypes.fp32):
    return self._emit(VImm(dst, val, dst.faces if n is None else n, fmt))
  def vunary(self, op: VecUnary, dst: DstBuf, src: DstBuf, n: int | None = None):
    return self._emit(VUnary(op, dst, src, dst.faces if n is None else n))
  def vbin(self, op: VecBin, dst: DstBuf, a: DstBuf, b: VecSrc, n: int | None = None):
    return self._emit(VBin(op, dst, a, b, dst.faces if n is None else n))
  def vmad(self, dst: DstBuf, a: DstBuf, b: DstBuf, c: DstBuf, n: int | None = None):
    return self._emit(VMad(dst, a, b, c, dst.faces if n is None else n))
  def vsel(self, dst: DstBuf, cmp: Cmp, lhs: DstBuf, rhs: VecSrc, t: VecSrc, f: VecSrc, n: int | None = None):
    return self._emit(VSel(dst, cmp, lhs, rhs, t, f, dst.faces if n is None else n))
  def vreduce(self, op: Reduce, axis: Axis, dst: DstBuf, src: DstBuf, n: int | None = None):
    return self._emit(VReduce(op, axis, dst, src, dst.faces if n is None else n))
  def vtile_reduce(self, op: Reduce, width: Literal[16, 32], dst: DstBuf, src: DstBuf):
    if src.faces != 8 or dst.faces != 8: raise ValueError("vtile_reduce requires 8-face (32x32) DstBufs")
    return self._emit(VTileReduce(op, width, dst, src))
  def vcol_mask(self, dst: DstBuf, cmp: Cmp, bound: Scalar, fill: float = float("-inf"), *, causal: bool = False):
    if dst.faces != 8: raise ValueError("vcol_mask requires an 8-face (32x32) DstBuf")
    return self._emit(VColMask(dst, cmp, bound, fill, causal))
  def vcol_insert(self, dst: DstBuf, src: DstBuf, col: Scalar):
    if dst.faces != 8 or src.faces != 8: raise ValueError("vcol_insert requires 8-face (32x32) DstBufs")
    if isinstance(col, int) and not 0 <= col < 32: raise ValueError(f"vcol_insert col={col} out of range 0..31")
    return self._emit(VColInsert(dst, src, col))
  def vcol_bcast(self, dst: DstBuf, src: DstBuf, col: Scalar):
    if dst.faces != 8 or src.faces != 8: raise ValueError("vcol_bcast requires 8-face (32x32) DstBufs")
    if isinstance(col, int) and not 0 <= col < 32: raise ValueError(f"vcol_bcast col={col} out of range 0..31")
    return self._emit(VColBcast(dst, src, col))
  def vrelative_shift(self, current: DstBuf, previous: DstBuf):
    if current.faces != 8 or previous.faces != 8: raise ValueError("relative_shift needs two 32x32 tiles")
    return self._emit(VRelativeShift(current, previous))
  def vbcast(self, axis: Axis, dst: DstBuf, src: DstBuf, n: int | None = None):
    return self._emit(VBcast(axis, dst, src, dst.faces if n is None else n))

  def compile(self):
    """Compile to a Program (5 core images + listings). No card needed. Cached: the kernel is frozen afterwards."""
    if self._program is None:
      from . import Program
      self._program = Program(self)
    return self._program

  def __call__(self, *args, dev=None, grid=None, tag: str | None = None, profile: bool = False, **kwargs):
    """Run the kernel now on the device its Buffer args live on (or `dev=`); while a @bh.graph function is being
    captured, it is recorded instead. `grid=` overrides the kernel's grid for this call. Compiles on first call and uploads on first use per device."""
    from ..device import launch
    return launch(self.compile(), args, kwargs, dev=dev, grid=grid, tag=tag, profile=profile)

  def __repr__(self) -> str:
    def count(ops: list) -> int:
      return sum(count(op.body) if isinstance(op, (Loop, DstScope)) else count(op.then_body) + count(op.else_body)
                 if isinstance(op, If) else 1 for op in ops)
    if self.streams is None: what = f"one stream, {count(self.body)} ops"
    else: what = "hand-written, " + " ".join(f"{r} {count(ops)}" for r, ops in self.streams.items() if ops)
    return (f"<Kernel {self.name} grid={self.grid} · {len(self.params)} params · {len(self.l1_bufs)} l1 · "
            f"{len(self.dst_bufs)} dst · {what}>")

  def dump(self) -> str: return f"kernel {self.name} grid={self.grid}\n" + format_ops(self.body, 2)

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
    elif isinstance(op, DstScope):
      lines.append(f"{pad}dst_scope({op.mode.value}):")
      lines.append(format_ops(op.body, indent + 2))
    else:
      lines.append(f"{pad}{op}")
  return "\n".join(lines)
