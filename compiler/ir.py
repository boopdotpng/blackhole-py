"""BHTPU Python IR: one sequential TPU-style stream that lowers mechanically to 5 Blackhole RV32+Tensix cores."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal

Fmt = Literal["bf16", "fp16", "fp32", "bfp8", "bfp4", "e4m3", "i32", "u32"]
Role = Literal["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
ROLES: tuple[Role, ...] = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")

# ---- Declarations (memory spaces & registers) ----

@dataclass(frozen=True, slots=True)
class Param:
  name: str; offset: int; space: Literal["hbm", "host", "arg"]; fmt: Fmt = "fp32"
  def __repr__(self) -> str: return f"{self.space}:{self.name}"

@dataclass(frozen=True, slots=True)
class L1Buf:
  name: str; nbytes: int; depth: int = 1; grid: bool = False; at: int | None = None
  def __repr__(self) -> str: return f"l1:{self.name}" + (f"[x{self.depth}]" if self.depth > 1 else "")

@dataclass(frozen=True, slots=True)
class SFlag:
  name: str; count: int = 1; grid: bool = False; at: int | None = None
  def __repr__(self) -> str: return f"sf:{self.name}"

@dataclass(frozen=True, slots=True)
class DstBuf:
  name: str; faces: int; base: int | None = None; layout: Literal["face", "tile32"] = "face"; fmt: Literal["fp32", "i32"] = "fp32"
  def __repr__(self) -> str: return f"d:{self.name}({self.faces}f" + (f"@{self.base}" if self.base is not None else "") + ")"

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

Scalar = SVal | int
VecSrc = DstBuf | float | int | SVal

# ---- Operations ----

@dataclass(slots=True)
class SImm: dst: SVal; val: int
@dataclass(slots=True)
class SArg: dst: SVal; offset: int
@dataclass(slots=True)
class SCore: dst: SVal; field: Literal["x", "y", "id", "noc", "grid_x", "grid_y"]
@dataclass(slots=True)
class SBin: dst: SVal; op: str; a: Scalar; b: Scalar
@dataclass(slots=True)
class SLd: dst: SVal; buf: L1Buf; off: Scalar = 0
@dataclass(slots=True)
class SSt: buf: L1Buf; off: Scalar; val: Scalar

@dataclass(slots=True)
class Loop: iv: SVal; start: Scalar; end: Scalar; step: int; body: list = field(default_factory=list)
@dataclass(slots=True)
class If: cond: SVal; then_body: list = field(default_factory=list); else_body: list = field(default_factory=list)
@dataclass(slots=True)
class DstScope: mode: Literal["double", "full"]; body: list = field(default_factory=list)

# Async DMA & cross-core sync (BRISC = NoC0, NCRISC = NoC1)
@dataclass(slots=True)
class DmaRd: l1: L1Buf; l1_off: Scalar; ext: Param; ext_off: Scalar; nbytes: Scalar; stride: tuple[Scalar, Scalar, Scalar] | None = None; noc: int = 0
@dataclass(slots=True)
class DmaWr: ext: Param; ext_off: Scalar; l1: L1Buf; l1_off: Scalar; nbytes: Scalar; stride: tuple[Scalar, Scalar, Scalar] | None = None; noc: int = 1
@dataclass(slots=True)
class DmaMcast: l1_dst: L1Buf; l1_src: L1Buf; rect: Rect; nbytes: Scalar; flag: SFlag; val: Scalar; noc: int = 0; include_self: bool = True
@dataclass(slots=True)
class SyncSet: flag: SFlag; idx: Scalar; val: Scalar
@dataclass(slots=True)
class SyncAdd: flag: SFlag; idx: Scalar; delta: Scalar; remote: tuple[Scalar, Scalar] | None = None
@dataclass(slots=True)
class Wait: flag: SFlag; idx: Scalar; mode: Literal["ge", "eq", "dec"]; val: Scalar

# Unified L1 <-> Register <-> Register moves (no separate unpack/pack mnemonics)
@dataclass(slots=True)
class Load: dst: DstBuf | Literal["srca", "srcb"]; l1: L1Buf; off: Scalar; fmt: Fmt; n: int; xpose: bool = False; stride: Scalar = 0
@dataclass(slots=True)
class Store: l1: L1Buf; off: Scalar; src: DstBuf; fmt: Fmt; n: int; acc: bool = False; untilize: bool = False; datums: Scalar | None = None
@dataclass(slots=True)
class Move: dst: DstBuf | Literal["srca", "srcb"]; src: DstBuf | Literal["srca", "srcb"]; n: int

# Matrix / FPU (TRISC1)
@dataclass(slots=True)
class Zero: dst: DstBuf; n: int
@dataclass(slots=True)
class Matmul: dst: DstBuf; bm: int; bn: int; fid: int = 2; keep_a: bool = False; keep_b: bool = False
@dataclass(slots=True)
class FpuElw: op: Literal["add", "sub", "mul"]; dst: DstBuf; n: int; bcast: Literal["none", "row", "col", "scalar"] = "none"; acc: bool = False; keep_a: bool = False; keep_b: bool = False

# Vector / SFPU (TRISC1; LRegs l0..l7 are hidden inside sfpu.py)
@dataclass(slots=True)
class VImm: dst: DstBuf; val: float | int; n: int; fmt: Literal["fp32", "i32", "u32"] = "fp32"
@dataclass(slots=True)
class VUnary: op: str; dst: DstBuf; src: DstBuf; n: int
@dataclass(slots=True)
class VBin: op: str; dst: DstBuf; a: DstBuf; b: VecSrc; n: int
@dataclass(slots=True)
class VMad: dst: DstBuf; a: DstBuf; b: DstBuf; c: DstBuf; n: int
@dataclass(slots=True)
class VSel: dst: DstBuf; cmp: Literal["eq", "ne", "lt", "le", "gt", "ge"]; lhs: DstBuf; rhs: VecSrc; t: VecSrc; f: VecSrc; n: int
@dataclass(slots=True)
class VReduce: op: Literal["add", "max"]; axis: Literal["row", "col"]; dst: DstBuf; src: DstBuf; n: int
@dataclass(slots=True)
class VBcast: axis: Literal["row", "col"]; dst: DstBuf; src: DstBuf; n: int

# Internal sync ops inserted mechanically by split.py (never written by users)
@dataclass(slots=True)
class CbOp: kind: Literal["reserve", "push", "wait", "pop"]; buf: L1Buf
@dataclass(slots=True)
class StallOp: stall: str; wait: str
@dataclass(slots=True)
class SemOp: kind: Literal["post", "get", "wait_zero", "wait_max"]; sem: int; stall: str = "math|sync"
@dataclass(slots=True)
class BankOp: kind: Literal["dvalid_a", "dvalid_b", "rel_a", "rel_b", "flip_dst", "drain"]

# ---- Kernel Builder ----

class Kernel:
  def __init__(self, name: str = "kernel", grid: tuple[int, ...] = (14, 10)):
    self.name, self.grid = name, grid
    self.params: list[Param] = []
    self.l1_bufs: list[L1Buf] = []
    self.sflags: list[SFlag] = []
    self.dst_bufs: list[DstBuf] = []
    self.body: list = []
    self._stack: list[list] = [self.body]
    self._next_s, self._next_arg = 0, 0
    self._core_cache: dict[str, SVal] = {}

  def _emit(self, op): self._stack[-1].append(op); return op
  def _new_s(self, name: str = "") -> SVal:
    s = SVal(self, self._next_s, name); self._next_s += 1; return s
  def _sbin(self, op: str, a: Scalar, b: Scalar) -> SVal:
    d = self._new_s(); self._emit(SBin(d, op, a, b)); return d

  # Declarations
  def param(self, name: str, space: Literal["hbm", "host", "arg"] = "hbm", fmt: Fmt = "fp32", offset: int | None = None) -> Param:
    off = self._next_arg if offset is None else offset
    self._next_arg = max(self._next_arg, off + 8)
    p = Param(name, off, space, fmt); self.params.append(p); return p
  def arg_u32(self, name: str, offset: int | None = None) -> SVal:
    p = self.param(name, "arg", "u32", offset)
    d = self._new_s(name); self._emit(SArg(d, p.offset)); return d
  def l1(self, name: str, nbytes: int, depth: int = 1, grid: bool = False, at: int | None = None) -> L1Buf:
    b = L1Buf(name, nbytes, depth, grid, at); self.l1_bufs.append(b); return b
  def sflag(self, name: str, count: int = 1, grid: bool = False, at: int | None = None) -> SFlag:
    f = SFlag(name, count, grid, at); self.sflags.append(f); return f
  def dst(self, name: str, faces: int, base: int | None = None, layout: Literal["face", "tile32"] = "face", fmt: Literal["fp32", "i32"] = "fp32") -> DstBuf:
    d = DstBuf(name, faces, base, layout, fmt); self.dst_bufs.append(d); return d

  # Scalar & Core identity (always hoisted to kernel prologue so any branch/core can read them)
  def _core(self, field: Literal["x", "y", "id", "noc", "grid_x", "grid_y"]) -> SVal:
    if field not in self._core_cache:
      d = self._new_s(f"core_{field}"); self.body.insert(0, SCore(d, field)); self._core_cache[field] = d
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
  def imm(self, val: int, name: str = "") -> SVal: d = self._new_s(name); self._emit(SImm(d, val)); return d
  def sld(self, buf: L1Buf, off: Scalar = 0, name: str = "") -> SVal: d = self._new_s(name); self._emit(SLd(d, buf, off)); return d
  def sst(self, buf: L1Buf, off: Scalar, val: Scalar): return self._emit(SSt(buf, off, val))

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
  def dst_scope(self, mode: Literal["double", "full"] = "double"):
    node = DstScope(mode)
    self._emit(node); self._stack.append(node.body)
    try: yield
    finally: self._stack.pop()

  # DMA & Sync
  def dma_rd(self, l1: L1Buf, ext: Param, nbytes: Scalar, *, l1_off: Scalar = 0, ext_off: Scalar = 0, stride=None, noc: int = 0):
    return self._emit(DmaRd(l1, l1_off, ext, ext_off, nbytes, stride, noc))
  def dma_wr(self, ext: Param, l1: L1Buf, nbytes: Scalar, *, ext_off: Scalar = 0, l1_off: Scalar = 0, stride=None, noc: int = 1):
    return self._emit(DmaWr(ext, ext_off, l1, l1_off, nbytes, stride, noc))
  def dma_mcast(self, l1_dst: L1Buf, l1_src: L1Buf, rect: Rect, nbytes: Scalar, flag: SFlag, val: Scalar, *, noc: int = 0, include_self: bool = True):
    return self._emit(DmaMcast(l1_dst, l1_src, rect, nbytes, flag, val, noc, include_self))
  def sync_set(self, flag: SFlag, val: Scalar, idx: Scalar = 0): return self._emit(SyncSet(flag, idx, val))
  def sync_add(self, flag: SFlag, delta: Scalar = 1, *, idx: Scalar = 0, remote=None): return self._emit(SyncAdd(flag, idx, delta, remote))
  def wait(self, flag: SFlag, val: Scalar, *, idx: Scalar = 0, mode: Literal["ge", "eq", "dec"] = "ge"): return self._emit(Wait(flag, idx, mode, val))
  def stall(self, stall: str, wait: str, role: Role = "trisc1"): return self._emit(StallOp(stall, wait))
  def sem(self, kind: Literal["post", "get", "wait_zero", "wait_max"], sem: int, stall: str = "math|sync"): return self._emit(SemOp(kind, sem, stall))

  # Unified L1 <-> Register <-> Register moves
  def ld(self, dst: DstBuf | Literal["srca", "srcb"], l1: L1Buf, *, fmt: Fmt = "bf16", n: int | None = None, off: Scalar = 0, xpose: bool = False, stride: Scalar = 0):
    nf = dst.faces if isinstance(dst, DstBuf) and n is None else n
    assert nf is not None, "n (face count) required when loading into srca/srcb"
    if xpose and dst != "srca": raise ValueError("hardware face transpose (xpose=True) is only supported on srca")
    return self._emit(Load(dst, l1, off, fmt, nf, xpose, stride))
  def st(self, l1: L1Buf, src: DstBuf, *, fmt: Fmt = "bf16", n: int | None = None, off: Scalar = 0, acc: bool = False, untilize: bool = False, datums: Scalar | None = None):
    return self._emit(Store(l1, off, src, fmt, src.faces if n is None else n, acc, untilize, datums))
  def mov(self, dst: DstBuf | Literal["srca", "srcb"], src: DstBuf | Literal["srca", "srcb"], n: int | None = None):
    nf = (dst.faces if isinstance(dst, DstBuf) else src.faces if isinstance(src, DstBuf) else None) if n is None else n
    assert nf is not None, "n required for mov"
    return self._emit(Move(dst, src, nf))

  # Matrix / FPU
  def zero(self, dst: DstBuf, n: int | None = None): return self._emit(Zero(dst, dst.faces if n is None else n))
  def mvmul(self, dst: DstBuf, bm: int, bn: int, *, a: tuple[L1Buf, Scalar, Fmt] | None = None, b: tuple[L1Buf, Scalar, Fmt] | None = None,
            fid: int | None = None, keep_a: bool = False, keep_b: bool = False, xpose_a: bool = False):
    """MVMUL Dst += SrcB[bm x 8x16] @ SrcA[bn x 16x16]. fid=None auto-selects inference fidelity (bfp4:1, bfp8/bf16:2; pass fid=4 for HiFi4)."""
    if b is not None: self.ld("srcb", b[0], off=b[1], fmt=b[2], n=bm)
    if a is not None: self.ld("srca", a[0], off=a[1], fmt=a[2], n=bn, xpose=xpose_a)
    if fid is None:
      fmts = [x[2] for x in (a, b) if x is not None]
      fid = 1 if fmts and all(f == "bfp4" for f in fmts) else 2
    return self._emit(Matmul(dst, bm, bn, fid, keep_a, keep_b))
  def fpu_elw(self, op: Literal["add", "sub", "mul"], dst: DstBuf, n: int | None = None, *, bcast="none", acc: bool = False, keep_a: bool = False, keep_b: bool = False):
    return self._emit(FpuElw(op, dst, dst.faces if n is None else n, bcast, acc, keep_a, keep_b))

  # Vector / SFPU
  def vimm(self, dst: DstBuf, val: float | int, n: int | None = None, fmt: Literal["fp32", "i32", "u32"] = "fp32"):
    return self._emit(VImm(dst, val, dst.faces if n is None else n, fmt))
  def vunary(self, op: str, dst: DstBuf, src: DstBuf, n: int | None = None): return self._emit(VUnary(op, dst, src, dst.faces if n is None else n))
  def vbin(self, op: str, dst: DstBuf, a: DstBuf, b: VecSrc, n: int | None = None): return self._emit(VBin(op, dst, a, b, dst.faces if n is None else n))
  def vmad(self, dst: DstBuf, a: DstBuf, b: DstBuf, c: DstBuf, n: int | None = None): return self._emit(VMad(dst, a, b, c, dst.faces if n is None else n))
  def vsel(self, dst: DstBuf, cmp, lhs: DstBuf, rhs: VecSrc, t: VecSrc, f: VecSrc, n: int | None = None):
    return self._emit(VSel(dst, cmp, lhs, rhs, t, f, dst.faces if n is None else n))
  def vreduce(self, op: Literal["add", "max"], axis: Literal["row", "col"], dst: DstBuf, src: DstBuf, n: int | None = None):
    return self._emit(VReduce(op, axis, dst, src, dst.faces if n is None else n))
  def vbcast(self, axis: Literal["row", "col"], dst: DstBuf, src: DstBuf, n: int | None = None):
    return self._emit(VBcast(axis, dst, src, dst.faces if n is None else n))

  # Convenience aliases
  def vadd(self, d, a, b, n=None): return self.vbin("add", d, a, b, n)
  def vsub(self, d, a, b, n=None): return self.vbin("sub", d, a, b, n)
  def vmul(self, d, a, b, n=None): return self.vbin("mul", d, a, b, n)
  def vmax(self, d, a, b, n=None): return self.vbin("max", d, a, b, n)
  def vmin(self, d, a, b, n=None): return self.vbin("min", d, a, b, n)
  def vexp(self, d, a, n=None): return self.vunary("exp", d, a, n)
  def vrcp(self, d, a, n=None): return self.vunary("rcp", d, a, n)
  def vrsqrt(self, d, a, n=None): return self.vunary("rsqrt", d, a, n)
  def vneg(self, d, a, n=None): return self.vunary("neg", d, a, n)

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
      lines.append(f"{pad}dst_scope({op.mode}):")
      lines.append(format_ops(op.body, indent + 2))
    else:
      lines.append(f"{pad}{op}")
  return "\n".join(lines)
