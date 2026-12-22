"""Structured Blackhole TileIR & SFPU LaneExpr AST (zero UOp dependency).

Every TileIR statement maps 1-to-1 to a Blackhole hardware unit (BRISC, NCRISC, TRISC0..2)
and 1-to-1 to Lean's Blackhole.Program inductive type — eliminating UOp encode/decode churn
and rendering as clean, LLM-readable Tile UIR."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.hw.program import Estimates
from tinybh.kernel.sym import Const, Sym, Var, sym
from tinybh.kernel.view import Buf, View

UNPACK, MATH, PACK, BRISC, NCRISC = range(5)
RISC_NAMES = ("TRISC0", "TRISC1", "TRISC2", "BRISC", "NCRISC")

# **** SFPU LaneExpr AST (for TRISC1 SFPU vector lanes) ****

class LaneExpr:
  """Typed expression over a 32-lane SFPU LReg (float32 / int32 / bool)."""
  __slots__ = ()
  dtype: DType
  def _wrap(self, x) -> LaneExpr:
    if isinstance(x, LaneExpr): return x
    if isinstance(x, bool): return LConst(x, dtypes.bool)
    if isinstance(x, int): return LConst(x, dtypes.int32 if dtypes.is_int(self.dtype) else self.dtype)
    if isinstance(x, float): return LConst(x, dtypes.float32 if not dtypes.is_float(self.dtype) else self.dtype)
    raise TypeError(f"unsupported LaneExpr operand {type(x).__name__}")

  def __neg__(self) -> LaneExpr: return LUnary("neg", self, self.dtype)
  def __invert__(self) -> LaneExpr: return LUnary("not", self, self.dtype)
  def __add__(self, o) -> LaneExpr: b = self._wrap(o); return LBinary("add", self, b, self.dtype)
  def __radd__(self, o) -> LaneExpr: a = self._wrap(o); return LBinary("add", a, self, a.dtype)
  def __sub__(self, o) -> LaneExpr: b = self._wrap(o); return LBinary("sub", self, b, self.dtype)
  def __rsub__(self, o) -> LaneExpr: a = self._wrap(o); return LBinary("sub", a, self, a.dtype)
  def __mul__(self, o) -> LaneExpr: b = self._wrap(o); return LBinary("mul", self, b, self.dtype)
  def __rmul__(self, o) -> LaneExpr: a = self._wrap(o); return LBinary("mul", a, self, a.dtype)
  def __and__(self, o) -> LaneExpr: b = self._wrap(o); return LBinary("and", self, b, self.dtype)
  def __or__(self, o) -> LaneExpr: b = self._wrap(o); return LBinary("or", self, b, self.dtype)
  def __xor__(self, o) -> LaneExpr: b = self._wrap(o); return LBinary("xor", self, b, self.dtype)
  def __lshift__(self, o) -> LaneExpr: b = self._wrap(o); return LBinary("shl", self, b, self.dtype)
  def __rshift__(self, o) -> LaneExpr: b = self._wrap(o); return LBinary("shr", self, b, self.dtype)
  def __lt__(self, o) -> LaneExpr: return LBinary("lt", self, self._wrap(o), dtypes.bool)
  def __gt__(self, o) -> LaneExpr: return LBinary("lt", self._wrap(o), self, dtypes.bool)
  def __le__(self, o) -> LaneExpr: return ~LBinary("lt", self._wrap(o), self, dtypes.bool)
  def __ge__(self, o) -> LaneExpr: return ~LBinary("lt", self, self._wrap(o), dtypes.bool)
  def eq(self, o) -> LaneExpr: return LBinary("eq", self, self._wrap(o), dtypes.bool)
  def ne(self, o) -> LaneExpr: return LBinary("ne", self, self._wrap(o), dtypes.bool)
  def maximum(self, o) -> LaneExpr: b = self._wrap(o); return LBinary("max", self, b, self.dtype)
  def minimum(self, o) -> LaneExpr: b = self._wrap(o); return LBinary("min", self, b, self.dtype)
  def where(self, t, f) -> LaneExpr:
    bt, bf = (t if isinstance(t, LaneExpr) else LConst(t, dtypes.float32 if isinstance(t, float) else dtypes.int32),
              f if isinstance(f, LaneExpr) else LConst(f, dtypes.float32 if isinstance(f, float) else dtypes.int32))
    return LWhere(self, bt, bf, bt.dtype)
  def cast(self, dtype:DType) -> LaneExpr: return self if self.dtype is dtype else LCast(self, dtype, False)
  def bitcast(self, dtype:DType) -> LaneExpr: return self if self.dtype is dtype else LCast(self, dtype, True)
  def abs(self) -> LaneExpr: return LSf("abs", (self,), dtypes.float32)
  def recip(self) -> LaneExpr: return LUnary("recip", self, dtypes.float32)
  def exp2(self) -> LaneExpr: return LUnary("exp2", self, dtypes.float32)
  def log2(self) -> LaneExpr: return LUnary("log2", self, dtypes.float32)
  def sqrt(self) -> LaneExpr: return LUnary("sqrt", self, dtypes.float32)
  def trunc(self) -> LaneExpr: return LUnary("trunc", self, self.dtype)
  def render(self) -> str: raise NotImplementedError

@dataclass(frozen=True, slots=True, eq=False)
class LConst(LaneExpr):
  val: float|int|bool
  dtype: DType = dtypes.float32
  def render(self) -> str: return str(self.val).lower() if isinstance(self.val, bool) else repr(self.val)

@dataclass(frozen=True, slots=True, eq=False)
class LParam(LaneExpr):
  slot: int
  dtype: DType = dtypes.float32
  name: str = ""
  def render(self) -> str: return self.name or f"l{self.slot}"

@dataclass(frozen=True, slots=True, eq=False)
class LUnary(LaneExpr):
  op: str
  x: LaneExpr
  dtype: DType
  def render(self) -> str: return f"{self.op}({self.x.render()})"

@dataclass(frozen=True, slots=True, eq=False)
class LBinary(LaneExpr):
  op: str
  a: LaneExpr
  b: LaneExpr
  dtype: DType
  def render(self) -> str: return f"({self.a.render()} {self.op} {self.b.render()})"

@dataclass(frozen=True, slots=True, eq=False)
class LWhere(LaneExpr):
  cond: LaneExpr
  t: LaneExpr
  f: LaneExpr
  dtype: DType
  def render(self) -> str: return f"where({self.cond.render()}, {self.t.render()}, {self.f.render()})"

@dataclass(frozen=True, slots=True, eq=False)
class LCast(LaneExpr):
  x: LaneExpr
  dtype: DType
  bitcast: bool = False
  def render(self) -> str: return f"{'bitcast' if self.bitcast else 'cast'}<{self.dtype.name}>({self.x.render()})"

@dataclass(frozen=True, slots=True, eq=False)
class LSf(LaneExpr):
  op: str
  args: tuple[LaneExpr, ...]
  dtype: DType
  def render(self) -> str: return f"sf.{self.op}({', '.join(a.render() for a in self.args)})"

# **** Structured TileIR Statements & Control Flow ****

@dataclass(frozen=True, slots=True)
class Group:
  """Hardware multicast group for Share: n cores, member index, leader index, leader NoC coord, FW_BCAST rect_niu."""
  n: Sym
  me: Sym
  lead: Sym
  coord: Sym
  rect: Sym
  kind: str = "rect"
  noc: int = 0

@dataclass(slots=True, eq=False)
class Loop:
  var: Var
  n: int|Sym
  body: list[Node] = field(default_factory=list)

@dataclass(slots=True, eq=False)
class When:
  cond: Sym
  body: list[Node] = field(default_factory=list)

# -- NoC ops (BRISC / NCRISC) --

@dataclass(frozen=True, slots=True, eq=False)
class DmaRead:
  dst: View              # L1
  src: View              # DRAM
  line: str = ""
  @property
  def risc(self) -> int: return BRISC
  @property
  def reads(self) -> tuple[Buf, ...]: return ()
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class DmaWrite:
  dst: View              # DRAM
  src: View              # L1
  line: str = ""
  @property
  def risc(self) -> int: return NCRISC
  @property
  def reads(self) -> tuple[Buf, ...]: return (self.src.buf,)
  @property
  def writes(self) -> tuple[Buf, ...]: return ()

@dataclass(frozen=True, slots=True, eq=False)
class Share:
  dst: View              # L1 (multicast target on every member)
  src: View              # DRAM (BRISC read+mcast) or L1 (NCRISC L1->L1 mcast)
  group: Group
  line: str = ""
  @property
  def risc(self) -> int: return BRISC if self.src.space is AddrSpace.GLOBAL else NCRISC
  @property
  def reads(self) -> tuple[Buf, ...]: return () if self.src.space is AddrSpace.GLOBAL else (self.src.buf,)
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class Send:
  dst: View              # L1
  src: View              # L1
  to: Sym
  frm: Sym
  line: str = ""
  @property
  def risc(self) -> int: return NCRISC
  @property
  def reads(self) -> tuple[Buf, ...]: return (self.src.buf,)
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class Gather:
  dst: View              # L1
  src: View              # L1
  to: Sym
  count: Sym
  line: str = ""
  @property
  def risc(self) -> int: return NCRISC
  @property
  def reads(self) -> tuple[Buf, ...]: return (self.src.buf,)
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class Exchange:
  dst: View              # L1
  src: View              # L1
  line: str = ""
  @property
  def risc(self) -> int: return BRISC
  @property
  def reads(self) -> tuple[Buf, ...]: return (self.src.buf,)
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

# -- Tensix ops (TRISC0 UNPACK / TRISC1 MATH / TRISC2 PACK) --

@dataclass(frozen=True, slots=True, eq=False)
class UnpackToDst:
  dst: View              # Dst
  src: View              # L1
  transpose: bool = False
  bfp_fmt: DType|None = None
  tileize: bool = False
  line: str = ""
  @property
  def risc(self) -> int: return UNPACK
  @property
  def reads(self) -> tuple[Buf, ...]: return (self.src.buf,)
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class Mvmul:
  dst: View              # Dst
  a: View                # L1 or Dst (SrcA)
  b: View                # L1 or Dst (SrcB)
  acc: bool = True
  phases: int = 0        # 0 = auto from dtype (HiFi2 BF16/BFP, HiFi4 FP32)
  transpose_a: bool = False
  transpose_b: bool = False
  tileize_a: bool = False
  tileize_b: bool = False
  line: str = ""
  @property
  def risc(self) -> int: return MATH
  @property
  def reads(self) -> tuple[Buf, ...]: return tuple(v.buf for v in (self.a, self.b) if not v.buf.dram) + ((self.dst.buf,) if self.acc else ())
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class Elw:
  op: str                # "add" | "sub" | "mul"
  dst: View              # Dst
  a: View                # L1 or Dst (SrcA)
  b: View                # L1 or Dst (SrcB)
  acc: bool = False
  bcast: int = 0
  phases: int = 0
  transpose_a: bool = False
  transpose_b: bool = False
  tileize_a: bool = False
  tileize_b: bool = False
  line: str = ""
  @property
  def risc(self) -> int: return MATH
  @property
  def reads(self) -> tuple[Buf, ...]: return tuple(v.buf for v in (self.a, self.b) if not v.buf.dram) + ((self.dst.buf,) if self.acc else ())
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class ZeroDst:
  dst: View
  line: str = ""
  @property
  def risc(self) -> int: return MATH
  @property
  def reads(self) -> tuple[Buf, ...]: return ()
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class FillDst:
  dst: View
  val: float|int|Sym
  line: str = ""
  @property
  def risc(self) -> int: return MATH
  @property
  def reads(self) -> tuple[Buf, ...]: return ()
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class DstBcast:
  dst: View
  src: View
  kind: str              # "ROW" | "COL" | "SCALAR"
  row: int = 0
  line: str = ""
  @property
  def risc(self) -> int: return MATH
  @property
  def reads(self) -> tuple[Buf, ...]: return (self.src.buf,)
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class DstReduce:
  dst: View
  src: View
  op: str                # "add" | "max"
  axis: tuple[int, ...] = (1, 2)
  thread: int = MATH
  line: str = ""
  @property
  def risc(self) -> int: return self.thread
  @property
  def reads(self) -> tuple[Buf, ...]: return (self.src.buf,)
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class Sfpu:
  dst: View
  expr: LaneExpr
  args: tuple[View|Sym, ...]
  thread: int = MATH
  span: int = 1
  line: str = ""
  @property
  def risc(self) -> int: return self.thread
  @property
  def reads(self) -> tuple[Buf, ...]: return tuple(a.buf for a in self.args if isinstance(a, View))
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class SfpMacro:
  dst: View
  args: tuple[View, ...]
  words: tuple[int, ...]
  templates: tuple[int, ...] = ()
  seqs: tuple[Any, ...] = ()
  setup: tuple[int, ...] = ()
  store_format: int = 0
  thread: int = MATH
  line: str = ""
  @property
  def risc(self) -> int: return self.thread
  @property
  def reads(self) -> tuple[Buf, ...]: return tuple(a.buf for a in self.args)
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class Pack:
  dst: View              # L1
  src: View              # Dst
  relu: bool = False
  l1_acc: bool|Sym = False
  cols: int = 16
  fill: float = 0.0
  untileize: bool = False
  line: str = ""
  @property
  def risc(self) -> int: return PACK
  @property
  def reads(self) -> tuple[Buf, ...]: return (self.src.buf,)
  @property
  def writes(self) -> tuple[Buf, ...]: return (self.dst.buf,)

@dataclass(frozen=True, slots=True, eq=False)
class RawTensix:
  thread: int
  words: tuple[int, ...]
  reads_v: tuple[View, ...] = ()
  writes_v: tuple[View, ...] = ()
  cfg: tuple[Any, ...] = ()
  line: str = ""
  @property
  def risc(self) -> int: return self.thread
  @property
  def reads(self) -> tuple[Buf, ...]: return tuple(v.buf for v in self.reads_v)
  @property
  def writes(self) -> tuple[Buf, ...]: return tuple(v.buf for v in self.writes_v)

@dataclass(frozen=True, slots=True, eq=False)
class RawRV32:
  thread: int
  ops: tuple[Any, ...]
  reads_v: tuple[View, ...] = ()
  writes_v: tuple[View, ...] = ()
  line: str = ""
  @property
  def risc(self) -> int: return self.thread
  @property
  def reads(self) -> tuple[Buf, ...]: return tuple(v.buf for v in self.reads_v)
  @property
  def writes(self) -> tuple[Buf, ...]: return tuple(v.buf for v in self.writes_v)

Stmt = (DmaRead | DmaWrite | Share | Send | Gather | Exchange | UnpackToDst | Mvmul | Elw | ZeroDst | FillDst |
        DstBcast | DstReduce | Sfpu | SfpMacro | Pack | RawTensix | RawRV32)
Node = Loop | When | Stmt

@dataclass(slots=True)
class Kernel:
  name: str
  params: tuple[Buf|Var, ...]
  cores: int|Sym
  body: list[Node]
  bufs: tuple[Buf, ...] = ()
  estimates: Estimates|None = None

def iter_stmts(nodes:list[Node]) -> list[Stmt]:
  out: list[Stmt] = []
  for n in nodes:
    if isinstance(n, (Loop, When)): out.extend(iter_stmts(n.body))
    else: out.append(n)
  return out

# **** Human & LLM-readable Tile UIR renderer ****

def _fmt_stmt(s:Stmt) -> str:
  match s:
    case DmaRead(dst, src): return f"{dst.render()} = dma_read {src.render()}"
    case DmaWrite(dst, src): return f"{dst.render()} = dma_write {src.render()}"
    case Share(dst, src, g): return f"{dst.render()} = share({g.kind}, noc={g.noc}) {src.render()}"
    case Send(dst, src, to, frm): return f"{dst.render()} = send {src.render()} to={to.render()} from={frm.render()}"
    case Gather(dst, src, to, cnt): return f"{dst.render()} = gather {src.render()} to={to.render()} n={cnt.render()}"
    case Exchange(dst, src): return f"{dst.render()} = exchange {src.render()}"
    case UnpackToDst(dst, src, tr, bfp, tl):
      fl = "".join(f" {k}" for k, v in (("T", tr), ("tileize", tl)) if v) + (f" bfp={bfp.name}" if bfp else "")
      return f"{dst.render()} = unpack{fl} {src.render()}"
    case Mvmul(dst, a, b, acc, ph, ta, tb):
      op = "+=" if acc else "="
      fl = (f" phases={ph}" if ph else "") + (" Ta" if ta else "") + (" Tb" if tb else "")
      return f"{dst.render()} {op} mvmul({a.render()}, {b.render()}){fl}"
    case Elw(op, dst, a, b, acc, bc):
      return f"{dst.render()} {'+=' if acc else '='} elw.{op}({a.render()}, {b.render()})" + (f" bcast={bc}" if bc else "")
    case ZeroDst(dst): return f"{dst.render()} = zero"
    case FillDst(dst, val): return f"{dst.render()} = fill({val})"
    case DstBcast(dst, src, kind, row): return f"{dst.render()} = dst_bcast.{kind}({src.render()}, row={row})"
    case DstReduce(dst, src, op, ax, th): return f"{dst.render()} = dst_reduce.{op}({src.render()}, axis={ax})"
    case Sfpu(dst, expr, args, _):
      a_s = ", ".join(a.render() for a in args)
      return f"{dst.render()} = sfpu({expr.render()} | {a_s})"
    case SfpMacro(dst, args, _, _, _): return f"{dst.render()} = sfpmacro({', '.join(a.render() for a in args)})"
    case Pack(dst, src, relu, l1_acc, cols, fill, unt):
      fl = "".join(f" {k}" for k, v in (("relu", relu), ("l1_acc", l1_acc), ("untileize", unt)) if v)
      return f"{dst.render()} {'+=' if l1_acc else '='} pack{fl}({src.render()})"
    case RawTensix(th, words): return f"raw_tensix[{RISC_NAMES[th]}] ({len(words)} words)"
    case RawRV32(th, ops): return f"raw_rv32[{RISC_NAMES[th]}] ({len(ops)} ops)"
  return repr(s)

def render_kernel(k:Kernel) -> str:
  p_str = ", ".join(f"p{p.slot}:{p.dtype.name}[{'x'.join(map(str, p.shape))}]" if isinstance(p, Buf) else f"p{p.slot}:{p.name}" for p in k.params)
  lines = [f"kernel {k.name}({p_str}) cores={k.cores}:"]
  for b in k.bufs:
    if not b.is_param:
      at_s = "" if b.at is None else f" at={b.at:#x}" if b.l1 else f" at={b.at}"
      lines.append(f"  {'l1' if b.l1 else 'dst'} {b.name or f'b{b.id}'}: {b.dtype.name}[{'x'.join(map(str, b.shape))}] depth={b.depth}{at_s}")
  def emit(nodes:list[Node], ind:int):
    pad = "  " * ind
    for n in nodes:
      if isinstance(n, Loop):
        lines.append(f"{pad}for {n.var.name} in 0..{n.n}:")
        emit(n.body, ind + 1)
      elif isinstance(n, When):
        lines.append(f"{pad}when {n.cond.render()}:")
        emit(n.body, ind + 1)
      else:
        lines.append(f"{pad}{_fmt_stmt(n)}")
  emit(k.body, 1)
  return "\n".join(lines)
