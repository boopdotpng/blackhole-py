"""Blackhole memory SSA, typed bank transitions and SFPU lane expressions."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import functools
from enum import Enum
from typing import Any, NamedTuple
from tinybh.dtype import DType, dtypes
from tinybh.hw import cfg
from tinybh.kernel.sym import Const, Index, Sym, Var, sym
from tinybh.kernel.view import Buf, View

_FORMATS = dict(zip((*dtypes.sints[:3], *dtypes.uints[:3], dtypes.f16, dtypes.bf16, dtypes.f32),
                    ("char", "short", "int", "uchar", "ushort", "uint", "half", "bfloat16", "float")))

def dtype_fmt_name(dt:DType) -> str: return _FORMATS.get(dt, dt.name)

UNPACK, MATH, PACK, BRISC, NCRISC = range(5)
RISC_NAMES = ("TRISC0", "TRISC1", "TRISC2", "BRISC", "NCRISC")
NONE, SRCA, SRCB, BOTH = 0, 1, 2, 3  # SrcA / SrcB bank release bitmasks

# **** SFPU LaneExpr AST (single expression AST for both TileView & TRISC1/TRISC2 SFPU lanes) ****

class LaneExpr:
  """Typed expression over a 32-lane SFPU LReg (float32 / int32 / bool)."""
  __slots__ = ()
  dtype: DType
  def _as_lane(self) -> LaneExpr: return self
  def _wrap(self, x, hint:DType|None=None) -> LaneExpr:
    dt = self.dtype if hint is None else hint
    if isinstance(x, LaneExpr): return x._as_lane()
    if isinstance(x, Index): x = x.expr
    if isinstance(x, Sym):
      if isinstance(x, Const): return LConst(x.val, dtypes.bool if x.is_bool else dtypes.int32)
      return (LRef(x, dtypes.int32) != 0) if x.is_bool else LRef(x, dtypes.int32)
    if isinstance(x, bool): return LConst(x, dtypes.bool)
    if isinstance(x, int): return LConst(x, dtypes.int32 if dtypes.is_int(dt) else dt)
    if isinstance(x, float): return LConst(x, dtypes.float32 if not dtypes.is_float(dt) else dt)
    raise TypeError(f"unsupported LaneExpr operand {type(x).__name__}")

  def _bin(self, op:str, o, *, flip:bool=False, to:DType|None=None) -> LaneExpr:
    a = self._as_lane()
    a, b = _common(a, self._wrap(o, a.dtype))
    if flip: a, b = b, a
    return LBinary(op, a, b, to or a.dtype)

  __hash__ = object.__hash__  # Lane DAGs are memoized by identity.
  def __bool__(self): raise TypeError("a lane expression has no Python truth value. Use where()")
  def __abs__(self): return LSf("abs", (self._as_lane(),), dtypes.float32)
  def __truediv__(self, other):
    x = self._as_lane()
    if not dtypes.is_float(x.dtype): raise TypeError("SFPU division requires a floating value")
    if type(other) in (int,float): return x * (1.0 / other)
    return x * _recip(self._wrap(other,x.dtype).cast(dtypes.f32))
  def __rtruediv__(self, other):
    inv = _recip(self._as_lane().cast(dtypes.f32))
    return inv if type(other) in (int,float) and other == 1 else other * inv
  def sum(self, axis=None):
    from tinybh.kernel.dsl import _reduce
    return _reduce("add", self, axis)
  def max(self, axis=None):
    from tinybh.kernel.dsl import _reduce
    return _reduce("max", self, axis)
  def stoch_round(self, dtype:DType) -> LaneExpr:
    if self.dtype is not dtypes.f32 or dtype not in (dtypes.f16, dtypes.bf16): raise TypeError("stoch_round requires F32 to F16 or BF16")
    return LUnary("stoch_round", self._as_lane(), dtype)
  def __neg__(self) -> LaneExpr: a = self._as_lane(); return LUnary("neg", a, a.dtype)
  def __invert__(self) -> LaneExpr: a = self._as_lane(); return LUnary("not", a, a.dtype)
  def __add__(self, o) -> LaneExpr: return self._bin("add", o)
  def __radd__(self, o) -> LaneExpr: return self._bin("add", o, flip=True)
  def __sub__(self, o) -> LaneExpr: return self._bin("sub", o)
  def __rsub__(self, o) -> LaneExpr: return self._bin("sub", o, flip=True)
  def __mul__(self, o) -> LaneExpr: return self._bin("mul", o)
  def __rmul__(self, o) -> LaneExpr: return self._bin("mul", o, flip=True)
  def __and__(self, o) -> LaneExpr: return self._bin("and", o)
  def __or__(self, o) -> LaneExpr: return self._bin("or", o)
  def __xor__(self, o) -> LaneExpr: return self._bin("xor", o)
  def __lshift__(self, o) -> LaneExpr: return self._bin("shl", o)
  def __rshift__(self, o) -> LaneExpr: return self._bin("shr", o)
  def __lt__(self, o) -> LaneExpr: return self._bin("lt", o, to=dtypes.bool)
  def __gt__(self, o) -> LaneExpr: return self._bin("lt", o, flip=True, to=dtypes.bool)
  def __le__(self, o) -> LaneExpr: return ~self._bin("lt", o, flip=True, to=dtypes.bool)
  def __ge__(self, o) -> LaneExpr: return ~self._bin("lt", o, to=dtypes.bool)
  def __eq__(self, o) -> LaneExpr: return self._bin("eq", o, to=dtypes.bool)
  def __ne__(self, o) -> LaneExpr: return self._bin("ne", o, to=dtypes.bool)
  def __rand__(self, o) -> LaneExpr: return self._bin("and", o, flip=True)
  def __ror__(self, o) -> LaneExpr: return self._bin("or", o, flip=True)
  def __rxor__(self, o) -> LaneExpr: return self._bin("xor", o, flip=True)
  def cast(self, dtype:DType) -> LaneExpr: a = self._as_lane(); return a if a.dtype is dtype else LCast(a, dtype, False)
  def bitcast(self, dtype:DType) -> LaneExpr: a = self._as_lane(); return a if a.dtype is dtype else LCast(a, dtype, True)
  def trunc(self) -> LaneExpr: a = self._as_lane(); return LUnary("trunc", a, a.dtype)
  def render(self) -> str: raise NotImplementedError

def _common(a:LaneExpr, b:LaneExpr) -> tuple[LaneExpr, LaneExpr]:
  """Give both operands one type, as NumPy would: integers and masks join a float, and FP32 absorbs narrower floats.

  LRegs hold plain bits, so an FP32 value and an INT32 value can't meet in one instruction without a conversion.
  """
  if a.dtype is b.dtype: return a, b
  floats = [x.dtype for x in (a, b) if dtypes.is_float(x.dtype)]
  if len(floats) == 2: to = dtypes.f32
  else: to = floats[0] if floats else next(x.dtype for x in (a, b) if x.dtype is not dtypes.bool)
  return a.cast(to), b.cast(to)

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
class LRef(LaneExpr):
  ref: View|Sym
  dtype: DType = dtypes.float32
  def render(self) -> str: return self.ref.render()

@dataclass(frozen=True, slots=True, eq=False)
class LUnary(LaneExpr):
  op: str; x: LaneExpr; dtype: DType
  def render(self) -> str: return f"{self.op}({self.x.render()})"

@dataclass(frozen=True, slots=True, eq=False)
class LBinary(LaneExpr):
  op: str; a: LaneExpr; b: LaneExpr; dtype: DType
  def render(self) -> str: return f"({self.a.render()} {self.op} {self.b.render()})"

@dataclass(frozen=True, slots=True, eq=False)
class LWhere(LaneExpr):
  cond: LaneExpr; t: LaneExpr; f: LaneExpr; dtype: DType
  def render(self) -> str: return f"where({self.cond.render()}, {self.t.render()}, {self.f.render()})"

@dataclass(frozen=True, slots=True, eq=False)
class LCast(LaneExpr):
  x: LaneExpr; dtype: DType; bitcast: bool = False
  def render(self) -> str: return f"{'bitcast' if self.bitcast else 'cast'}<{self.dtype.name}>({self.x.render()})"

@dataclass(frozen=True, slots=True, eq=False)
class LSf(LaneExpr):
  op: str; args: tuple[LaneExpr, ...]; dtype: DType
  def render(self) -> str: return f"sf.{self.op}({', '.join(a.render() for a in self.args)})"

def _unary(op:str):
  def fn(x:LaneExpr) -> LaneExpr:
    if not isinstance(x, LaneExpr): raise TypeError(f"{op}() expects a Dst TileView or LaneExpr, got {type(x).__name__}")
    return LUnary(op, x._as_lane(), dtypes.float32)
  fn.__name__ = op
  return fn

exp, exp_fast = _unary("exp"), _unary("exp_fast")
exp2, exp2_fast = _unary("exp2"), _unary("exp2_fast")
log2, sqrt = _unary("log2"), _unary("sqrt")
rsqrt, rsqrt_fast = _unary("rsqrt"), _unary("rsqrt_fast")
_recip, recip_fast = _unary("recip"), _unary("recip_fast")
sigmoid, sigmoid_fast = _unary("sigmoid"), _unary("sigmoid_fast")
tanh, tanh_fast = _unary("tanh"), _unary("tanh_fast")
silu, silu_fast = _unary("silu"), _unary("silu_fast")
gelu, gelu_fast = _unary("gelu"), _unary("gelu_fast")

def log(x): return log2(x) * 0.6931471805599453

def where(cond, t, f):
  if isinstance(cond,Index):
    if not cond.expr.is_bool: raise TypeError("where requires a predicate")
    if all(isinstance(v,(int,Index)) for v in (t,f)): return Index(cond.expr.where(sym(t),sym(f)))
    cond = LConst(0.)._wrap(cond.expr)
  if not isinstance(cond,LaneExpr) or cond.dtype is not dtypes.bool: raise TypeError("where requires a lane or index predicate")
  hint = next((v.dtype for v in (t,f) if isinstance(v,LaneExpr)), dtypes.f32)
  a,b = _common(cond._wrap(t,hint),cond._wrap(f,hint))
  return LWhere(cond._as_lane(),a,b,a.dtype)

def _extreme(op,a,b):
  if isinstance(a,LaneExpr): return a._bin(op,b)
  if isinstance(b,LaneExpr): return b._bin(op,a,flip=True)
  x = sym(a)
  return Index(x.max(sym(b)) if op == "max" else x.min(sym(b)))

def maximum(a,b): return _extreme("max",a,b)
def minimum(a,b): return _extreme("min",a,b)

def lane_refs(root:LaneExpr) -> tuple[View|Sym, ...]:
  refs: list[View|Sym] = []
  seen_n, seen_r = set[LaneExpr](), set[Any]()
  def walk(u:LaneExpr):
    if u in seen_n: return
    seen_n.add(u)
    if isinstance(u, LRef):
      if u.ref not in seen_r: seen_r.add(u.ref); refs.append(u.ref)
    elif isinstance(u, (LUnary, LCast)): walk(u.x)
    elif isinstance(u, LBinary): walk(u.a); walk(u.b)
    elif isinstance(u, LWhere): walk(u.cond); walk(u.t); walk(u.f)
    elif isinstance(u, LSf):
      for a in u.args: walk(a)
  walk(root)
  return tuple(refs)

def bind_lane(root:LaneExpr, base_args:tuple[View|Sym, ...]=(), *, transform=None) -> tuple[LaneExpr, tuple[View|Sym, ...]]:
  args, amap, memo = list(base_args), dict[Any, int](), dict[LaneExpr, LaneExpr]()
  def go(u:LaneExpr) -> LaneExpr:
    if u in memo: return memo[u]
    if isinstance(u, LRef):
      if transform is not None: res = transform(u)
      else:
        if u.ref not in amap: amap[u.ref] = len(args); args.append(u.ref)
        res = LParam(amap[u.ref], u.dtype)
    elif isinstance(u, LUnary): res = LUnary(u.op, go(u.x), u.dtype)
    elif isinstance(u, LBinary): res = LBinary(u.op, go(u.a), go(u.b), u.dtype)
    elif isinstance(u, LWhere): res = LWhere(go(u.cond), go(u.t), go(u.f), u.dtype)
    elif isinstance(u, LCast): res = LCast(go(u.x), u.dtype, u.bitcast)
    elif isinstance(u, LSf): res = LSf(u.op, tuple(go(a) for a in u.args), u.dtype)
    else: res = u
    memo[u] = res
    return res
  return go(root), tuple(args)

# **** Structured TileIR Statements & Control Flow ****

@dataclass(frozen=True, slots=True)
class Group:
  n: Sym; me: Sym; lead: Sym; coord: Sym; rect: Sym; kind: str = "rect"; noc: int = 0

@dataclass(frozen=True, slots=True, eq=False)
class Loop:
  var: Var; n: int|Sym; body: list[Node] = field(default_factory=list)
  locals: tuple[Buf, ...] = ()

@dataclass(frozen=True, slots=True, eq=False)
class When:
  cond: Sym; body: list[Node] = field(default_factory=list)

def scalar_views(expr:Sym):
  for var in expr.vars():
    if var.kind == "scalar":
      yield var.ref
      yield from scalar_views(var.ref.offset)

class StmtBase:
  __slots__ = ()
  @property
  def risc(self): return effect(self).risc
  @property
  def read_views(self): return effect(self).reads
  @property
  def write_views(self): return effect(self).writes
  @property
  def reads(self): return tuple(dict.fromkeys(v.buf for v in self.read_views if not v.buf.dram))
  @property
  def writes(self): return tuple(v.buf for v in self.write_views if not v.buf.dram)

# -- NoC ops (BRISC / NCRISC) --

@dataclass(frozen=True, slots=True)
class Send:
  to: Sym
  frm: Sym

@dataclass(frozen=True, slots=True)
class Gather:
  to: Sym

class Link(Enum):
  LINK = "link"

LINK = Link.LINK
@dataclass(frozen=True, slots=True)
class Atomic:
  op: str

@dataclass(frozen=True, slots=True, eq=False)
class Barrier(StmtBase):
  route: Group

Route = Group | Send | Gather | Atomic | Link | None

@dataclass(frozen=True, slots=True, eq=False)
class Copy(StmtBase):
  dst: View
  src: View
  route: Route = None

  def __post_init__(self):
    d, s, r = self.dst, self.src, self.route
    if not ((r is None and (d.buf.dram and s.buf.l1 or d.buf.l1 and s.buf.dram)) or
            (isinstance(r, Group) and d.buf.l1 and (s.buf.dram or s.buf.l1)) or
            (isinstance(r, (Send, Gather, Link, Atomic)) and d.buf.l1 and s.buf.l1)):
      raise ValueError(f"invalid copy route {s.space} -> {d.space} via {r}")
    if d.dtype is not s.dtype or d.layout is not s.layout:
      raise ValueError("copy requires matching dtype and layout")
    if int(d.nbytes) != int(s.nbytes) or not 0 < int(d.nbytes) < 2**32:
      raise ValueError(f"copy size mismatch: {d.render()} ({d.nbytes} bytes) <- {s.render()} ({s.nbytes} bytes)")
    if d.buf.value_range and (s.buf.value_range != d.buf.value_range or isinstance(r, Atomic)
                              or s.dtype is not s.buf.dtype or d.dtype is not d.buf.dtype):
      raise ValueError("cannot overwrite a contracted index with unverified data")
    if isinstance(r, Atomic) and (r.op != "add" or s.numel != 1 or s.dtype not in (dtypes.i32, dtypes.u32)):
      raise ValueError('Atomic("add") requires a single 32-bit L1 integer')
    if (isinstance(r, (Send, Gather, Link)) or isinstance(r, Group) and s.buf.l1) and not (s.is_contiguous() and d.is_contiguous()):
      raise ValueError("peer transfers require contiguous views")

  @property
  def dma(self) -> bool: return self.src.buf.dram or self.dst.buf.dram
  @property
  def local(self) -> View: return self.dst if self.src.buf.dram else self.src

  def asynchronous(self, buf:Buf) -> bool:
    # Address operands are read synchronously, even on a queued transfer.
    return (self.dma or isinstance(self.route, Send)) and buf in (self.src.buf, self.dst.buf)

  def remote_write(self, buf:Buf) -> bool:
    return buf is self.dst.buf and (self.src.buf.dram and isinstance(self.route, Group) or isinstance(self.route, Send))

def is_tileize(v:View) -> bool:
  from tinybh.kernel.view import ROW_MAJOR
  return v.layout is ROW_MAJOR and len(v.shape) == 4 and v.shape[-2] == 1 and v.shape[0] > 1

@dataclass(frozen=True, slots=True)
class Resolved:
  """Derived hardware lowering metadata computed from semantic Stmt ops."""
  in_fmt: str = ""
  out_fmt: str = ""
  fidelity_incr: int = 0
  src_a_fmt: str = ""
  src_b_fmt: str = ""
  dst_acc: str = ""
  na: int = 1
  nb: int = 1
  base: int = 0
  shape: tuple[int, ...] = ()
  dtype: DType|None = None
  round_10b: int = 0
  acc_dtype: str = ""

@dataclass(frozen=True, slots=True, eq=False)
class Unpack(StmtBase):
  unit: int
  src: View
  dst: View|None = None
  transpose: bool = False
  @property
  def tileize(self) -> bool: return is_tileize(self.src)

@dataclass(frozen=True, slots=True, eq=False)
class Mov(StmtBase):
  dst: View|int
  src: View|int
  release: int = NONE
  bcast: int = 0
  row: int = 0

@dataclass(frozen=True, slots=True, eq=False)
class Transpose(StmtBase): pass

@dataclass(frozen=True, slots=True, eq=False)
class Release(StmtBase):
  release: int

@dataclass(frozen=True, slots=True, eq=False)
class Fill(StmtBase):
  dst: View
  value: int|float
  thread: int = MATH

@dataclass(frozen=True, slots=True, eq=False)
class ZeroDst(StmtBase):
  dst: View

@dataclass(frozen=True, slots=True, eq=False)
class Mvmul(StmtBase):
  dst: View
  phases: int = 0
  release: int = NONE
  bcast: bool = False
  pool: bool = False

@dataclass(frozen=True, slots=True, eq=False)
class Elw(StmtBase):
  op: str
  dst: View
  acc: bool = False
  bcast: int = 0
  phases: int = 0
  release: int = NONE

# -- SFPU on MATH or PACK --

@dataclass(frozen=True, slots=True, eq=False)
class Sfpu(StmtBase):
  dst: View; expr: LaneExpr; args: tuple[View|Sym, ...] = (); thread: int = MATH; span: int = 1
  reduce: str = ""; axis: tuple[int, ...] = ()

@dataclass(frozen=True, slots=True)
class SfpSeq:
  """SFPLOADMACRO per-subunit schedule: (template_idx, delay[, flags]); store is (delay[, flags])."""
  simple: tuple[int, ...]|None = None
  mad: tuple[int, ...]|None = None
  round: tuple[int, ...]|None = None
  store: tuple[int, ...]|None = None

@dataclass(frozen=True, slots=True, eq=False)
class SfpMacro(StmtBase):
  dst: View; args: tuple[View, ...]; words: tuple[int, ...]; templates: tuple[int, ...] = ()
  seqs: tuple[Any, ...] = (); setup: tuple[int, ...] = (); store_format: int = 0; thread: int = MATH; span: int = 1
  expr: LaneExpr|None = None

@dataclass(frozen=True, slots=True, eq=False)
class Pack(StmtBase):
  dst: View
  src: View
  relu: bool|tuple[str, float] = False
  l1_acc: bool|Sym = False
  cols: int = 16
  fill: float|None = 0.0
  rows: int = 16
  @property
  def untileize(self) -> bool: return is_tileize(self.dst)

Stmt = Copy | Barrier | Unpack | Mov | Transpose | Release | Fill | ZeroDst | Mvmul | Elw | Sfpu | SfpMacro | Pack
Node = Loop | When | Stmt

class Effect(NamedTuple):
  risc: int
  reads: tuple[View, ...] = ()
  writes: tuple[View, ...] = ()
  uses: int = NONE       # occupied banks required
  gives: int = NONE      # empty banks required
  release: int = NONE
  live: bool = False     # SFPU cannot consume ZEROACC rows
  fill: bool = False     # MOV via a temporary source bank
  rows: int = 1          # physical row granularity, including implicit writes
  fence: bool = False
  indices: tuple[Sym,...] = ()  # control operands outside the memory views

  @property
  def riscs(self): return tuple(range(5)) if self.fence else (UNPACK, MATH) if self.fill else (self.risc,)
  @property
  def banks(self): return self.uses | self.gives, self.gives | self.release

@functools.lru_cache(maxsize=4096)
def effect(s:Stmt) -> Effect:
  """Hardware effects, including implicit reads from L1 in address expressions."""
  refs = ()
  match s:
    case Barrier(Group(n, me, lead, coord, rect)):
      return Effect(NCRISC, fence=True, indices=(n, me, lead, coord, rect))
    case Copy(d, x, route):
      brisc = route.noc == 0 if isinstance(route, Group) else x.buf.dram or route is LINK
      e = Effect(BRISC if brisc else NCRISC, (x,d) if isinstance(route, Atomic) else (x,), (d,))
      match route:
        case Group(n, me, lead, coord, rect): refs = (n, me, lead, coord, rect)
        case Send(to, frm): refs = (to, frm)
        case Gather(to): refs = (to,)
    case Unpack(unit, x, d):
      e = Effect(UNPACK, (x,), (d,) if d is not None else (), gives=NONE if d is not None else 1 << unit)
    case Mov(d, x, rel):
      e = Effect(MATH, (x,) if isinstance(x, View) else (), (d,) if isinstance(d, View) else (),
                 x if isinstance(x, int) else NONE, d if isinstance(d, int) else NONE, rel, fill=isinstance(d, int) or isinstance(x, View),
                 rows=8 if x == SRCA or s.bcast & 2 else 4 if isinstance(x, View) else 1)
    case Release(rel): return Effect(MATH, uses=rel, release=rel)
    case Transpose(): return Effect(MATH, uses=SRCB)
    case Fill(d, _, t): return Effect(t, writes=(d,), rows=4)
    case ZeroDst(d): return Effect(MATH, writes=(d,), rows=16)
    case Mvmul(d): return Effect(MATH, (d,), (d,), BOTH, release=s.release, rows=4 if s.pool or d.shape[-2] == 4 else 8)
    case Elw(op, d): return Effect(MATH, (d,) if s.acc or op == "mul" else (), (d,), BOTH, release=s.release, rows=8)
    case Sfpu(d, expr, args) | SfpMacro(d, args, expr=expr):
      operands = (*args, *(lane_refs(expr) if expr is not None else ()))
      refs = tuple(a for a in operands if isinstance(a, Sym))
      e = Effect(s.thread, tuple(dict.fromkeys(a for a in operands if isinstance(a, View))), (d,), live=True, rows=4)
    case Pack(d, x, _, add):
      refs = (add,) if isinstance(add, Sym) else ()
      e = Effect(PACK, (x,) if add is False else (x, d), (d,))
    case _: raise TypeError(s)
  extra = tuple(v for r in (*refs, *(v.offset for v in (*e.reads, *e.writes))) for v in scalar_views(r))
  if extra: e = e._replace(reads=tuple(dict.fromkeys((*e.reads, *extra))))
  return e._replace(indices=refs) if refs else e

# Memory SSA. Allocation descriptors are places. Values name immutable versions
# of a place, including the empty/live state of the two source banks.
Place = Buf | int

@dataclass(frozen=True, slots=True)
class Value:
  place: Place
  version: int

  def __str__(self):
    b = self.place
    name = ("A" if b == SRCA else "B") if isinstance(b, int) else (f"p{b.slot}" if b.is_param else f"b{b.id}")
    return f"{name}.{self.version}"

@dataclass(frozen=True, slots=True)
class Binding:
  op: Node
  inputs: tuple[Value, ...]
  outputs: tuple[Value, ...]
  params: tuple[Value, ...] = ()
  body: tuple[Binding, ...] = ()
  yields: tuple[Value, ...] = ()

@dataclass(frozen=True, slots=True)
class Kernel:
  name: str
  params: tuple[Buf|Var, ...]
  cores: int|Sym
  body: tuple[Binding, ...]
  bufs: tuple[Buf, ...]
  outputs: tuple[Buf, ...] = ()

  def schedule(self, *, arrivals:dict[Copy, Sym]|None=None) -> list[Node]:
    """Erase version numbers only after checking their physical realization."""
    def erase(block):
      return [replace(b.op, body=erase(b.body)) if isinstance(b.op, (Loop, When)) else b.op for b in block]
    nodes = erase(self.body)
    def verify(actual, expected):
      for a, e in zip(actual, expected, strict=True):
        if (a.inputs, a.outputs, a.params, a.yields) != (e.inputs, e.outputs, e.params, e.yields):
          raise ValueError(f"{self.name}: stale or undefined value in {type(a.op).__name__}")
        verify(a.body, e.body)
    verify(self.body, bind_ssa(nodes))
    from tinybh.kernel.verify import verify_memory
    verify_memory(self, nodes, arrivals=arrivals)
    return nodes

def _bank_step(s:Stmt, live:int) -> int:
  """A bank has one owner between its give and its last use."""
  e = effect(s)
  # A fused Dst -> SrcB -> Dst broadcast borrows the bank for one op.
  temporary = SRCB if e.fill and not (e.uses or e.gives) else NONE
  if (e.gives | temporary) & live: raise ValueError("source bank already live")
  if e.uses & ~live or e.release & ~e.uses: raise ValueError("invalid bank use or release")
  return (live | e.gives) & ~e.release

def bind_ssa(nodes:list[Node], *, retain_regions=False) -> tuple[Binding, ...]:
  """Bind the traced program or its placed form, including writes introduced by lowering."""
  versions: dict[Place, int] = {}
  def fresh(p:Place) -> Value:
    versions[p] = versions.get(p, 0) + 1
    return Value(p, versions[p])
  def writes(s:Stmt):
    yield from (v.buf for v in s.write_views)
    yield from (b for b in (SRCA, SRCB) if effect(s).banks[1] & b or isinstance(s, Transpose) and b == SRCB)
  def block(nodes, env:dict[Place, Value], entry=NONE):
    def read(p): return env.setdefault(p, Value(p, 0))
    live = entry
    for s in nodes:
      if isinstance(s, (Loop, When)):
        # A region returns the incoming versions when skipped. Its yields
        # feed the next iteration's parameters, or the region results.
        changed = tuple(dict.fromkeys(p for op in iter_stmts(s.body) for p in writes(op) if not isinstance(s, Loop) or p not in s.locals))
        control = s.n if isinstance(s, Loop) else s.cond
        deps = tuple(scalar_views(control)) if isinstance(control, Sym) else ()
        # A previous launch may publish a work count in persistent L1. Each RISC
        # reads the same word independently. No in-kernel producer is allowed.
        for v in deps:
          if (not isinstance(s, Loop) or not v.buf.is_param or not v.buf.l1 or v.buf.output or
              not isinstance(v.offset, Const) or v.checks or v.offset.vmin < 0 or v.offset.vmax >= v.buf.numel or
              v.dtype != v.buf.dtype or v.numel != 1 or v.dtype not in (dtypes.i32, dtypes.u32) or
              any(v.buf in op.writes for op in iter_stmts(nodes_all))):
            raise ValueError("L1-dependent loop bound requires a fixed, read-only L1 input word")
        ins = tuple(map(read, changed))
        params = tuple(map(fresh, changed))
        inner = {**env, **dict(zip(changed, params))}
        body = tuple(block(s.body, inner, live))
        outs = tuple(map(fresh, changed))
        controls = tuple(read(p) for p in sorted({v.buf for v in deps}, key=lambda b:b.slot))
        yield Binding(s if retain_regions else replace(s, body=()), ins + controls, outs, params, body, tuple(inner[p] for p in changed))
      else:
        live = _bank_step(s, live)
        changed = tuple(writes(s))
        banks = (b for b in (SRCA, SRCB) if effect(s).banks[0] & b)
        # Slices update a whole storage version, preserving the untouched bytes.
        deps = dict.fromkeys((*(v.buf for v in s.read_views), *s.reads, *banks, *changed))
        ins = tuple(map(read, deps))
        outs = tuple(map(fresh, changed))
        yield Binding(s, ins, outs)
      env.update(zip(changed, outs))
    if live != entry: raise ValueError("unbalanced source banks across block")
  nodes_all = nodes
  return tuple(block(nodes, {}))

def as_faces(v:View) -> View:
  """Expose the 16-column groups of a plain row-major matrix to the tileizer."""
  from tinybh.kernel.view import ROW_MAJOR
  if v.layout is ROW_MAJOR and len(v.shape) == 2 and v.shape[1] % 16 == 0:
    return v.reshape(v.shape[0],v.shape[1]//16,1,16)
  return v

def face_shape(v:View) -> tuple[int, ...]:
  """Logical compute shape of a physical L1 view."""
  from tinybh.kernel.view import ROW_MAJOR
  v = as_faces(v)
  if len(v.shape) < 2 or v.shape[-1] != 16: raise ValueError(f"expected 16 columns in {v.render()}")
  if v.dtype in dtypes.bfps:
    face = cfg.DTYPE_FMT[dtype_fmt_name(v.dtype)].bfp_face_bytes
    if int(v.nbytes) % face: raise ValueError("BFP requires whole faces")
    if v.shape[-2]*16 == face: return (*v.shape[:-2],16,16)
    return int(v.nbytes) // face, 16, 16
  if v.layout is ROW_MAJOR and len(v.shape) == 4 and v.shape[-2] == 1:
    return v.shape[1], v.shape[0], 16
  return v.shape

def _transpose_bases(nodes:list[Node]) -> dict[Stmt, int]:
  """Find each SrcB producer that must stage at base=16 for a same-block Transpose."""
  bases: dict[Stmt, int] = {}
  def block(body):
    transpose = False
    for s in reversed(body):
      if isinstance(s, (Loop, When)): block(s.body); continue
      if isinstance(s, Transpose): transpose = True
      elif effect(s).gives == SRCB and transpose:
        bases[s] = 16; transpose = False
    if transpose: raise ValueError("b.T() must be in the block that loads SrcB")
  block(nodes)
  return bases

def infer_releases(nodes:list[Node]) -> list[Node]:
  """Walk backwards. A bank borrowed by a loop stays live until after its last iteration."""
  def borrowed(body):
    used = defined = NONE
    for s in iter_stmts(body):
      e = effect(s)
      used |= e.uses & ~defined
      defined |= e.gives
    return used
  def block(body, live):
    out = []
    for s in reversed(body):
      if isinstance(s, (Loop, When)):
        keep = borrowed(s.body)
        if rel := keep & ~live: out.append(Release(rel))
        out.append(replace(s, body=block(s.body, keep)))
        live |= keep
        continue
      e = effect(s)
      if e.gives & ~live: raise ValueError("unused or overwritten source bank already live")
      if isinstance(s, Transpose) and not (live & SRCB): raise ValueError("unused transposed SrcB")
      if isinstance(s, (Mov, Mvmul, Elw)): s = replace(s, release=e.uses & ~live)
      live = (live & ~e.gives) | e.uses
      out.append(s)
    return list(reversed(out))
  return block(nodes, NONE)

def resolve_lowering(name:str, nodes:list[Node]) -> dict[Stmt, Resolved]:
  """Check affine bank ownership and compute derived hardware lowering metadata for every Stmt."""
  from math import prod
  bases = _transpose_bases(nodes)
  bank: dict[int, tuple[DType, int, int, int]] = {}
  resolved: dict[Stmt, Resolved] = {}
  def stage(key, dt, shape, base):
    tiles, rows = prod(shape[:-2]), shape[-2]
    if rows not in (1, 2, 4, 8, 16) or tiles * rows > 64 or tiles > 4: raise ValueError(f"{name}: source bank shape {shape}")
    bank[key] = (dt, tiles, rows, base)
  def check_stmt(s):
    if isinstance(s, Unpack):
      f = cfg.DTYPE_FMT[dtype_fmt_name(s.src.dtype)]
      base = bases.get(s, 0)
      if s.dst is None: stage(1 << s.unit, s.src.dtype, face_shape(s.src), base)
      resolved[s] = Resolved(in_fmt=f.l1_fmt.name, out_fmt=(f.l1_fmt if s.dst is not None else f.src_fmt).name, base=base)
    elif isinstance(s, Mov):
      if isinstance(s.src, View):
        base = bases.get(s, 0)
        if not s.bcast: stage(s.dst, s.src.dtype, s.src.shape, base)
        resolved[s] = Resolved(base=base)
      else:
        dt, n, r, base = bank[s.src]
        if s.dst == SRCA: stage(SRCA, dt, (n, r, 16), 0)
        elif cfg.DTYPE_FMT[dtype_fmt_name(dt)].exp_bits != cfg.DTYPE_FMT[dtype_fmt_name(s.dst.dtype)].exp_bits:
          raise ValueError("source move cannot change exponent width. Convert on pack instead")
        resolved[s] = Resolved(shape=(n, r, 16), dtype=dt, base=base)
    elif isinstance(s, (Mvmul, Elw)):
      (a, na, ra, _), (b, nb, rb, base) = bank[SRCA], bank[SRCB]
      x, y = dtype_fmt_name(a), dtype_fmt_name(b)
      fa, fb = cfg.DTYPE_FMT[x], cfg.DTYPE_FMT[y]
      if fa.exp_bits != fb.exp_bits: raise ValueError(f"{name}: SrcA and SrcB have different exponent widths")
      nt, rows = prod(s.dst.shape[:-2]), s.dst.shape[-2]
      if isinstance(s, Mvmul):
        if ra != 16 or (nt, rows) != (na * nb, 1 if s.pool else rb):
          raise ValueError(f"{name}: incompatible matrix shapes A({na},{ra}) B({nb},{rb}) Dst{ s.dst.shape }")
        if s.pool and (na != 1 or nb != 1): raise ValueError("gmpool takes one face")
        if s.bcast and rb != 1: raise ValueError("BroadcastSrcBRow requires a single logical row")
      elif (nt, rows) != (na, ra) or (nb, rb) != ((1, 1) if s.bcast & 2 else (na, ra)):
        raise ValueError(f"{name}: incompatible elementwise shapes")
      auto, inc = cfg.fidelity_plan(x, y, exact=isinstance(s, Elw))
      if isinstance(s, Elw) and s.op != "mul" or isinstance(s, Mvmul) and s.pool: auto, inc = 1, 0
      resolved[s] = Resolved(fidelity_incr=1 if s.phases and s.phases != auto else inc, base=base, na=na, nb=nb,
                             src_a_fmt=fa.src_fmt.name, src_b_fmt=fb.src_fmt.name, dst_acc=s.dst.dtype.name)
    elif isinstance(s, Pack):
      if s.dst.buf.value_range: raise ValueError("cannot pack into a contracted index buffer")
      if s.src.dtype is dtypes.bf16 and s.dst.dtype is dtypes.f16:
        raise ValueError("direct BF16 to FP16 pack reinterprets exponent bits. Widen to F32 first")
      acc = s.l1_acc is not False
      intermediate = s.src.dtype
      if s.dst.dtype is dtypes.fp8e4m3: intermediate = dtypes.f16
      elif s.dst.dtype is dtypes.bf16 and s.src.dtype is dtypes.f32 and not acc: intermediate = dtypes.bf16
      elif dtypes.is_int(s.dst.dtype): intermediate = s.dst.dtype
      inf = cfg.DTYPE_FMT[dtype_fmt_name(intermediate)].l1_fmt
      resolved[s] = Resolved(in_fmt=inf.name, out_fmt=cfg.DTYPE_FMT[dtype_fmt_name(s.dst.dtype)].l1_fmt.name,
                             acc_dtype=s.dst.dtype.name if acc else "")
  def walk(body):
    for s in body:
      if isinstance(s, (Loop, When)):
        before = bank.copy()
        walk(s.body)
        if bank != before: raise ValueError(f"{name}: unbalanced source banks across block")
        continue
      e = effect(s)
      _bank_step(s, sum(bank))
      check_stmt(s)
      for b in (SRCA, SRCB):
        if e.release & b: del bank[b]
  walk(nodes)
  if bank: raise ValueError(f"{name}: unreleased source banks")
  return resolved

def resolve_precision(name:str, nodes:list[Node]) -> list[Node]:
  """Infer bank releases, resolve default fidelity phases, fold lossless Dst->Dst bcast, and validate."""
  bank: dict[int, DType] = {}
  def walk(body):
    out = []
    for s in body:
      if isinstance(s, (Loop, When)):
        before = bank.copy()
        out.append(replace(s, body=walk(s.body)))
        if bank != before: raise ValueError(f"{name}: unbalanced source banks across block")
        continue
      e = effect(s)
      _bank_step(s, sum(bank))
      inst = s
      if isinstance(s, Unpack) and s.dst is None: bank[1 << s.unit] = s.src.dtype
      elif isinstance(s, Mov):
        if isinstance(s.src, View): bank[s.dst] = s.src.dtype
        elif s.dst == SRCA: bank[SRCA] = bank[s.src]
      elif isinstance(s, (Mvmul, Elw)) and not s.phases:
        x, y = dtype_fmt_name(bank[SRCA]), dtype_fmt_name(bank[SRCB])
        auto, _ = cfg.fidelity_plan(x, y, exact=isinstance(s, Elw))
        if isinstance(s, Elw) and s.op != "mul" or isinstance(s, Mvmul) and s.pool: auto = 1
        inst = replace(s, phases=auto)
      if (isinstance(inst, Mov) and inst.bcast and inst.src == SRCB and inst.release == SRCB and out
          and isinstance(out[-1], Mov) and out[-1].dst == SRCB):
        # Preserve both FP32 halves for a Dst -> B -> Dst broadcast.
        inst = replace(inst, src=out.pop().src, release=NONE)
      out.append(inst)
      for b in (SRCA, SRCB):
        if e.release & b: del bank[b]
    return out
  body = walk(infer_releases(nodes))
  resolve_lowering(name, body)
  return body

# **** Compact, LLM-readable Tile UIR renderer ****

_REL_NAMES = {NONE: "none", SRCA: "a", SRCB: "b", BOTH: "ab"}

def _fmt_stmt(s:Stmt, resolved:dict[Stmt, Resolved]|None=None) -> str:
  r = resolved.get(s) if resolved else None
  match s:
    case Barrier(g): return f"barrier({g.kind})"
    case Copy(dst, src, route):
      match route:
        case Atomic(op): via = f", Atomic({op!r})"
        case Group() as g: via = f", {g.kind} noc={g.noc}"
        case Send(to, frm): via = f", Send({to.render()}, {frm.render()})"
        case Gather(to): via = f", Gather({to.render()})"
        case Link.LINK: via = ", LINK"
        case None: via = ""
      return f"copy({src.render()}, {dst.render()}{via})"
    case Unpack(unit, src, dst, tr):
      fl = "".join(f" {k}" for k, v in (("T", tr), ("tileize", s.tileize)) if v)
      pr = f" [{r.in_fmt}->{r.out_fmt}]" if r and r.in_fmt else ""
      target = dst.render() if dst is not None else ("SRCB" if unit else "SRCA")
      return f"unpack({target}, {src.render()}){fl}{pr}"
    case Mov(dst, src, rel, bc, row):
      def end(v): return v.render() if isinstance(v, View) else ("SRCA" if v == SRCA else "SRCB")
      fl = f", bcast={bc}, row={row}" if bc else f", release={_REL_NAMES[rel]}" if src == SRCA else ""
      return f"mov({end(dst)}, {end(src)}{fl})"
    case Release(rel): return f"release({_REL_NAMES[rel]})"
    case Transpose(): return "src_b.T"
    case Fill(dst, value): return f"full({dst.render()}, {value!r})"
    case ZeroDst(dst): return f"zeroacc({dst.render()})"
    case Mvmul(dst, ph, rel):
      pr = f" [{r.src_a_fmt}x{r.src_b_fmt}->{r.dst_acc} phases={ph}]" if r and r.src_a_fmt else (f" phases={ph}" if ph else "")
      return f"{'gmpool' if s.pool else 'mm'}({dst.render()}, rel={_REL_NAMES[rel]}){pr}"
    case Elw(op, dst, acc, bc, ph, rel):
      fl = (" acc" if acc else "") + (f" bcast={bc}" if bc else "")
      pr = f" [{r.src_a_fmt}x{r.src_b_fmt}->{r.dst_acc} phases={ph}]" if r and r.src_a_fmt else ""
      return f"fpu.{op}({dst.render()}, rel={_REL_NAMES[rel]}){fl}{pr}"
    case Sfpu(dst, expr, args, th, reduce=op, axis=ax):
      body = f"{expr.render()} | {', '.join(a.render() for a in args)}" if args else expr.render()
      if op: body += f", reduce={op}, axis={ax}"
      return f"sfpu({dst.render()}, {body})" + (" @PACK" if th == PACK else "")
    case SfpMacro(dst, args, expr=ex, thread=th):
      rhs = f"{ex.render()} | " if ex is not None else ""
      return f"sfpmacro({dst.render()}, {rhs}{', '.join(a.render() for a in args)})" + (" @PACK" if th == PACK else "")
    case Pack(dst, src, relu, l1_acc, cols, fill, rows):
      fl = (" relu" if relu else "") + (" l1_acc" if l1_acc is True else f" l1_acc={l1_acc.render()}" if isinstance(l1_acc, Sym) else "") + (" untileize" if s.untileize else "")
      if cols != 16 or rows != 16 or fill: fl += f" mask=({rows},{cols}) fill={fill}"
      pr = f" [{r.in_fmt}->{r.out_fmt}]" if r and r.in_fmt else ""
      return f"pack({src.render()}, {dst.render()}){fl}{pr}"
  return repr(s)

def render_kernel(k:Kernel) -> str:
  def storage(b):
    layout = "" if b.dst else " " + b.layout.name
    limits = "" if b.value_range is None else f" value_range={b.value_range}"
    logical = f" logical={b.pad.logical(b.shape,b.layout)} fill={b.pad.fill}" if b.pad else ""
    return f"{b.dtype.name}[{'x'.join(map(str,b.shape))}]{layout}{limits}{logical}"
  p_str = ", ".join(f"{p.name or f'p{p.slot}'}:{storage(p)}" if isinstance(p, Buf) else f"p{p.slot}:{p.name}" for p in k.params)
  lines = [f"kernel {k.name}({p_str}) cores={k.cores}:"]
  for b in k.bufs:
    if not b.is_param:
      dep = f" stages={b.depth}" if b.depth is not None else " stages=auto"
      at_s = "" if b.at is None else f" at={b.at:#x}" if b.l1 else f" at={b.at}"
      lines.append(f"  {'l1' if b.l1 else 'dst'} {b.name or f'b{b.id}'}: {storage(b)}{dep}{at_s}")
  def names(vs): return ", ".join(map(str, vs))
  def emit(block:tuple[Binding,...], ind:int):
    pad = "  " * ind
    for b in block:
      n = b.op
      lhs = names(b.outputs) + " = " if b.outputs else ""
      if isinstance(n, (Loop, When)):
        head = f"for {n.var.name} in 0..{n.n}" if isinstance(n, Loop) else f"on {n.cond.render()}"
        lines.append(f"{pad}{lhs}{head} ({names(b.params)} <- {names(b.inputs)}):")
        emit(b.body, ind + 1)
        lines.append(f"{pad}  yield {names(b.yields)}")
      else: lines.append(f"{pad}{lhs}{_fmt_stmt(n)} [{names(b.inputs)}]")
  emit(k.body, 1)
  return "\n".join(lines)

def iter_stmts(nodes):
  return [s for op in nodes for s in (iter_stmts(op.body) if isinstance(op, (Loop, When)) else (op,))]
