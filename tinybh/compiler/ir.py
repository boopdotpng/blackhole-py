"""12-op worker IR (`DMA`, `COMM`, `SCALAR`, `UNPACK`, `FPU`, `SFPU`, `PACK`, `RANGE`, `IF`, `ELSE`, `END`, `SYNC`), `MemRef`, `Val`, and `KernelProgram`."""
from __future__ import annotations
import operator, time
from collections import defaultdict
from dataclasses import dataclass, field, fields, is_dataclass, replace
from math import prod
from typing import Any, Callable, TYPE_CHECKING
from weakref import WeakValueDictionary
from tinybh.autogen import tensix as tt
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import DEBUG, VIZ
from tinybh.runtime.abi import L1_END, Program

if TYPE_CHECKING:
  from .sfpu import LaneExpr
  from tinybh.runtime.grid import Grid

BRISC, NCRISC, UNPACK, MATH, PACK = range(5)
ROLES = ("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2")
ALU: dict[str, Callable[..., Any]] = {
  "add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.floordiv, "rem": operator.mod,
  "slt": operator.lt, "eq": operator.eq, "ne": operator.ne, "sll": operator.lshift, "sra": operator.rshift,
  "xor": operator.xor, "and": operator.and_, "or": operator.or_,
  "select": lambda p, t, f: t if p else f, "clamp": lambda x, lo, hi: min(max(x, lo), hi),
}
_COMMUTATIVE = frozenset(("add", "mul", "and", "or", "xor", "eq", "ne"))

def opener_of(key: int) -> int: return ~key if key < 0 else key

@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class Val:
  """Symbolic signed 32-bit RV32 integer expression with tracked `[vmin, vmax]` bounds."""
  op: str
  src: tuple[Val, ...]
  arg: Any
  vmin: int
  vmax: int
  __hash__ = None  # type: ignore[assignment]
  def __bool__(self): raise TypeError("symbolic condition: use when(), cond() or where()")
  def __rsub__(self, y): return alu("sub", y, self)
  def __and__(self, y): return alu("and", self, y) if isinstance(y, (Val, int)) else NotImplemented
  def __invert__(self): return alu("xor", self, 1 if 0 <= self.vmin and self.vmax <= 1 else -1)
  def __gt__(self, y): return alu("slt", y, self)
  def __le__(self, y): return (self > y) ^ 1
  def __ge__(self, y): return (self < y) ^ 1
  __rand__ = __and__
  def walk(self):
    yield self
    for s in self.src: yield from s.walk()
  def where(self, x, y):
    for v in (x, y):
      if hasattr(type(v), "_select"): return type(v)._select(self, x, y)
    return alu("select", self, x, y)
  def clamp(self, lo: int, hi: int) -> Val:
    if lo > hi: raise ValueError("empty clamp")
    if self.vmin >= lo and self.vmax <= hi: return self
    vmin, vmax = min(max(self.vmin, lo), hi), min(max(self.vmax, lo), hi)
    return val(vmin) if vmin == vmax else node("clamp", (self, val(lo), val(hi)), None, vmin, vmax)
  def evaluate(self, env: dict) -> int:
    if not self.src: return self.arg if self.op == "const" else env[self.op, self.arg]  # type: ignore[return-value]
    return (int(ALU[self.op](*(s.evaluate(env) for s in self.src))) + 2**31) % 2**32 - 2**31
  def __repr__(self) -> str:
    if self.op == "load_l1": return f"scalar({self.arg}, {self.src[0]})"
    if self.op == "param": return str(self.arg[1])
    if self.op == "index": return f"i{self.arg}"
    if self.op in ("state", "result"): return f"{self.op}{self.arg[0]}_{self.arg[1]}"
    return str(self.arg) if not self.src else f"{self.op}({', '.join(map(str, self.src))})"

for _op, _ms in (("add", ("__add__", "__radd__")), ("sub", ("__sub__",)), ("mul", ("__mul__", "__rmul__")),
                 ("div", ("__floordiv__",)), ("rem", ("__mod__",)), ("sll", ("__lshift__",)), ("sra", ("__rshift__",)),
                 ("or", ("__or__", "__ror__")), ("xor", ("__xor__", "__rxor__")), ("slt", ("__lt__",)),
                 ("eq", ("__eq__",)), ("ne", ("__ne__",))):
  for _m in _ms: setattr(Val, _m, lambda self, y, _op=_op: alu(_op, self, y))

def param(slot: int, name: str, lo: int = -(1 << 31), hi: int = (1 << 31) - 1) -> Val: return node("param", (), (slot, name), lo, hi)
def state(op: str, key: Any) -> Val: return node(op, (), key, -2**31, 2**31 - 1)
def has_param(v: Val) -> bool: return any(x.op in ("param", "load_l1", "state", "result") for x in v.walk())
def has_state(v: Val) -> bool: return any(x.op in ("state", "result") for x in v.walk())

def load_refs(v: Any) -> tuple:
  if not isinstance(v, Val): return ()
  return tuple(r for x in v.walk() if x.op == "load_l1" for r in (x.arg, *load_refs(x.arg.offset)))

def _iter_vals(x):
  if isinstance(x, Val): yield x
  elif isinstance(x, tuple):
    for y in x: yield from _iter_vals(y)
  elif is_dataclass(x) and not isinstance(x, (MemRef, type)):
    for f in fields(x): yield from _iter_vals(getattr(x, f.name))

def op_load_refs(o: Op) -> tuple:
  refs = [r for x in (*o.src, *o.dst) for r in load_refs(x.offset)]
  if o.kind not in ("ELSE", "END"):
    for v in _iter_vals(o.arg): refs.extend(load_refs(v))
  return tuple(refs)

_nodes: WeakValueDictionary = WeakValueDictionary()

def node(op: str, src: tuple[Val, ...], arg: Any, lo: int, hi: int) -> Val:
  key = op, tuple(map(id, src)), id(arg) if op == "load_l1" else arg, lo, hi
  if (v := _nodes.get(key)) is None: v = _nodes[key] = Val(op, src, arg, lo, hi)
  return v

def val(x: Any) -> Val:
  if isinstance(x, Val): return x
  if not isinstance(x, int) or not -(1 << 31) <= x < 1 << 31: raise TypeError(f"expected signed RV32 integer, got {x!r}")
  return node("const", (), int(x), int(x), int(x))

def _divmod_recombine(a: Val, b: Val) -> Val | None:
  for q_term, r_term in ((a, b), (b, a)):
    if r_term.op == "rem": r, s = r_term, 1
    elif r_term.op == "mul" and r_term.src[1].op == "const" and r_term.src[1].arg > 0 and r_term.src[0].op == "rem":
      r, s = r_term.src[0], r_term.src[1].arg
    else: continue
    x, c = r.src
    if c.op == "const" and c.arg > 0 and q_term.op == "mul":
      lhs, rhs = q_term.src
      if rhs.op == "const" and rhs.arg == c.arg * s and lhs.op == "div" and lhs.src[0] is x and lhs.src[1] is c:
        return x if s == 1 else alu("mul", x, s)
  return None

def alu(op: str, *args) -> Val:
  src = tuple(map(val, args))
  if op in _COMMUTATIVE and src[0].op == "const" and src[1].op != "const": src = (src[1], src[0])
  a, b = src[:2]
  match op:
    case "select" if a.vmin == a.vmax: return b if a.vmin else src[2]
    case "select" if b is src[2]: return b
    case "slt" if a.vmax < b.vmin or a.vmin >= b.vmax: return val(a.vmax < b.vmin)
    case "eq" | "ne" if a is b: return val(op == "eq")
    case "eq" | "ne" if a.vmax < b.vmin or a.vmin > b.vmax: return val(op == "ne")
    case "add" if (recombined := _divmod_recombine(a, b)) is not None: return recombined
    case "sub" if a is b: return val(0)
    case "sub" if a.op == "add" and a.src[0] is b: return a.src[1]
    case "and" if b.op == "const" and b.arg == 0: return val(0)
    case "and" if b.op == "const" and b.arg >= 0 and (b.arg & (b.arg + 1)) == 0 and 0 <= a.vmin and a.vmax <= b.arg: return a
    case "xor" if b.op == "const" and a.op == "xor" and a.src[1] is b: return a.src[0]
  if all(x.op == "const" for x in src): return val(int(ALU[op](*(x.arg for x in src))))
  if b.op == "const" and ((op in ("add", "sub", "or", "xor") and b.arg == 0) or (op in ("mul", "div") and b.arg == 1)): return a
  match op:
    case "select":
      cond, yes, no = src
      limit = yes.vmax
      while cond.op == "and": cond = cond.src[1]
      if cond.op == "slt" and cond.src[0] is yes:
        step = yes.src[1].arg if yes.op == "mul" and yes.src[1].op == "const" and yes.src[1].arg > 0 else 1
        limit = min(limit, (cond.src[1].vmax - 1) // step * step)
      lo, hi = min(yes.vmin, no.vmin), max(limit, no.vmax)
    case "slt" | "eq" | "ne": lo, hi = 0, 1
    case "and" | "or" | "xor":
      lo, hi = (-(1 << 31), (1 << 31) - 1) if min(a.vmin, b.vmin) < 0 else (0, min(a.vmax, b.vmax) if op == "and" else (1 << max(a.vmax, b.vmax).bit_length()) - 1)
    case _:
      if op in ("div", "rem") and (b.vmin <= 0 or a.vmin < 0): raise ValueError("require nonnegative dividend and positive divisor")
      if op == "rem" and a.vmax < b.vmin: return a
      if op in ("sll", "sra") and not 0 <= b.vmin <= b.vmax < 32: raise ValueError("invalid shift")
      bounds = [int(ALU[op](x, y)) for x in (a.vmin, a.vmax) for y in (b.vmin, b.vmax)]
      lo, hi = (0, min(a.vmax, b.vmax - 1)) if op == "rem" else (min(bounds), max(bounds))
  if lo < -(1 << 31) or hi >= 1 << 31:
    if not any(map(has_state, src)): raise OverflowError(f"RV32 {op} may overflow")
    lo, hi = -2**31, 2**31 - 1
  return val(lo) if lo == hi else node(op, src, None, lo, hi)

@dataclass(frozen=True, slots=True, eq=False)
class Multicast:
  leader: Val; target: Val; rect: Val; peers: Val; noc: int; root_xy: tuple[Val, Val] | tuple[()] = ()

@dataclass(frozen=True, slots=True, eq=False)
class Send:
  peer: Val; from_peer: Val; peer_xy: tuple[Val, Val]; from_xy: tuple[Val, Val]; send_pred: Val; recv_pred: Val

@dataclass(frozen=True, slots=True, eq=False)
class Gather:
  root: Val; root_xy: tuple[Val, Val]; at: Val; count: int; pred: Val; is_root: Val; single_root: bool = True

@dataclass(frozen=True)
class Matrix:
  kind: str; fidelity: int | None = None; bcast: int = 0; row: int = 0

@dataclass(frozen=True, eq=False)
class Pack:
  relu: bool | float = False; accumulate: Val | None = None; mask: tuple[int, int] | None = None; fill: float = 0.0

@dataclass(frozen=True, eq=False)
class Lanes:
  fn: str | LaneExpr; pinned: bool = False
  def __repr__(self) -> str: return f"{self.fn}{' eval' if self.pinned else ''}"

@dataclass(frozen=True, eq=False)
class Scalar:
  val: Val

@dataclass(frozen=True)
class Reduce:
  kind: str

@dataclass(frozen=True)
class Bcast:
  row: int | None; col: int | None

@dataclass(frozen=True)
class Stack: pass

@dataclass(frozen=True, slots=True)
class Shuffle:
  kind: str; by: int = 1; size: int = 16; descending: bool = False
  def __post_init__(self):
    if type(self.by) is not int: raise TypeError("shuffle distance must be a static integer")
    if self.kind == "sort_step":
      if type(self.size) is not int or self.size not in (2, 4, 8, 16) or self.by not in (1, 2, 4, 8) or self.by >= self.size:
        raise ValueError("bitonic step needs powers of two with 1 <= distance < size <= 16")
      if type(self.descending) is not bool: raise TypeError("descending must be a bool")
    elif self.kind not in ("shift_rows", "shift_cols", "swap_adjacent", "rotate_pairs"): raise ValueError("unknown shuffle")

@dataclass(frozen=True, slots=True, eq=False)
class MemRef:
  id: int; space: str; tiles: tuple[int, ...]; dtype: DType; rows: int = 16
  offset: Val = field(default_factory=lambda: val(0)); valid: tuple[int, int] | None = None; depth: int | None = 1
  scope: tuple[int, ...] = (); pitch: int = 1; row_pitch: int = 0; row_major: bool = False; block: tuple[int, int] | None = None
  __hash__ = None  # type: ignore[assignment]
  @property
  def _rm_strip(self) -> bool: return self.row_major and self.block is None and len(self.tiles) == 1
  @property
  def shape(self) -> tuple[int, ...]:
    from tinybh.runtime.buffer import element_shape
    if self._rm_strip: return (self.rows, 16 * self.faces)
    return (*self.tiles[:-2], *self.valid) if self.valid else element_shape(self.tiles, self.face, self.block)
  @property
  def face_grid(self) -> tuple[int, ...]:
    if self._rm_strip: return (1, self.faces)
    return self.tiles if self.valid is not None else (*self.shape[:-2], self.shape[-2] // self.rows, self.shape[-1] // 16)
  @property
  def face(self) -> tuple[int, int]: return self.rows, 16
  @property
  def faces(self) -> int: return prod(self.tiles)
  @property
  def stride(self) -> int: return 144 if self.dtype is dtypes.bfp4 else 272 if self.dtype is dtypes.bfp8 else self.rows * 16 * self.dtype.itemsize
  @property
  def nbytes(self) -> int: return self.faces * self.stride
  @property
  def signature(self) -> tuple: return self.space, self.tiles, self.dtype, self.rows, self.valid, self.block or self.face
  def buffer(self):
    from tinybh.runtime.buffer import Buffer, ROW_MAJOR
    space = AddrSpace.LOCAL if self.space == "L1" else AddrSpace.GLOBAL
    return Buffer(self.shape, self.dtype, space=space, layout=ROW_MAJOR) if self.row_major else Buffer(self.tiles, self.dtype, space=space, _face=self.rows, _block=self.block, valid=self.valid)
  def __repr__(self) -> str: return f"%{self.id}" + (f"[{self.offset}]" if self.offset is not val(0) else "")

@dataclass(frozen=True, slots=True)
class Row:
  ref: MemRef; off: int = 0

@dataclass(frozen=True, slots=True)
class DstCoord:
  ref: MemRef; dim: str; off: int = 0

@dataclass(frozen=True, slots=True)
class Base:
  field: Any; ref: MemRef

@dataclass(frozen=True, slots=True)
class TX:
  word: tt.Tensix; field: Any; operand: Row | DstCoord
  def bind(self, row_of) -> Any:
    match self.operand:
      case Row(ref, off): r = row_of(ref) + off
      case DstCoord(ref, "z", _): r = row_of(ref) // 16 % 4
      case DstCoord(ref, "w", _): r = row_of(ref) // 64
      case DstCoord(ref, _, off): r = row_of(ref) // 16 + off
    f = self.field
    return int.__new__(type(self.word), (self.word & ~(f.mask << f.lo)) | f.encode(r))

@dataclass(frozen=True, slots=True)
class Region:
  opener: int; bound: Val; index: Val | None = None; scalars: tuple[Val, ...] = (); test: Val | None = None
  @property
  def optional(self) -> bool: return self.bound.vmin == 0 or self.test is not None

@dataclass(frozen=True, slots=True)
class Store:
  index: Val; value: Val

@dataclass(frozen=True, slots=True, eq=False)
class RemoteRead:
  peer: Val; peer_xy: tuple[Val, Val] | tuple[()] = ()

@dataclass(frozen=True, slots=True, eq=False)
class Barrier:
  leader: Val; target: Val; rect: Val; peers: Val

@dataclass(frozen=True, slots=True)
class ShardHint:
  opener: int; dims: tuple[int, ...]; cores: int

@dataclass(frozen=True, slots=True)
class LoopHint:
  opener: int; kind: str; payload: tuple[object, ...] = ()

@dataclass(frozen=True, slots=True, eq=False)
class Op:
  id: int; kind: str; src: tuple[MemRef, ...] = (); dst: tuple[MemRef, ...] = ()
  arg: Any = None; role: int | None = None; origin: str = ""; scope: tuple[int, ...] = ()
  @property
  def dma(self) -> bool: return self.kind == "DMA" and any(x.space == "DRAM" for x in self.src + self.dst)
  def __repr__(self) -> str:
    lhs, args = ", ".join(map(str, self.dst)), ", ".join(map(str, self.src))
    arg = "" if self.arg is None or isinstance(self.arg, Region) else f" {self.arg}"
    return f"{self.id:3} {'  ' * len(self.scope)}{lhs + ' = ' if lhs else ''}{self.kind}({args}){arg}"

class ProgramIndex:
  __slots__ = ("ops", "by_id", "pos", "ends", "end_ops", "loops", "branches", "users")
  def __init__(self, ops: tuple[Op, ...] | list[Op]):
    self.ops, self.by_id, self.pos, self.ends, self.end_ops, self.loops, self.branches, self.users = ops, {}, {}, {}, {}, {}, set(), defaultdict(list)
    for i, o in enumerate(ops):
      self.by_id[o.id], self.pos[o.id] = o, i
      if o.kind == "END": self.ends[o.arg.opener], self.end_ops[o.arg.opener] = i, o
      elif o.kind == "RANGE": self.loops[o.id] = o.arg
      elif o.kind == "IF": self.branches.add(o.id)
      for x in o.src: self.users[x.id].append(o)
  def trips(self, scope: tuple[int, ...]) -> int: return prod(self.loops[k].bound.vmax for k in scope if k in self.loops)
  def region_participants(self) -> dict[int, set[int]]:
    parts, all_roles = defaultdict(set), {o.role for o in self.ops if o.role is not None}
    for o in self.ops:
      if o.role is not None:
        roles = all_roles if type(o.arg) is Barrier else (o.role,)
        for k in o.scope: parts[opener_of(k)].update(roles)
    return parts

@dataclass(frozen=True, slots=True)
class KernelProgram:
  name: str; grid: Grid; cores: int; inputs: tuple[MemRef, ...]; outputs: tuple[MemRef, ...]; ops: tuple[Op, ...]
  stage: str = "trace"; params: tuple[tuple[str, int, int], ...] = (); updates: tuple[tuple[int, int], ...] = ()
  scratch: tuple[MemRef, ...] = (); placement: dict | None = None; streams: tuple | None = None
  credit_slots: dict | None = None; ctrl_end: int = 0
  binary: Program | None = None; assembly: tuple | None = None; notes: tuple | None = None
  l1_limit: int = L1_END; return_count: int | None = None
  trace: KernelProgram | None = field(default=None, repr=False, compare=False); lowering_notes: tuple[str, ...] = ()
  hints: tuple[ShardHint | LoopHint, ...] = ()

  def result(self, buffers):
    out = tuple(buffers[:self.return_count])
    return None if not out else out[0] if len(out) == 1 else out

  def fit_l1(self, limit: int) -> KernelProgram:
    if self.binary is not None and self.binary.l1_end <= limit: return self
    from . import TT_KERNEL_CACHE, cached_emit
    if self.trace is None: raise ValueError("replanning requires the original kernel trace")
    trace = replace(self.trace, l1_limit=limit)
    return cached_emit(trace) if TT_KERNEL_CACHE and not VIZ else trace.lower()

  def lower(self, to: str = "emit", *, _runtime: bool = False) -> KernelProgram:
    from .emit import emit
    from .lower import place, select, split
    stages = ("trace", "select", "place", "streams", "emit")
    start, stop = stages.index(self.stage), stages.index(to)
    if stop < start: raise ValueError("cannot undo lowering")
    p = replace(self, trace=self) if start == 0 and stop else self
    snaps, timings = [p], {}
    for name, step in zip(stages[start + 1:stop + 1], (select, place, split, emit)[start:stop]):
      t0 = time.perf_counter() if VIZ else 0.0
      p = step(p)
      if VIZ: timings[name] = (time.perf_counter() - t0) * 1000.0; snaps.append(p)
    if VIZ:
      from tinybh.tools.viz import record_program
      record_program(snaps, timings)
    if to == "emit" and DEBUG:
      from tinybh.tools.viz import debug_print
      debug_print(p, runtime=_runtime)
    return p

  def cycles(self, **kw) -> float:
    from tinybh.sim.predict import predict_cycles
    return predict_cycles(self if self.placement is not None else (self.trace or self).lower(to="place"), **kw)

  def precision(self, **kw):
    from tinybh.verify.precision import _analyze_kernel
    return _analyze_kernel(self if self.stage != "trace" and (self.stage != "emit" or self.placement is not None) else (self.trace or self).lower(to="select"), **kw)

  def disasm(self, *, color: bool = True, fold_cfg: bool = True) -> str:
    from tinybh.tools.disasm import format_disasm
    p = self if self.binary is not None else self.lower(to="emit")
    assert p.binary is not None
    return format_disasm(p.binary.image, color=color, fold_cfg=fold_cfg)

  def __str__(self) -> str: return self.summary()
  def summary(self, *, color: bool = True) -> str:
    from tinybh.tools.viz import format_program
    return format_program(self, color=color)
