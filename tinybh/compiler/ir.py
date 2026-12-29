"""12-op worker IR (`DMA`, `COMM`, `SCALAR`, `UNPACK`, `FPU`, `SFPU`, `PACK`, `RANGE`, `IF`, `ELSE`, `END`, `SYNC`), `MemRef`, `Val`, and `KernelProgram`."""
from __future__ import annotations
import operator, time
from collections import defaultdict
from dataclasses import dataclass, field, fields, is_dataclass, replace
from math import prod
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary
from tinybh.autogen import tensix as tt
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import DEBUG, VIZ
from tinybh.runtime.abi import L1_END, Program

if TYPE_CHECKING:
  from .lower import InstPlan, Sync
  from .sfpu import LaneExpr
  from tinybh.runtime.grid import Grid

BRISC, NCRISC, UNPACK, MATH, PACK = range(5)
ROLES = ("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2")
ALU = {
  "add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.floordiv, "rem": operator.mod,
  "slt": operator.lt, "eq": operator.eq, "ne": operator.ne, "sll": operator.lshift, "sra": operator.rshift,
  "xor": operator.xor, "and": operator.and_, "or": operator.or_,
  "select": lambda p, t, f: t if p else f, "clamp": lambda x, lo, hi: min(max(x, lo), hi),
}

def opener_of(key: int) -> int: return ~key if key < 0 else key

@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class Val:
  """Symbolic signed 32-bit RV32 integer expression with tracked `[vmin, vmax]` bounds."""
  op: str
  src: tuple[Val, ...]
  arg: int | str | object | None
  vmin: int
  vmax: int
  __hash__ = None  # type: ignore[assignment]
  def __bool__(self): raise TypeError("symbolic condition: use when(), cond() or where()")
  def __add__(self, y): return alu("add", self, y)
  def __sub__(self, y): return alu("sub", self, y)
  def __rsub__(self, y): return alu("sub", y, self)
  def __mul__(self, y): return alu("mul", self, y)
  def __floordiv__(self, y): return alu("div", self, y)
  def __mod__(self, y): return alu("rem", self, y)
  def __lshift__(self, y): return alu("sll", self, y)
  def __rshift__(self, y): return alu("sra", self, y)
  def __and__(self, y): return alu("and", self, y) if isinstance(y, (Val, int)) else NotImplemented
  def __or__(self, y): return alu("or", self, y)
  def __xor__(self, y): return alu("xor", self, y)
  def __invert__(self): return alu("xor", self, 1) if 0 <= self.vmin and self.vmax <= 1 else alu("xor", self, -1)
  def __lt__(self, y): return alu("slt", self, y)
  def __gt__(self, y): return alu("slt", y, self)
  def __le__(self, y): return (self > y) ^ 1
  def __ge__(self, y): return (self < y) ^ 1
  def __eq__(self, y): return alu("eq", self, y)  # type: ignore[override]
  def __ne__(self, y): return alu("ne", self, y)  # type: ignore[override]
  __radd__, __rmul__, __rand__, __ror__, __rxor__ = __add__, __mul__, __and__, __or__, __xor__
  def where(self, x, y):
    """Select `x` if this scalar predicate is nonzero, else `y` (supports both scalars and Dst math values)."""
    for v in (x, y):
      if hasattr(type(v), "_select"): return type(v)._select(self, x, y)
    return alu("select", self, x, y)
  def clamp(self, lo: int, hi: int) -> Val:
    """Clamp this scalar to the inclusive range `[lo, hi]`."""
    if lo > hi: raise ValueError("empty clamp")
    if self.vmin >= lo and self.vmax <= hi: return self
    vmin, vmax = min(max(self.vmin, lo), hi), min(max(self.vmax, lo), hi)
    return val(vmin) if vmin == vmax else node("clamp", (self, val(lo), val(hi)), None, vmin, vmax)
  def evaluate(self, env: dict) -> int:
    """Evaluate this scalar concretely under symbol bindings `env` (wrapping as signed 32-bit)."""
    if not self.src: return self.arg if self.op == "const" else env[self.op, self.arg]  # type: ignore[return-value]
    return (int(ALU[self.op](*(s.evaluate(env) for s in self.src))) + 2**31) % 2**32 - 2**31
  def __repr__(self) -> str:
    match self.op:
      case "load_l1": return f"scalar({self.arg}, {self.src[0]})"
      case "param": return str(self.arg[1])  # type: ignore[index]
      case "index": return f"i{self.arg}"
      case "state" | "result": return f"{self.op}{self.arg[0]}_{self.arg[1]}"
      case _ if not self.src: return str(self.arg)
      case _: return f"{self.op}({', '.join(map(str, self.src))})"

def param(slot: int, name: str, lo: int = -(1 << 31), hi: int = (1 << 31) - 1) -> Val: return node("param", (), (slot, name), lo, hi)
def has_param(v: Val) -> bool: return v.op in ("param", "load_l1", "state", "result") or any(has_param(s) for s in v.src)
def has_state(v: Val) -> bool: return v.op in ("state", "result") or any(map(has_state, v.src))
def state(op, key) -> Val: return node(op, (), key, -2**31, 2**31 - 1)

def load_refs(v) -> tuple:
  if not isinstance(v, Val): return ()
  out = [v.arg, *load_refs(v.arg.offset)] if v.op == "load_l1" else []
  for s in v.src: out.extend(load_refs(s))
  return tuple(out)

def _walk_vals(x):
  if isinstance(x, Val): yield from load_refs(x)
  elif isinstance(x, tuple):
    for y in x: yield from _walk_vals(y)
  elif is_dataclass(x) and not isinstance(x, (MemRef, type)):
    for f in fields(x): yield from _walk_vals(getattr(x, f.name))

def op_load_refs(o: Op) -> tuple:
  refs = [r for x in (*o.src, *o.dst) for r in load_refs(x.offset)]
  if isinstance(o.arg, Region):
    if o.kind in ("RANGE", "IF"):
      for v in (o.arg.bound, o.arg.test, *o.arg.scalars): refs.extend(load_refs(v))
  elif isinstance(o.arg, (Scalar, Store, RemoteRead, Port, Route, Multicast, Send, Gather)): refs.extend(_walk_vals(o.arg))
  else:
    for attr in ("scalar", "accumulate"):
      if isinstance(v := getattr(o.arg, attr, None), Val): refs.extend(load_refs(v))
  return tuple(refs)

_nodes: WeakValueDictionary = WeakValueDictionary()

def node(op: str, src: tuple[Val, ...], arg, lo: int, hi: int) -> Val:
  key = op, tuple(map(id, src)), id(arg) if op == "load_l1" else arg, lo, hi
  if (v := _nodes.get(key)) is None: v = _nodes[key] = Val(op, src, arg, lo, hi)
  return v

def val(x) -> Val:
  if isinstance(x, Val): return x
  if not isinstance(x, int) or not -(1 << 31) <= x < 1 << 31: raise TypeError(f"expected signed RV32 integer, got {x!r}")
  return node("const", (), int(x), int(x), int(x))

def _divmod_recombine(a: Val, b: Val) -> Val | None:
  for q_term, r_term in ((a, b), (b, a)):
    if r_term.op == "rem": r, s = r_term, 1
    elif r_term.op == "mul" and r_term.src[1].op == "const" and r_term.src[1].arg > 0 and r_term.src[0].op == "rem": r, s = r_term.src[0], r_term.src[1].arg
    elif r_term.op == "mul" and r_term.src[0].op == "const" and r_term.src[0].arg > 0 and r_term.src[1].op == "rem": r, s = r_term.src[1], r_term.src[0].arg
    else: continue
    x, c = r.src
    if c.op != "const" or c.arg <= 0 or q_term.op != "mul": continue
    for lhs, rhs in (q_term.src, q_term.src[::-1]):
      if rhs.op == "const" and rhs.arg == c.arg * s and lhs.op == "div" and lhs.src[0] is x and lhs.src[1] is c:
        return x if s == 1 else alu("mul", x, s)
  return None

def alu(op: str, *args) -> Val:
  src = tuple(map(val, args))
  a, b = src[:2]
  match op:
    case "select" if a.vmin == a.vmax: return b if a.vmin else src[2]
    case "select" if b is src[2]: return b
    case "slt" if a.vmax < b.vmin or a.vmin >= b.vmax: return val(a.vmax < b.vmin)
    case "eq" | "ne" if a is b: return val(op == "eq")
    case "eq" | "ne" if a.vmax < b.vmin or a.vmin > b.vmax: return val(op == "ne")
    case "add" if a.op == "const" and not a.arg: return b
    case "add" if (recombined := _divmod_recombine(a, b)) is not None: return recombined
    case "mul" if a.op == "const" and a.arg == 1: return b
    case "sub" if a is b: return val(0)
    case "sub" if a.op == "add" and a.src[0] is b: return a.src[1]
    case "and" if (a.op == "const" and a.arg == 0) or (b.op == "const" and b.arg == 0): return val(0)
    case "and" if b.op == "const" and b.arg >= 0 and (b.arg & (b.arg + 1)) == 0 and 0 <= a.vmin and a.vmax <= b.arg: return a
    case "and" if a.op == "const" and a.arg >= 0 and (a.arg & (a.arg + 1)) == 0 and 0 <= b.vmin and b.vmax <= a.arg: return b
    case "or" | "xor" if a.op == "const" and a.arg == 0: return b
    case "or" | "xor" if b.op == "const" and b.arg == 0: return a
    case "xor" if b.op == "const" and a.op == "xor" and a.src[1] is b: return a.src[0]
  if all(x.op == "const" for x in src): return val(int(ALU[op](*(x.arg for x in src))))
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
      bounds = [ALU[op](x, y) for x in (a.vmin, a.vmax) for y in (b.vmin, b.vmax)]
      lo, hi = (0, min(a.vmax, b.vmax - 1)) if op == "rem" else (min(bounds), max(bounds))
  if lo < -(1 << 31) or hi >= 1 << 31:
    if not any(map(has_state, src)): raise OverflowError(f"RV32 {op} may overflow")
    lo, hi = -2**31, 2**31 - 1
  if lo == hi: return val(lo)
  if b.op == "const" and (op in ("add", "sub") and b.arg == 0 or op in ("mul", "div") and b.arg == 1): return a
  return node(op, src, None, lo, hi)

@dataclass(frozen=True, slots=True, eq=False)
class Multicast:
  leader: Val; target: Val; rect: Val; peers: Val; noc: int; root_xy: tuple[Val, Val] = ()
  def __repr__(self) -> str: return f"mcast(noc={self.noc}, peers={self.peers.arg if self.peers.op == 'const' else f'{self.peers.vmin}..{self.peers.vmax}'})"

@dataclass(frozen=True, slots=True, eq=False)
class Send:
  peer: Val; from_peer: Val; peer_xy: tuple[Val, Val]; from_xy: tuple[Val, Val]; send_pred: Val; recv_pred: Val
  def __repr__(self) -> str: return f"send(peer={self.peer_xy})"

@dataclass(frozen=True, slots=True, eq=False)
class Gather:
  root: Val; root_xy: tuple[Val, Val]; at: Val; count: int; pred: Val; is_root: Val; single_root: bool = True
  def __repr__(self) -> str: return f"gather(count={self.count}, at={self.at}, root={self.root_xy})"

@dataclass(frozen=True)
class Matrix:
  kind: str; fidelity: int | None = None; bcast: int = 0; row: int = 0

@dataclass(frozen=True, eq=False)
class Pack:
  relu: bool | float = False; accumulate: Val | None = None; mask: tuple[int, int] | None = None; fill: float = 0.0

@dataclass(frozen=True, eq=False)
class Lanes:
  fn: str | LaneExpr; pinned: bool = False; group: int | None = None
  def __repr__(self) -> str: return f"{self.fn}{' eval' if self.pinned else ''}{'' if self.group is None else f' pass={self.group}'}"

@dataclass(frozen=True, eq=False)
class Scalar:
  val: Val

@dataclass(frozen=True)
class Reduce:
  kind: str
  def __repr__(self) -> str: return self.kind

@dataclass(frozen=True)
class Bcast:
  row: int | None; col: int | None
  def __repr__(self) -> str: return f"bcast row={self.row} col={self.col}"

@dataclass(frozen=True)
class Stack:
  def __repr__(self) -> str: return "stack"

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
  scope: tuple[int, ...] = (); pitch: int = 1; row_pitch: int = 0; row_major: bool = False
  block: tuple[int, int] | None = None
  __hash__ = None  # type: ignore[assignment]
  @property
  def shape(self) -> tuple[int, ...]:
    from tinybh.runtime.buffer import element_shape
    if self.row_major and self.block is None and len(self.tiles) == 1: return (self.rows, 16 * self.faces)
    return (*self.tiles[:-2], *self.valid) if self.valid else element_shape(self.tiles, self.face, self.block)
  @property
  def face_grid(self) -> tuple[int, ...]:
    if self.row_major and self.block is None and len(self.tiles) == 1: return (1, self.faces)
    if self.valid is not None: return self.tiles
    return (*self.shape[:-2], self.shape[-2] // self.rows, self.shape[-1] // 16)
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
    return Buffer(self.shape, self.dtype, space, layout=ROW_MAJOR) if self.row_major else Buffer(self.tiles, self.dtype, space, _face=self.rows, _block=self.block, valid=self.valid)
  def __repr__(self) -> str: return f"%{self.id}" + (f"[{self.offset}]" if self.offset is not val(0) else "")

@dataclass(frozen=True, slots=True)
class Row:
  ref: MemRef; off: int = 0
  def __add__(self, k: int): return Row(self.ref, self.off + k) if isinstance(k, int) else NotImplemented
  def __sub__(self, k: int): return Row(self.ref, self.off - k) if isinstance(k, int) else NotImplemented

@dataclass(frozen=True, slots=True)
class DstCoord:
  ref: MemRef; dim: str; off: int = 0

@dataclass(frozen=True, slots=True)
class Base:
  field: object; ref: MemRef

@dataclass(frozen=True, slots=True)
class TX:
  word: tt.Tensix; field: tt.BitField; operand: Row | DstCoord
  def bind(self, row_of):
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
  def optional(self): return self.bound.vmin == 0 or self.test is not None

@dataclass(frozen=True, slots=True)
class Store:
  index: Val; value: Val

@dataclass(frozen=True, slots=True, eq=False)
class RemoteRead:
  peer: Val
  peer_xy: tuple[Val, Val] = ()

@dataclass(frozen=True, slots=True, eq=False)
class Barrier:
  leader: Val; target: Val; rect: Val; peers: Val

@dataclass(frozen=True, slots=True, eq=False)
class Route(Barrier):
  peer: Val; valid: Val; capacity: int
  peer_xy: tuple[Val, Val] = ()

@dataclass(frozen=True, slots=True)
class ShardHint:
  """Untrusted proof hint: `g.shard(*dims)` partitions `0..prod(dims)-1` contiguously across `cores`."""
  opener: int; dims: tuple[int, ...]; cores: int

@dataclass(frozen=True, slots=True)
class LoopHint:
  """Untrusted proof hint attached to a `RANGE` loop (e.g. recurrence or invariant kind for Lean)."""
  opener: int; kind: str; payload: tuple[object, ...] = ()

@dataclass(frozen=True, slots=True, eq=False)
class Port:
  peer: Val; sources: tuple[int, ...]; targets: tuple[int, ...]; depth: int
  def buffers(self, o): return (o.dst[0], o.src[0]) if isinstance(self, Push) else (o.src[0], o.dst[0])

class Push(Port): __slots__ = ()
class Pop(Port): __slots__ = ()

@dataclass(frozen=True, slots=True, eq=False)
class Op:
  id: int; kind: str; src: tuple[MemRef, ...] = (); dst: tuple[MemRef, ...] = ()
  arg: (str | Region | Matrix | Lanes | Scalar | Reduce | Bcast | Stack | Shuffle | Multicast | Send | Gather | Store |
        RemoteRead | Barrier | Port | tuple | InstPlan | Sync | None) = None
  role: int | None = None; origin: str = ""; scope: tuple[int, ...] = ()
  @property
  def dma(self) -> bool: return self.kind == "DMA" and any(x.space == "DRAM" for x in self.src + self.dst)
  def __repr__(self) -> str:
    lhs, args, arg = ", ".join(map(str, self.dst)), ", ".join(map(str, self.src)), ("" if self.arg is None else f" {self.arg}")
    if isinstance(self.arg, Region):
      arg = ""
      if self.kind == "RANGE": args, lhs = ", ".join(filter(None, (str(self.arg.bound), args))), ", ".join(filter(None, (str(self.arg.index), lhs)))
      elif self.kind == "IF": args = ", ".join(filter(None, (str(self.arg.bound), args)))
      else: args = ", ".join(filter(None, (f"#{self.arg.opener}", args)))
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
    parts: dict[int, set[int]] = defaultdict(set)
    all_roles = {o.role for o in self.ops if o.role is not None}
    for o in self.ops:
      if o.role is not None:
        roles = all_roles if type(o.arg) is Barrier else (o.role,)
        for k in o.scope: parts[opener_of(k)].update(roles)
    return parts

@dataclass(frozen=True, slots=True)
class KernelProgram:
  """Compiled IR snapshot of a traced kernel at stage `'trace'`, `'select'`, `'place'`, `'streams'`, or `'emit'`."""
  name: str; grid: Grid; cores: int; inputs: tuple[MemRef, ...]; outputs: tuple[MemRef, ...]; ops: tuple[Op, ...]
  stage: str = "trace"; params: tuple[tuple[str, int, int], ...] = (); updates: tuple[tuple[int, int], ...] = ()
  scratch: tuple[MemRef, ...] = (); placement: dict | None = None; streams: tuple | None = None
  binary: Program | None = None; assembly: tuple | None = None; notes: tuple | None = None
  l1_limit: int = L1_END; return_count: int | None = None
  trace: KernelProgram | None = field(default=None, repr=False, compare=False); lowering_notes: tuple[str, ...] = ()
  hints: tuple[ShardHint | LoopHint, ...] = ()

  def result(self, buffers):
    """Unpack the kernel's return buffer(s) (`None`, single `Buffer`, or tuple) from flat output `buffers`."""
    out = tuple(buffers[:self.return_count])
    return None if not out else out[0] if len(out) == 1 else out

  def fit_l1(self, limit: int) -> KernelProgram:
    """Return a program whose L1 footprint fits within `limit` bytes, re-lowering with tighter rings if needed."""
    if self.binary.l1_end <= limit: return self
    from . import TT_KERNEL_CACHE, cached_emit
    if self.trace is None: raise ValueError("replanning requires the original kernel trace")
    trace = replace(self.trace, l1_limit=limit)
    return cached_emit(trace) if TT_KERNEL_CACHE and not VIZ else trace.lower()

  def lower(self, to: str = "emit", *, _trace_ms: float | None = None) -> KernelProgram:
    """Advance lowering from `self.stage` through stage `to` (`'trace'`, `'select'`, `'place'`, `'streams'`, or `'emit'`)."""
    from .emit import emit
    from .lower import place, select, split
    stages = ("trace", "select", "place", "streams", "emit")
    start, stop = stages.index(self.stage), stages.index(to)
    if stop < start: raise ValueError("cannot undo lowering")
    p, steps = self, (select, place, split, emit)[start:stop]
    if start == 0 and stop: p = replace(self, trace=self)
    if not VIZ:
      for step in steps: p = step(p)
      if to == "emit" and DEBUG: _debug_print(p)
      return p
    snaps, timings = [p], ({} if _trace_ms is None else {"trace": _trace_ms})
    for name, step in zip(stages[start + 1 : stop + 1], steps):
      t0 = time.perf_counter(); p = step(p); timings[name] = (time.perf_counter() - t0) * 1000.0; snaps.append(p)
    from tinybh.tools.viz import record_program
    record_program(snaps, timings)
    if to == "emit" and DEBUG: _debug_print(p)
    return p

  def cycles(self, **kw) -> float:
    """Predict device cycles offline using the P150 GNN simulator (auto-lowering to `'place'` if needed)."""
    from tinybh.sim.predict import predict_cycles
    p = self if self.placement is not None else (self.trace or self).lower(to="place")
    return predict_cycles(p, **kw)

  def precision(self, **kw):
    """Audit hardware precision and quirks offline (auto-lowering to `'select'` if needed)."""
    from tinybh.verify.precision import _analyze_kernel
    p = self if self.stage != "trace" and (self.stage != "emit" or self.placement is not None) else (self.trace or self).lower(to="select")
    return _analyze_kernel(p, **kw)

  def __str__(self) -> str: return self.summary()

  def summary(self) -> str:
    """Format a human-readable summary of ops, ring depths, handshakes, loop fast paths, and binary size."""
    at = lambda o: o.origin.rsplit("/", 1)[-1]
    lines = [f"{self.name} ({self.cores} workers, {self.stage})", *map(str, self.ops)]
    if self.lowering_notes: lines.extend(("authored lowering", *("  " + n for n in self.lowering_notes)))
    if self.placement:
      lines.append("rings: how many tokens of a value may wait for their consumer")
      lines.extend(f"  {at(o)} {o.dst[0]} {o.dst[0].space} from {ROLES[o.role]}: depth {slot.depth}" for o in self.ops
                   if o.role is not None and o.dst and (slot := self.placement.get(o.dst[0].id)) is not None and ((o.dma and o.dst[0].space == "L1") or slot.depth > 1))
    if self.streams:
      lines.append("handshakes: the receiver waits at this point for the sender")
      for o in self.ops:
        if o.kind == "UNPACK" and o.dst[0].space in "AB": lines.append(f"  {at(o)} TRISC0 -> TRISC1 Src{o.dst[0].space} token, by DValid")
        elif o.kind == "SYNC":
          s = o.arg
          lines.append(f"  {at(o)} {ROLES[s.src]} -> {ROLES[s.dst]} {s.reason}, by {'hardware semaphore ' + str(s.slot) if s.via == 'sem' else 'L1 counter'}{f', {s.credits} trips ahead allowed' if s.credits else ''}")
    if self.notes:
      lines.append("loops: the fast path each process gave a loop")
      for o in self.ops:
        if o.kind != "RANGE": continue
        lines.append(f"  {at(o)} loop of {o.arg.bound if o.arg.test is None else f'at most {o.arg.bound} while {o.arg.test}'}")
        lines.extend(f"    {ROLES[role]}: {'; '.join(notes[o.id])}" for role, notes in enumerate(self.notes) if o.id in notes)
    if self.binary: lines.append(f"{len(self.binary.image)} B image, {self.binary.ctrl} B control, L1 through {self.binary.l1_end:#x}")
    return "\n".join(lines)

def _debug_print(p: KernelProgram):
  lvl = int(DEBUG.value)
  b = p.binary
  if lvl >= 1:
    extra = ""
    if lvl == 1:
      try: extra = f", ~{p.cycles():.0f} cyc"
      except Exception: pass
      extra += f", {p.precision().bits_off:.2f}b off"
    print(f"kernel {p.name}: {p.cores}c, {len(b.image)} B, L1 {b.l1_end:#x}{extra}")
  if lvl >= 2 and p.trace is not None:
    from .uir import print_uir
    print(print_uir(p.trace, origins=False))
  if lvl >= 3: print(p)
  if lvl >= 4 and b is not None:
    from tinybh.tools.disasm import disassemble
    for tab in disassemble(b.image): print(f"\n[{tab['name']}]\n{tab['src']}")
