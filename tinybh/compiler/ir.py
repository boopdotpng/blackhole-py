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
from tinybh.helpers import DEBUG, VIZ, colored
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

def opener_of(key: int) -> int:
  """Return the positive opener op id for a scope key (`~k` for an else-arm)."""
  return ~key if key < 0 else key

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

def param(slot: int, name: str, lo: int = -(1 << 31), hi: int = (1 << 31) - 1) -> Val:
  """Construct a launch-scalar `Val` parameter node at ABI `slot` with inclusive bounds `[lo, hi]`."""
  return node("param", (), (slot, name), lo, hi)
def has_param(v: Val) -> bool:
  """Return whether `v` depends on any launch parameter, L1 scalar load, or loop-carried state."""
  return v.op in ("param", "load_l1", "state", "result") or any(has_param(s) for s in v.src)
def has_state(v: Val) -> bool:
  """Return whether `v` depends on any loop-carried scalar state or loop result."""
  return v.op in ("state", "result") or any(map(has_state, v.src))
def state(op: str, key: Any) -> Val:
  """Construct a loop-carried scalar state or result `Val` node."""
  return node(op, (), key, -2**31, 2**31 - 1)

def load_refs(v: Any) -> tuple:
  """Collect all `MemRef`s read by `load_l1` scalar loads inside `v`."""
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
  """Collect all `MemRef`s indirectly read via `load_l1` expressions in `o`."""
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

def node(op: str, src: tuple[Val, ...], arg: Any, lo: int, hi: int) -> Val:
  """Intern and return a `Val` node with bounds `[lo, hi]`."""
  key = op, tuple(map(id, src)), id(arg) if op == "load_l1" else arg, lo, hi
  if (v := _nodes.get(key)) is None: v = _nodes[key] = Val(op, src, arg, lo, hi)
  return v

def val(x: Any) -> Val:
  """Lift a Python signed 32-bit `int` (or existing `Val`) into a `Val`."""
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
  """Apply a symbolic RV32 ALU operation with constant folding, algebraic simplification, and `[vmin, vmax]` propagation."""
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
      bounds = [int(ALU[op](x, y)) for x in (a.vmin, a.vmax) for y in (b.vmin, b.vmax)]
      lo, hi = (0, min(a.vmax, b.vmax - 1)) if op == "rem" else (min(bounds), max(bounds))
  if lo < -(1 << 31) or hi >= 1 << 31:
    if not any(map(has_state, src)): raise OverflowError(f"RV32 {op} may overflow")
    lo, hi = -2**31, 2**31 - 1
  if lo == hi: return val(lo)
  if b.op == "const" and (op in ("add", "sub") and b.arg == 0 or op in ("mul", "div") and b.arg == 1): return a
  return node(op, src, None, lo, hi)

@dataclass(frozen=True, slots=True, eq=False)
class Multicast:
  """NoC multicast descriptor (leader predicate, root NIU coordinate, target rectangle, peer count, and NoC index)."""
  leader: Val; target: Val; rect: Val; peers: Val; noc: int; root_xy: tuple[Val, Val] | tuple[()] = ()
  def __repr__(self) -> str: return f"mcast(noc={self.noc}, peers={self.peers.arg if self.peers.op == 'const' else f'{self.peers.vmin}..{self.peers.vmax}'})"

@dataclass(frozen=True, slots=True, eq=False)
class Send:
  """Point-to-point NoC L1 exchange descriptor with destination/source peer coordinates and send/receive predicates."""
  peer: Val; from_peer: Val; peer_xy: tuple[Val, Val]; from_xy: tuple[Val, Val]; send_pred: Val; recv_pred: Val
  def __repr__(self) -> str: return f"send(peer={self.peer_xy})"

@dataclass(frozen=True, slots=True, eq=False)
class Gather:
  """NoC gather descriptor collecting `count` peer blocks into slot `at` on `root`."""
  root: Val; root_xy: tuple[Val, Val]; at: Val; count: int; pred: Val; is_root: Val; single_root: bool = True
  def __repr__(self) -> str: return f"gather(count={self.count}, at={self.at}, root={self.root_xy})"

@dataclass(frozen=True)
class Matrix:
  """FPU matrix or elementwise operation descriptor (`kind`, optional `fidelity` phases, `bcast` mode, and `row`)."""
  kind: str; fidelity: int | None = None; bcast: int = 0; row: int = 0

@dataclass(frozen=True, eq=False)
class Pack:
  """Packer operation descriptor (`relu`, `accumulate` L1 predicate, edge `mask`, and `fill` value)."""
  relu: bool | float = False; accumulate: Val | None = None; mask: tuple[int, int] | None = None; fill: float = 0.0

@dataclass(frozen=True, eq=False)
class Lanes:
  """SFPU lane operation descriptor holding a named primitive or `LaneExpr`, pin flag, and optional pass group."""
  fn: str | LaneExpr; pinned: bool = False; group: int | None = None
  def __repr__(self) -> str: return f"{self.fn}{' eval' if self.pinned else ''}{'' if self.group is None else f' pass={self.group}'}"

@dataclass(frozen=True, eq=False)
class Scalar:
  """SFPU scalar splat descriptor broadcasting an RV32 `Val` across every lane."""
  val: Val

@dataclass(frozen=True)
class Reduce:
  """SFPU reduction descriptor (`row_sum`, `col_sum`, `sum_all`, `row_max`, `col_max`, `max_all`)."""
  kind: str
  def __repr__(self) -> str: return self.kind

@dataclass(frozen=True)
class Bcast:
  """SFPU face broadcast descriptor for a static `row` and/or `col`."""
  row: int | None; col: int | None
  def __repr__(self) -> str: return f"bcast row={self.row} col={self.col}"

@dataclass(frozen=True)
class Stack:
  """SFPU stack descriptor concatenating matching Dst values along a leading axis."""
  def __repr__(self) -> str: return "stack"

@dataclass(frozen=True, slots=True)
class Shuffle:
  """SFPU intra-face shuffle descriptor (`shift_rows`, `shift_cols`, `swap_adjacent`, `rotate_pairs`, `sort_step`)."""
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
  """Typed tensor storage reference in `DRAM`, `L1`, `A`, `B`, or `Dst` with face geometry, offset, and scope."""
  id: int; space: str; tiles: tuple[int, ...]; dtype: DType; rows: int = 16
  offset: Val = field(default_factory=lambda: val(0)); valid: tuple[int, int] | None = None; depth: int | None = 1
  scope: tuple[int, ...] = (); pitch: int = 1; row_pitch: int = 0; row_major: bool = False
  block: tuple[int, int] | None = None
  __hash__ = None  # type: ignore[assignment]
  @property
  def shape(self) -> tuple[int, ...]:
    """Logical element shape `(..., H, W)` of this reference."""
    from tinybh.runtime.buffer import element_shape
    if self.row_major and self.block is None and len(self.tiles) == 1: return (self.rows, 16 * self.faces)
    return (*self.tiles[:-2], *self.valid) if self.valid else element_shape(self.tiles, self.face, self.block)
  @property
  def face_grid(self) -> tuple[int, ...]:
    """Face-level grid shape `(..., face_rows, face_cols)`."""
    if self.row_major and self.block is None and len(self.tiles) == 1: return (1, self.faces)
    if self.valid is not None: return self.tiles
    return (*self.shape[:-2], self.shape[-2] // self.rows, self.shape[-1] // 16)
  @property
  def face(self) -> tuple[int, int]:
    """Single face dimensions `(rows, 16)`."""
    return self.rows, 16
  @property
  def faces(self) -> int:
    """Total number of faces in this reference."""
    return prod(self.tiles)
  @property
  def stride(self) -> int:
    """Byte size of one face in storage."""
    return 144 if self.dtype is dtypes.bfp4 else 272 if self.dtype is dtypes.bfp8 else self.rows * 16 * self.dtype.itemsize
  @property
  def nbytes(self) -> int:
    """Total byte size of this reference."""
    return self.faces * self.stride
  @property
  def signature(self) -> tuple:
    """Layout/type identity tuple used for compatibility and coalescing checks."""
    return self.space, self.tiles, self.dtype, self.rows, self.valid, self.block or self.face
  def buffer(self):
    """Construct an offline `Buffer` descriptor matching this `MemRef`."""
    from tinybh.runtime.buffer import Buffer, ROW_MAJOR
    space = AddrSpace.LOCAL if self.space == "L1" else AddrSpace.GLOBAL
    return Buffer(self.shape, self.dtype, space=space, layout=ROW_MAJOR) if self.row_major else Buffer(self.tiles, self.dtype, space=space, _face=self.rows, _block=self.block, valid=self.valid)
  def __repr__(self) -> str: return f"%{self.id}" + (f"[{self.offset}]" if self.offset is not val(0) else "")

@dataclass(frozen=True, slots=True)
class Row:
  """Symbolic Dst row address `row(ref) + off` bound during emission."""
  ref: MemRef; off: int = 0
  def __add__(self, k: int): return Row(self.ref, self.off + k) if isinstance(k, int) else NotImplemented
  def __sub__(self, k: int): return Row(self.ref, self.off - k) if isinstance(k, int) else NotImplemented

@dataclass(frozen=True, slots=True)
class DstCoord:
  """Symbolic Dst face/bank coordinate (`z`, `w`, or `face`) bound during emission."""
  ref: MemRef; dim: str; off: int = 0

@dataclass(frozen=True, slots=True)
class Base:
  """Unbound hardware base-address configuration write for `ref`."""
  field: Any; ref: MemRef

@dataclass(frozen=True, slots=True)
class TX:
  """Tensix instruction word with one symbolic `Row` or `DstCoord` bitfield patched at emission."""
  word: tt.Tensix; field: Any; operand: Row | DstCoord
  def bind(self, row_of) -> Any:
    """Patch `self.field` with the concrete Dst row/coordinate returned by `row_of(ref)`."""
    match self.operand:
      case Row(ref, off): r = row_of(ref) + off
      case DstCoord(ref, "z", _): r = row_of(ref) // 16 % 4
      case DstCoord(ref, "w", _): r = row_of(ref) // 64
      case DstCoord(ref, _, off): r = row_of(ref) // 16 + off
    f = self.field
    return int.__new__(type(self.word), (self.word & ~(f.mask << f.lo)) | f.encode(r))

@dataclass(frozen=True, slots=True)
class Region:
  """Control-flow region header for `RANGE`, `IF`, `ELSE`, and `END` ops."""
  opener: int; bound: Val; index: Val | None = None; scalars: tuple[Val, ...] = (); test: Val | None = None
  @property
  def optional(self) -> bool:
    """Whether this region may execute zero times (`bound.vmin == 0` or a `while` test is present)."""
    return self.bound.vmin == 0 or self.test is not None

@dataclass(frozen=True, slots=True)
class Store:
  """RV32 scalar word store descriptor (`index`, `value`) into an L1 tile."""
  index: Val; value: Val

@dataclass(frozen=True, slots=True, eq=False)
class RemoteRead:
  """NoC pull descriptor for reading published shared L1 from a peer worker."""
  peer: Val
  peer_xy: tuple[Val, Val] | tuple[()] = ()

@dataclass(frozen=True, slots=True, eq=False)
class Barrier:
  """NoC group barrier descriptor (leader predicate, root target, rectangle, and peer count)."""
  leader: Val; target: Val; rect: Val; peers: Val

@dataclass(frozen=True, slots=True, eq=False)
class Route(Barrier):
  """Dynamic many-to-many L1 routing descriptor extending `Barrier` with target `peer`, `valid`, and inbox `capacity`."""
  peer: Val; valid: Val; capacity: int
  peer_xy: tuple[Val, Val] | tuple[()] = ()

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
  """Base FIFO channel endpoint descriptor connecting `sources` and `targets` with ring `depth`."""
  peer: Val; sources: tuple[int, ...]; targets: tuple[int, ...]; depth: int
  def buffers(self, o):
    """Return `(ring, item)` `MemRef`s for a `Push` or `Pop` channel op."""
    return (o.dst[0], o.src[0]) if isinstance(self, Push) else (o.src[0], o.dst[0])

class Push(Port):
  """Channel producer endpoint descriptor (`channel.push`)."""
  __slots__ = ()

class Pop(Port):
  """Channel consumer endpoint descriptor (`channel.pop`)."""
  __slots__ = ()

@dataclass(frozen=True, slots=True, eq=False)
class Op:
  """Single worker IR instruction (`DMA`, `COMM`, `SCALAR`, `UNPACK`, `FPU`, `SFPU`, `PACK`, `RANGE`, `IF`, `ELSE`, `END`, `SYNC`)."""
  id: int; kind: str; src: tuple[MemRef, ...] = (); dst: tuple[MemRef, ...] = ()
  arg: Any = None
  role: int | None = None; origin: str = ""; scope: tuple[int, ...] = ()
  @property
  def dma(self) -> bool:
    """Whether this op performs a DRAM-to-L1 or L1-to-DRAM DMA transfer."""
    return self.kind == "DMA" and any(x.space == "DRAM" for x in self.src + self.dst)
  def __repr__(self) -> str:
    lhs, args, arg = ", ".join(map(str, self.dst)), ", ".join(map(str, self.src)), ("" if self.arg is None else f" {self.arg}")
    if isinstance(self.arg, Region):
      arg = ""
      if self.kind == "RANGE": args, lhs = ", ".join(filter(None, (str(self.arg.bound), args))), ", ".join(filter(None, (str(self.arg.index), lhs)))
      elif self.kind == "IF": args = ", ".join(filter(None, (str(self.arg.bound), args)))
      else: args = ", ".join(filter(None, (f"#{self.arg.opener}", args)))
    return f"{self.id:3} {'  ' * len(self.scope)}{lhs + ' = ' if lhs else ''}{self.kind}({args}){arg}"

class ProgramIndex:
  """Precomputed lookup tables over an op sequence (ids, positions, region bounds, loops, branches, and value users)."""
  __slots__ = ("ops", "by_id", "pos", "ends", "end_ops", "loops", "branches", "users")
  def __init__(self, ops: tuple[Op, ...] | list[Op]):
    self.ops, self.by_id, self.pos, self.ends, self.end_ops, self.loops, self.branches, self.users = ops, {}, {}, {}, {}, {}, set(), defaultdict(list)
    for i, o in enumerate(ops):
      self.by_id[o.id], self.pos[o.id] = o, i
      if o.kind == "END": self.ends[o.arg.opener], self.end_ops[o.arg.opener] = i, o
      elif o.kind == "RANGE": self.loops[o.id] = o.arg
      elif o.kind == "IF": self.branches.add(o.id)
      for x in o.src: self.users[x.id].append(o)
  def trips(self, scope: tuple[int, ...]) -> int:
    """Return the product of maximum loop trip counts enclosing `scope`."""
    return prod(self.loops[k].bound.vmax for k in scope if k in self.loops)
  def region_participants(self) -> dict[int, set[int]]:
    """Map each region opener id to the set of processor roles executing inside that region."""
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
  credit_slots: dict | None = None; ctrl_end: int = 0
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
    if self.binary is not None and self.binary.l1_end <= limit: return self
    from . import TT_KERNEL_CACHE, cached_emit
    if self.trace is None: raise ValueError("replanning requires the original kernel trace")
    trace = replace(self.trace, l1_limit=limit)
    return cached_emit(trace) if TT_KERNEL_CACHE and not VIZ else trace.lower()

  def lower(self, to: str = "emit", *, _trace_ms: float | None = None, _runtime: bool = False) -> KernelProgram:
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
      if to == "emit" and DEBUG: _debug_print(p, runtime=_runtime)
      return p
    snaps, timings = [p], ({} if _trace_ms is None else {"trace": _trace_ms})
    for name, step in zip(stages[start + 1 : stop + 1], steps):
      t0 = time.perf_counter(); p = step(p); timings[name] = (time.perf_counter() - t0) * 1000.0; snaps.append(p)
    from tinybh.tools.viz import record_program
    record_program(snaps, timings)
    if to == "emit" and DEBUG: _debug_print(p, runtime=_runtime)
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

  def disasm(self, *, color: bool = True, fold_cfg: bool = True) -> str:
    """Format the emitted 5-RISC RV32 + Tensix disassembly (auto-lowering to `'emit'` if needed)."""
    from tinybh.tools.disasm import format_disasm
    p = self if self.binary is not None else self.lower(to="emit")
    assert p.binary is not None
    return format_disasm(p.binary.image, color=color, fold_cfg=fold_cfg)

  def __str__(self) -> str: return self.summary()

  def _fmt_op(self, o: Op, *, color: bool = False, show_role: bool = True) -> str | None:
    c = (lambda s, col: colored(s, col) if color and col else s)
    role_col = ("CYAN", "MAGENTA", "BLUE", "GREEN", "YELLOW")
    ind = "  " * len(o.scope)
    if o.kind == "SYNC":
      s = o.arg
      meta = [x for x in (f"sem{s.slot}" if s.via == "sem" else "L1 counter" if s.via else "", f"credits={s.credits}" if s.credits else "") if x]
      rsn = "" if s.reason == "dataflow" else f" {s.reason}"
      txt = f"{ROLES[s.src]} -> {ROLES[s.dst]}{rsn}" + (f" ({', '.join(meta)})" if meta else "")
      return f"      {c('SYNC  ', 'YELLOW')}  {ind}{c(txt, 'YELLOW')}" if show_role else f"  {ind}{c(f'SYNC {txt}', 'YELLOW')}"
    if o.kind == "RANGE":
      a = o.arg
      carry = f"  carry ({', '.join(f'{y}={x}' for x, y in zip(o.src, o.dst))})" if o.dst else ""
      test = f" while {a.test}" if a.test is not None else ""
      hdr = c(f"for {a.index} in {a.bound}{test}:", "MAGENTA")
      return f"  {c(f'{o.id:2}', 'BLACK')}  {c('LOOP  ', 'MAGENTA')}  {ind}{hdr}{carry}" if show_role else f"  {ind}{hdr}{carry}"
    if o.kind == "IF":
      hdr = c(f"if {o.arg.bound}:", "MAGENTA")
      return f"  {c(f'{o.id:2}', 'BLACK')}  {c('IF    ', 'MAGENTA')}  {ind}{hdr}" if show_role else f"  {ind}{hdr}"
    if o.kind == "ELSE":
      yld = f"  yield {', '.join(map(str, o.src))}" if o.src else ""
      return f"      {c('ELSE  ', 'MAGENTA')}  {ind}{c('else:', 'MAGENTA')}{yld}" if show_role else f"  {ind}{c('else:', 'MAGENTA')}{yld}"
    if o.kind == "END":
      if not (o.dst or o.src): return None
      rhs = f" ({', '.join(map(str, o.src))})" if o.src else ""
      lhs = f" -> {', '.join(map(str, o.dst))}" if o.dst else ""
      return f"      {c('END   ', 'BLACK')}  {ind}{c(f'end{rhs}{lhs}', 'BLACK')}" if show_role else f"  {ind}{c(f'end{rhs}{lhs}', 'BLACK')}"
    rtag = c(f"{ROLES[o.role]:6}", role_col[o.role]) if o.role is not None else "      "
    lhs = (", ".join(map(str, o.dst)) + " = ") if o.dst else ""
    args = ", ".join(map(str, o.src))
    arg = "" if o.arg is None else f" {o.arg}"
    if o.kind == "UNPACK":
      if arg.startswith(" unpack "): arg = arg[7:]
      if o.dst and o.dst[0].space in ("A", "B"): arg += f" -> Src{o.dst[0].space}"
      elif o.dst and o.dst[0].space == "Dst": arg += " -> Dst"
    elif o.kind == "PACK" and arg.startswith(" pack "): arg = arg[5:]
    if o.kind == "SFPU" and " SFPU instructions)" in arg: arg = arg.replace(" SFPU instructions)", " ops)")
    ring = ""
    if self.placement and o.dst and (slot := self.placement.get(o.dst[0].id)) is not None and ((o.dma and o.dst[0].space == "L1") or slot.depth > 1):
      ring = "  " + c(f"[{o.dst[0].space} depth={slot.depth}]", "BLACK")
    kind_col = "CYAN" if o.kind in ("DMA", "COMM") else "GREEN" if o.kind in ("FPU", "SFPU") else "BLUE" if o.kind == "UNPACK" else "YELLOW" if o.kind == "PACK" else None
    body = f"{lhs}{c(o.kind, kind_col)}({args}){c(arg, 'BLACK') if o.kind == 'DMA' else arg}{ring}"
    return f"  {c(f'{o.id:2}', 'BLACK')}  {rtag}  {ind}{body}" if show_role else f"  {ind}{body}"

  def summary(self, *, color: bool = True) -> str:
    """Format a compact summary of ops (or 5 per-RISC streams at `'streams'`, with inline ring depths, syncs, and loop notes)."""
    c = (lambda s, col: colored(s, col) if color and col else s)
    role_col = ("CYAN", "MAGENTA", "BLUE", "GREEN", "YELLOW")
    lines = [f"{c(self.name, 'WHITE')} ({self.cores}c, {self.stage})"]
    if self.stage == "streams" and self.streams is not None:
      for r, stream in enumerate(self.streams):
        lines.append(f"{c(f'[{ROLES[r]}]', role_col[r])} {c(f'({len(stream)} ops)', 'BLACK')}")
        if not stream:
          lines.append(c("  (idle)", "BLACK"))
        else:
          for o in stream:
            if (line := self._fmt_op(o, color=color, show_role=False)) is not None: lines.append(line)
      return "\n".join(lines)
    for o in self.ops:
      if (line := self._fmt_op(o, color=color, show_role=True)) is not None: lines.append(line)
    if self.lowering_notes:
      for n in self.lowering_notes: lines.append(c(f"  note: {n}", "YELLOW"))
    if self.notes:
      for o in self.ops:
        if o.kind != "RANGE": continue
        parts = [(ROLES[role], "; ".join(notes[o.id])) for role, notes in enumerate(self.notes) if o.id in notes]
        if parts:
          bound = o.arg.bound if o.arg.test is None else f"<= {o.arg.bound} while {o.arg.test}"
          lines.append(c(f"  loop #{o.id} ({bound}):", "BLACK"))
          for rname, txt in parts: lines.append(c(f"    {rname:6}  {txt}", "BLACK"))
    if self.binary and not color:
      lines.append(f"{len(self.binary.image)} B image, {self.binary.ctrl} B control, L1 through {self.binary.l1_end:#x}")
    return "\n".join(lines)


def _used_specials(p: KernelProgram) -> set[str]:
  found: set[str] = set()
  seen: set[int] = set()
  def walk(v: Any):
    if not isinstance(v, Val) or id(v) in seen: return
    seen.add(id(v))
    if v.op == "special" and isinstance(v.arg, str): found.add(v.arg)
    for s in v.src: walk(s)
  for o in (p.trace or p).ops:
    for r in (*o.src, *o.dst): walk(r.offset)
    a = o.arg
    if isinstance(a, Val): walk(a)
    elif isinstance(a, Region):
      walk(a.bound); walk(a.test)
      for s in a.scalars: walk(s)
    elif hasattr(a, "__dataclass_fields__"):
      for f in a.__dataclass_fields__:
        fv = getattr(a, f)
        if isinstance(fv, Val): walk(fv)
        elif isinstance(fv, tuple):
          for x in fv: walk(x)
  return found


def dispatch_label(name: str, cores: int, p: KernelProgram | None = None) -> str:
  """Format kernel name with dispatch suffix (`name_1`, `name_140`, or `name_14x10` for 2D `core.x`/`core.y` kernels)."""
  if cores <= 0: return name
  if p is not None and cores > 1 and {"x", "y"} <= _used_specials(p):
    rows = min(cores, p.grid.rows)
    cols = (cores + rows - 1) // rows
    return f"{name}_{cols}x{rows}"
  return f"{name}_{cores}"


def format_precision(p: KernelProgram) -> str:
  """Format a colorized precision tag (`precision: 0.00b` / `precision: 16.00b off`) for `DEBUG` output."""
  prec = p.precision()
  if prec.hazards:
    return colored(f"precision: {prec.bits_off:.2f}b off ({len(prec.hazards)} hazard)", "RED")
  if prec.bits_off > 0:
    return colored(f"precision: {prec.bits_off:.2f}b off", "YELLOW")
  return colored(f"precision: {prec.bits_off:.2f}b", "GREEN")


def _format_header(p: KernelProgram) -> str:
  lbl = dispatch_label(p.name, p.cores, p)
  return f"{colored(f'{lbl:<22}', 'WHITE')}  {format_precision(p)}"


def _debug_print(p: KernelProgram, *, runtime: bool = False):
  lvl = int(DEBUG.value)
  b = p.binary
  if b is None: return
  if lvl == 1:
    if not runtime: print(_format_header(p))
    return
  print(_format_header(p))
  if lvl == 2: print("\n".join(p.summary(color=True).splitlines()[1:]))
  if lvl >= 3:
    from tinybh.tools.disasm import format_disasm
    print(format_disasm(b.image, color=True, fold_cfg=lvl < 4))
