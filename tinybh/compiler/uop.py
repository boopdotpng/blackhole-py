from __future__ import annotations

import operator
import time
from dataclasses import dataclass, field, replace
from math import prod
from weakref import WeakValueDictionary

from tinybh.autogen import tensix as tt
from tinybh.dtype import DType, dtypes
from tinybh.helpers import VIZ

BRISC, NCRISC, UNPACK, MATH, PACK = range(5)
ROLES = ("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2")
ALU = dict(
  add=operator.add,
  sub=operator.sub,
  mul=operator.mul,
  div=operator.floordiv,
  rem=operator.mod,
  slt=operator.lt,
  eq=operator.eq,
  ne=operator.ne,
  sll=operator.lshift,
  sra=operator.rshift,
  xor=operator.xor,
  select=lambda p, t, f: t if p else f,
  **{"and": operator.and_, "or": operator.or_},
)


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class Val:
  op: str
  src: tuple[Val, ...]
  arg: int | str | None
  vmin: int
  vmax: int
  dtype: DType = dtypes.i32

  __hash__ = None

  def __bool__(self):
    raise TypeError("symbolic condition: use on(), cond() or where()")

  def __add__(self, y):
    return alu("add", self, y)

  def __sub__(self, y):
    return alu("sub", self, y)

  def __rsub__(self, y):
    return alu("sub", y, self)

  def __mul__(self, y):
    return alu("mul", self, y)

  def __floordiv__(self, y):
    return alu("div", self, y)

  def __mod__(self, y):
    return alu("rem", self, y)

  def __lshift__(self, y):
    return alu("sll", self, y)

  def __rshift__(self, y):
    return alu("sra", self, y)

  def __and__(self, y):
    return alu("and", self, y)

  def __or__(self, y):
    return alu("or", self, y)

  def __xor__(self, y):
    return alu("xor", self, y)

  def __lt__(self, y):
    return alu("slt", self, y)

  def __gt__(self, y):
    return alu("slt", y, self)

  def __le__(self, y):
    return (self > y) ^ 1

  def __ge__(self, y):
    return (self < y) ^ 1

  def __eq__(self, y):
    return alu("eq", self, y)

  def __ne__(self, y):
    return alu("ne", self, y)

  __radd__, __rmul__, __rand__, __ror__, __rxor__ = __add__, __mul__, __and__, __or__, __xor__

  def clamp(self, lo, hi):
    if lo > hi:
      raise ValueError("empty clamp")
    if self.vmin >= lo and self.vmax <= hi:
      return self
    vmin, vmax = min(max(self.vmin, lo), hi), min(max(self.vmax, lo), hi)
    if vmin == vmax:
      return val(vmin)
    return node("clamp", (self, val(lo), val(hi)), None, vmin, vmax)

  def evaluate(self, env):
    if not self.src:
      return self.arg if self.op == "const" else env[self.op, self.arg]
    return int(ALU[self.op](*(s.evaluate(env) for s in self.src)))

  def __repr__(self):
    if self.op == "load_l1":
      return f"scalar({self.arg}, {self.src[0]})"
    if not self.src:
      if self.op == "param":
        return str(self.arg[1])
      return str(self.arg) if self.op != "index" else f"i{self.arg}"
    return f"{self.op}({', '.join(map(str, self.src))})"


def param(slot, name, lo=-(1 << 31), hi=(1 << 31) - 1):
  return node("param", (), (slot, name), lo, hi)


def _in_region(x, hi, trace):
  if trace is None or x.vmin < 0 or x.op == "const":
    return False
  if x.op == "add":
    base, i = x.src
    if i.op == "index" and i.arg in trace.scope:
      stop = trace.ops[i.arg].arg.bound
      if stop.op == "sub" and stop.src[1] is base and stop.src[0].vmax <= hi + 1:
        return True
    if i.op == "const":
      x, hi = base, hi - i.arg
  for k in trace.scope:
    if k < 0 or trace.ops[k].kind != "IF":
      continue
    pred = trace.ops[k].arg.bound
    if pred.op == "slt" and pred.src[0] is x and pred.src[1].vmax <= hi + 1:
      return True
    if pred.op == "eq" and pred.src[1].vmax == pred.src[1].vmin == 0:
      group = pred.src[0]
      # Workers are numbered in column order: core.x == core.id // rows.
      if group.op == "special" and group.arg == "x" and x.op == "special" and x.arg == "id":
        return trace.grid.rows <= hi + 1
      if group.op == "div" and group.src[0] is x and group.src[1].vmax <= hi + 1:
        return True
  return False


def has_param(v):
  return v.op in ("param", "load_l1") or any(has_param(s) for s in v.src)


def load_refs(v):
  if not isinstance(v, Val):
    return ()
  out = [v.arg] if v.op == "load_l1" else []
  for s in v.src:
    out.extend(load_refs(s))
  return tuple(out)


def op_load_refs(o):
  refs = []
  for x in (*o.src, *o.dst):
    refs.extend(load_refs(x.offset))
  arg = o.arg
  if isinstance(arg, Region):
    refs.extend(load_refs(arg.bound))
  elif isinstance(arg, Multicast):
    for f in (arg.leader, arg.target, arg.rect, arg.peers, *arg.root_xy):
      refs.extend(load_refs(f))
  elif isinstance(arg, Send):
    for f in (arg.peer, arg.from_peer, *arg.peer_xy, *arg.from_xy, arg.send_pred, arg.recv_pred):
      refs.extend(load_refs(f))
  elif isinstance(arg, Gather):
    for f in (arg.root, *arg.root_xy, arg.at, arg.pred, arg.is_root):
      refs.extend(load_refs(f))
  elif hasattr(arg, "accumulate") and isinstance(arg.accumulate, Val):
    refs.extend(load_refs(arg.accumulate))
  return tuple(refs)


ALU["clamp"] = lambda x, lo, hi: min(max(x, lo), hi)
# Symbolic equality builds an expression. Intern by operand identity, never by ==.
_nodes = WeakValueDictionary()


def node(op, src, arg, lo, hi):
  key = op, tuple(map(id, src)), id(arg) if op == "load_l1" else arg, lo, hi
  if (v := _nodes.get(key)) is None:
    v = _nodes[key] = Val(op, src, arg, lo, hi)
  return v


def val(x):
  if isinstance(x, Val):
    return x
  if not isinstance(x, int) or not -(1 << 31) <= x < 1 << 31:
    raise TypeError(f"expected signed RV32 integer, got {x!r}")
  return node("const", (), int(x), int(x), int(x))


def alu(op, *args):
  src = tuple(map(val, args))
  a, b = src[:2]
  if op == "select" and a.vmin == a.vmax:
    return b if a.vmin else src[2]
  if op == "slt" and (a.vmax < b.vmin or a.vmin >= b.vmax):
    return val(a.vmax < b.vmin)
  if op == "add" and a.op == "const" and not a.arg:
    return b
  if op == "sub" and a is b:
    return val(0)
  if op == "sub" and a.op == "add" and a.src[0] is b:
    return a.src[1]
  if all(x.op == "const" for x in src):
    return val(int(ALU[op](*(x.arg for x in src))))
  if op == "select":
    # Fold the common tail guard where((... & (base < n)), base, 0).
    # If base is a block offset, its last possible value is block aligned.
    cond, yes, no = src
    limit = yes.vmax
    while cond.op == "and":
      cond = cond.src[1]
    if cond.op == "slt" and cond.src[0] is yes:
      step = yes.src[1].arg if yes.op == "mul" and yes.src[1].op == "const" and yes.src[1].arg > 0 else 1
      limit = min(limit, (cond.src[1].vmax - 1) // step * step)
    lo, hi = min(yes.vmin, no.vmin), max(limit, no.vmax)
  elif op in ("slt", "eq", "ne"):
    lo, hi = 0, 1
  elif op in ("and", "or", "xor"):
    if min(a.vmin, b.vmin) < 0:
      lo, hi = -(1 << 31), (1 << 31) - 1
    else:
      lo, hi = 0, min(a.vmax, b.vmax) if op == "and" else (1 << max(a.vmax, b.vmax).bit_length()) - 1
  else:
    if op in ("div", "rem") and (b.vmin <= 0 or a.vmin < 0):
      raise ValueError("require nonnegative dividend and positive divisor")
    if op in ("sll", "sra") and not 0 <= b.vmin <= b.vmax < 32:
      raise ValueError("invalid shift")
    bounds = [ALU[op](x, y) for x in (a.vmin, a.vmax) for y in (b.vmin, b.vmax)]
    lo, hi = (0, min(a.vmax, b.vmax - 1)) if op == "rem" else (min(bounds), max(bounds))
  if lo < -(1 << 31) or hi >= 1 << 31:
    raise OverflowError(f"RV32 {op} may overflow")
  if lo == hi:
    return val(lo)
  if b.op == "const" and (op in ("add", "sub") and b.arg == 0 or op in ("mul", "div") and b.arg == 1):
    return a
  return node(op, src, None, lo, hi)


@dataclass(frozen=True, slots=True, eq=False)
class Multicast:
  leader: Val
  target: Val
  rect: Val
  peers: Val
  noc: int
  root_xy: tuple[Val, Val] = ()

  def __repr__(self):
    p = self.peers.arg if self.peers.op == "const" else f"{self.peers.vmin}..{self.peers.vmax}"
    return f"mcast(noc={self.noc}, peers={p})"


@dataclass(frozen=True, slots=True, eq=False)
class Send:
  peer: Val
  from_peer: Val
  peer_xy: tuple[Val, Val]
  from_xy: tuple[Val, Val]
  send_pred: Val
  recv_pred: Val

  def __repr__(self):
    return f"send(peer={self.peer_xy})"


@dataclass(frozen=True, slots=True, eq=False)
class Gather:
  root: Val
  root_xy: tuple[Val, Val]
  at: Val
  count: int
  pred: Val
  is_root: Val
  single_root: bool = True

  def __repr__(self):
    return f"gather(count={self.count}, at={self.at}, root={self.root_xy})"


@dataclass(frozen=True, slots=True, eq=False)
class MemRef:
  id: int
  space: str
  shape: tuple[int, ...]
  dtype: DType
  rows: int = 16
  offset: Val = field(default_factory=lambda: val(0))  # faces relative to the defining value
  valid: tuple[int, int] | None = None
  stages: int = 1
  owner: object = None
  scope: tuple[int, ...] = ()  # lexical scope of the definition, preserved by slicing
  pitch: int = 1  # distance in faces between consecutive tiles
  row_pitch: int = 0  # DRAM faces between contiguous rows of a 2D read
  row_major: bool = False  # packed horizontal strip in L1

  @property
  def tiles(self):
    return self.shape

  @property
  def face(self):
    return self.rows, 16

  @property
  def faces(self):
    return prod(self.shape)

  @property
  def stride(self):
    return 144 if self.dtype is dtypes.bfp4 else 272 if self.dtype is dtypes.bfp8 else self.rows * 16 * self.dtype.itemsize

  @property
  def nbytes(self):
    return self.faces * self.stride

  @property
  def signature(self):
    return self.space, self.shape, self.dtype, self.rows, self.valid

  def __repr__(self):
    return f"%{self.id}" + (f"[{self.offset}]" if self.offset is not val(0) else "")

  def __iter__(self):
    if not self.shape:
      raise TypeError("cannot iterate a single face")
    return (self[i] for i in range(self.shape[0]))

  def __getitem__(self, key):
    if self.row_pitch:
      raise ValueError("consume a pitched DRAM view directly with noc.read")
    if self.row_major:
      raise ValueError("cannot slice a row-major strip by face")
    keys = key if isinstance(key, tuple) else (key,)
    if len(keys) > len(self.shape):
      raise IndexError("too many tile indices")
    off, shape, strides = self.offset, [], []
    for i, n in enumerate(self.shape):
      x = keys[i] if i < len(keys) else slice(None)
      if isinstance(x, slice):
        if x.step not in (None, 1):
          raise ValueError("expected contiguous slice")
        x, stop = 0 if x.start is None else x.start, n if x.stop is None else x.stop
        size = val(stop - x)
        if size.vmin != size.vmax or size.vmin <= 0:
          raise ValueError("expected fixed positive slice size")
        size = size.vmin
        shape.append(size)
        strides.append(self.pitch * prod(self.shape[i + 1 :]))
      else:
        size = 1
      x = val(x)
      if x.vmin < 0 or x.vmax + size > n:
        from .dsl import _current

        if not _in_region(x, n - size, _current.get(None)):
          raise IndexError(f"axis {i}: {x} [{x.vmin},{x.vmax + size - 1}] outside [0,{n - 1}]")
      off += x * (self.pitch * prod(self.shape[i + 1 :]))
    pitch = 1 if self.space == "DRAM" else next((s for n, s in reversed(list(zip(shape, strides))) if n > 1), 1)
    breaks = [i for i, n in enumerate(shape) if n > 1 and strides[i] != pitch * prod(shape[i + 1 :])]
    if self.space == "DRAM" and breaks == [0] and pitch == 1 and not self.valid:
      return replace(self, shape=tuple(shape), offset=off, row_pitch=strides[0])
    if breaks:
      raise ValueError("expected a uniform face stride")
    if pitch != 1 and self.space != "L1":
      raise ValueError("non-contiguous slice requires L1")
    if self.valid and tuple(shape) != self.shape:
      raise ValueError("cannot slice padded axes")
    return replace(self, shape=tuple(shape), offset=off, pitch=pitch)

  def __setitem__(self, key, x):
    from .dsl import noc, pack

    target = self if key is Ellipsis else self[key]
    if self.space == "L1":
      pack(x, to=target)
    else:
      noc.write(x, to=target)

  # Equality builds a lane predicate. Key compiler tables by identity.
  __hash__ = None

  def __bool__(self):
    raise TypeError("symbolic tile: use where() for a lane predicate")

  def _apply(fn):
    def apply(self, *args):
      from .dsl import sfpu

      return sfpu.map(fn, self, *args)
    return apply

  __add__, __sub__, __mul__, __truediv__ = map(_apply, (operator.add, operator.sub, operator.mul, operator.truediv))
  __rmul__ = __mul__

  def __radd__(self, x):
    return self if type(x) is int and x == 0 else self + x

  __rsub__, __rtruediv__ = _apply(lambda a, b: b - a), _apply(lambda a, b: b / a)
  __neg__, __abs__ = _apply(operator.neg), _apply(abs)
  __lt__, __le__, __gt__, __ge__, __eq__, __ne__ = map(_apply, (operator.lt, operator.le, operator.gt, operator.ge, operator.eq, operator.ne))

  def cast(self, dtype):
    from .dsl import sfpu

    return self if dtype is self.dtype else sfpu.map(lambda x: x.cast(dtype), self)

  def bcast(self, mode, row=0):
    from .dsl import _broadcast

    return _broadcast(self, mode, row)

  @property
  def elem(self):
    from .dsl import _Elements

    return _Elements(self)


@dataclass(frozen=True, slots=True)
class Row:
  ref: MemRef
  off: int = 0

  def __add__(self, k: int):
    if not isinstance(k, int):
      return NotImplemented
    return Row(self.ref, self.off + k)

  def __sub__(self, k: int):
    if not isinstance(k, int):
      return NotImplemented
    return Row(self.ref, self.off - k)


@dataclass(frozen=True, slots=True)
class DstCoord:
  # Symbolic Dst coordinate derived from allocated row (z=row//16%4, w=row//64, face=row//16+off).

  ref: MemRef
  dim: str  # "z" | "w" | "face"
  off: int = 0


@dataclass(frozen=True, slots=True)
class Base:
  # Deferred L1/Dst base-address config write (static RMWCIB or dynamic SETDMAREG+WRCFG).

  field: object
  ref: MemRef


@dataclass(frozen=True, slots=True)
class TX:
  word: tt.Tensix
  field: tt.BitField
  operand: Row | DstCoord

  def bind(self, row_of):
    v = self.operand
    r = row_of(v.ref)
    if isinstance(v, Row):
      r += v.off
    else:
      r = r // 16 % 4 if v.dim == "z" else r // 64 if v.dim == "w" else r // 16 + v.off
    f = self.field
    bits = (self.word & ~(f.mask << f.lo)) | f.encode(r)
    return int.__new__(type(self.word), bits)


@dataclass(frozen=True, slots=True)
class Region:
  opener: int
  bound: Val
  index: Val | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Op:
  id: int
  kind: str
  src: tuple[MemRef, ...] = ()
  dst: tuple[MemRef, ...] = ()
  arg: object = None
  role: int | None = None
  origin: str = ""
  scope: tuple[int, ...] = ()

  def __repr__(self):
    lhs = ", ".join(map(str, self.dst))
    args = ", ".join(map(str, self.src))
    arg = "" if self.arg is None else f" {self.arg}"
    if isinstance(self.arg, Region):
      arg = ""
      if self.kind in ("RANGE", "IF"):
        args = ", ".join(filter(None, (str(self.arg.bound), args)))
        if self.kind == "RANGE":
          lhs = ", ".join(filter(None, (str(self.arg.index), lhs)))
      elif self.kind != "YIELD":
        args = f"#{self.arg.opener}"
    return f"{self.id:3} {'  ' * len(self.scope)}{lhs + ' = ' if lhs else ''}{self.kind}({args}){arg}"


@dataclass(frozen=True, slots=True)
class KernelProgram:
  name: str
  grid: object
  cores: int
  inputs: tuple[MemRef, ...]
  outputs: tuple[MemRef, ...]
  ops: tuple[Op, ...]
  stage: str = "trace"
  params: tuple[tuple[str, int, int], ...] = ()
  updates: tuple[tuple[int, int], ...] = ()
  placement: dict | None = None
  streams: tuple | None = None
  binary: object = None
  assembly: tuple | None = None

  def lower(self, to="emit", *, _trace_ms=None):
    from .emit import emit
    from .place import place
    from .select import select
    from .split import split

    stages = ("trace", "select", "place", "streams", "emit")
    start, stop = stages.index(self.stage), stages.index(to)
    if stop < start:
      raise ValueError("cannot undo lowering")
    p = self
    steps = (select, place, split, emit)[start:stop]
    if not VIZ:
      for step in steps:
        p = step(p)
      return p
    snaps, timings = [p], {}
    if _trace_ms is not None:
      timings["trace"] = _trace_ms
    for name, step in zip(stages[start + 1 : stop + 1], steps):
      t0 = time.perf_counter()
      p = step(p)
      timings[name] = (time.perf_counter() - t0) * 1000.0
      snaps.append(p)
    from tinybh.tools.viz import record_program

    record_program(snaps, timings)
    return p

  def summary(self):
    lines = [f"{self.name} ({self.cores} workers, {self.stage})", *map(str, self.ops)]
    if self.binary:
      lines.append(f"{len(self.binary.image)} B image, {self.binary.ctrl} B control, L1 through {self.binary.l1_end:#x}")
    return "\n".join(lines)
