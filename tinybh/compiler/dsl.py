"""Frontend kernel DSL: author movement in program order and math as lazy expressions over local tiles."""
from __future__ import annotations

import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass, replace
from itertools import count
from math import prod
from typing import Any, Callable, Iterator, Mapping, Self, TYPE_CHECKING, cast

from tinygrad.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import DEBUG, VIZ, round_up
from tinybh.runtime.abi import L1_END, RECT_ALL, Program
from tinybh.runtime.buffer import ROW_MAJOR, TILED, Buffer, Layout, _shape_dtype, split_shape
from tinybh.runtime.card import Workers, get_card
from tinybh.runtime.graph import Param, Queue, _capture, _var_info
from tinybh.runtime.grid import Grid, launch_config
from . import TT_KERNEL_CACHE, cached_emit, sfpu, specialization
from .ir import KernelProgram, MemRef, Multicast, Val, has_state, load_refs, node, param, state as register, val

if TYPE_CHECKING:
  from tinybh.verify.precision import KernelReport

rows, cols = "rows", "cols"
MATH_APPROX = ("recip", "exp", "exp2", "rsqrt", "sigmoid", "silu", "tanh", "gelu")
MATH_EXACT = ("log2", "sqrt")

def _physical(x, y): return ((y + 2) << 6) + x + (x < 7).where(1, 3)
def _core_only(v: Val) -> bool: return all(x.op in ("const", "special") or (x.op != "load_l1" and bool(x.src)) for x in v.walk())
def _core_envs(t):
  for cid in range(t.cores):
    cx, cy = divmod(cid, t.grid.rows)
    yield cx, cy, {("special", "id"): cid, ("special", "x"): cx, ("special", "y"): cy}
def _check_coord(t, tx: int, ty: int, label: str):
  if not (0 <= tx < t.grid.cols and 0 <= ty < t.grid.rows and tx * t.grid.rows + ty < t.cores):
    raise ValueError(f"{label} ({tx}, {ty}) outside active grid")

@dataclass(frozen=True, slots=True)
class CoreGroup:
  """Workers one multicast or barrier reaches: all of them, or a rectangle with a root."""
  root: tuple[Val, Val]; noc: int; bounds: tuple; count: int = 0
  @property
  def size(self) -> Val | int: return self.bounds[2] * self.bounds[3] if self.bounds else self.count
  def with_root(self, root: tuple[Val | int, Val | int], noc: int | None = None) -> CoreGroup:
    return CoreGroup((val(root[0]), val(root[1])), self.noc if noc is None else noc, self.bounds, self.count)
  def route(self, t) -> Multicast:
    if type(self.noc) is not int or self.noc not in (0, 1): raise ValueError("expected NoC 0 or 1")
    rx, ry = self.root
    if not all(map(_core_only, (*self.root, *self.bounds))): raise ValueError("multicast topology must be fixed per worker")
    if self.bounds:
      x, y, w, h = self.bounds
      if w.vmin < 1 or h.vmin < 1 or x.vmin < 0 or y.vmin < 0: raise ValueError("invalid multicast rectangle")
      for _, _, env in _core_envs(t):
        left, top, width, height, cx, cy = (v.evaluate(env) for v in (*self.bounds, rx, ry))
        if not (left <= cx < left + width and top <= cy < top + height): raise ValueError("multicast root outside rectangle")
        _check_coord(t, left + width - 1, top + height - 1, "multicast rectangle")
      route, peers = _physical(x, y) | (_physical(x + w - 1, y + h - 1) << 12), w * h - 1
    else:
      for _, _, env in _core_envs(t): _check_coord(t, rx.evaluate(env), ry.evaluate(env), "multicast root")
      route, peers = val(RECT_ALL), val(t.cores - 1)
    niu = self.noc << 24
    return Multicast((t.core.x == rx) & (t.core.y == ry), _physical(rx, ry) | niu, route | niu, peers, self.noc, (rx, ry))

def rect(x, y, w, h, *, root=None, noc: int = 0) -> CoreGroup:
  rx, ry = (x, y) if root is None else root
  return CoreGroup((val(rx), val(ry)), noc, tuple(map(val, (x, y, w, h))))

@dataclass(frozen=True, slots=True)
class Core:
  """Per-worker coordinate and topology handle (`g.core`) inside a kernel `Graph`."""
  count: int; grid: Grid
  @property
  def id(self) -> Val: return node("special", (), "id", 0, self.count - 1)
  @property
  def x(self) -> Val: return node("special", (), "x", 0, (self.count - 1) // self.grid.rows)
  @property
  def y(self) -> Val: return node("special", (), "y", 0, min(self.grid.rows, self.count) - 1)
  @property
  def all(self) -> CoreGroup: return CoreGroup((val(0), val(0)), 1, (), self.count)
  @property
  def row(self) -> CoreGroup:
    full, tail = divmod(self.count, self.grid.rows)
    return rect(0, self.y, full + (self.y < tail) if tail else full, 1)
  @property
  def col(self) -> CoreGroup:
    full, tail = divmod(self.count, self.grid.rows)
    return rect(self.x, 0, 1, (self.x < full).where(self.grid.rows, tail) if tail else self.grid.rows, noc=1)

def _allocation(shape, dtype, layout=None) -> Buffer:
  if isinstance(shape, MemRef): shape = shape.buffer()
  if isinstance(shape, Buffer):
    if layout is not None and layout is not shape.layout: return Buffer(shape.shape, dtype or shape.dtype, space=shape.space, layout=layout)
    return shape if dtype is None or dtype is shape.dtype else shape.replace(dtype=dtype)
  return Buffer(shape, dtype or dtypes.f32, layout=TILED if layout is None else layout)

def _buf_geom(s: Buffer) -> tuple[tuple[int, ...], int, tuple[int, int] | None]:
  if s.layout is ROW_MAJOR: return split_shape(s.shape)
  assert s.face is not None
  return s.tiles, s.face[0], s.block

def _origin() -> str:
  f = sys._getframe(2)
  while f and f.f_globals.get("__package__") == __package__: f = f.f_back
  return f"{f.f_code.co_filename}:{f.f_lineno}" if f else ""

@dataclass(frozen=True, eq=False, slots=True)
class Expr:
  op: str; src: tuple; dst: Tile | None; opts: dict; origin: str; seq: int = 0

@dataclass(eq=False, slots=True)
class Loop:
  index: Val; bound: Val; body: list[Expr | Loop | Branch]; initial: tuple[Tile | Val, ...]; arguments: tuple[Tile | Val, ...]
  origin: str; scope: int; backedge: tuple[Tile | Val, ...] = (); results: tuple[Tile | Val, ...] = ()
  test: Val | None = None; shard: tuple[int, ...] | None = None

@dataclass(eq=False, slots=True)
class Branch:
  pred: Val; taken: list[Expr | Loop | Branch]; scopes: list[int]; other: list[Expr | Loop | Branch] | None = None

_REF_ATTRS = frozenset(("id", "space", "tiles", "dtype", "shape", "rows", "face", "faces", "nbytes",
                        "valid", "row_major", "offset", "pitch", "row_pitch", "block", "signature"))

class _LaneOps:
  @staticmethod
  def _select(p: Any, x: Any, y: Any) -> Any: return _select(p, x, y)

for _m in ("__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__", "__rtruediv__",
           "__and__", "__rand__", "__or__", "__ror__", "__xor__", "__rxor__", "__lt__", "__le__", "__gt__", "__ge__",
           "__eq__", "__ne__", "__lshift__", "__rshift__", "where", "maximum", "minimum", "cast", "bitcast", "trunc",
           "stoch_round", "__neg__", "__invert__", "__abs__"):
  setattr(_LaneOps, _m, lambda self, *a, _m=_m, **kw: _lane(_m, self, *a, **kw))

@dataclass(frozen=True, eq=False, repr=False)
class Tile(_LaneOps):
  """Unified tile handle across DRAM, L1, and lazy Math/Free values (discriminated by `self.space`)."""
  g: Graph | None; ref: MemRef; transpose: bool = False
  op: str = ""; src: tuple = (); opts: tuple = ()

  def __getattr__(self, name: str) -> Any:
    if name in _REF_ATTRS: return getattr(self.ref, name)
    raise AttributeError(name)
  def __repr__(self) -> str: return f"{self.space}<{self.dtype.name}>{self.shape}"
  def __bool__(self) -> bool: raise TypeError("use g.when(pred) or pred.where(a, b) with symbolic values")
  def __radd__(self, x: Any) -> Tile: return self if type(x) is int and x == 0 else self + x  # type: ignore[return-value]

  def __getitem__(self, key: Any) -> Self:
    if key is Ellipsis: return self
    assert (g := self.g) is not None
    return replace(self, ref=g._index(self.ref, key))

  def __setitem__(self, key: Any, x: Any) -> None:
    assert (g := self.g) is not None
    dst, x = self[key], g._bind(x)
    if dst.space == "L1":
      if self.id in g._shared and x.space == "L1" and x.dtype is dst.dtype and x.row_major == dst.row_major and not x.transpose:
        x.l1_copy(to=dst)
      else: x.pack(to=dst)
    elif dst.space == "DRAM": dst.write(x)
    else: raise TypeError("math values are immutable")

  def view(self, *shape: int) -> Self:
    if self.pitch != 1 or self.row_pitch: raise ValueError("view needs contiguous storage")
    tiles, r, block = _buf_geom(self.ref.buffer().view(*shape))
    if self.space in ("Math", "Free") and self.rows != r: raise ValueError("a math view must preserve face height")
    if self.rows % r and (self.offset.op != "const" or self.offset.arg * self.rows % r): raise ValueError("view changes the alignment of a slice")
    return replace(self, ref=replace(self.ref, tiles=tiles, rows=r, block=block, offset=self.offset if self.rows == r else self.offset * self.rows // r))

  # Memory movement (DRAM / L1)
  def mcast(self, **kw: Any) -> Tile:
    assert self.g is not None and self.space in ("L1", "DRAM")
    return self.g._move("multicast", self, **kw)

  def read(self, *, depth: int | None = None) -> Tile:
    if self.space != "DRAM": raise AttributeError("read")
    assert self.g is not None
    return self.g._move("read", self, depth=depth)

  def write(self, x: Any, *, depth: int | None = None) -> None:
    if self.space != "DRAM": raise AttributeError("write")
    assert self.g is not None
    x = self.g._bind(x)
    if x.space != "L1" or x.transpose or x.dtype is not self.dtype or x.row_major != self.row_major:
      x = x.pack(self.dtype, layout=ROW_MAJOR if self.row_major else TILED, depth=depth)
    elif depth is not None:
      raise ValueError("write(depth=...) applies only when packing into a fresh L1 output ring; set depth= on read()/pack() directly")
    self.g._emit("write", (x, self))

  @property
  def T(self) -> Tile:
    if self.space != "L1": raise AttributeError("T")
    return replace(self, transpose=not self.transpose)

  def l1_copy(self, *, to: Tile | None = None, depth: int | None = None) -> Tile:
    if self.space != "L1": raise AttributeError("l1_copy")
    assert self.g is not None
    if to is None: return self.g._move("l1_copy", self, depth=depth)
    if not isinstance(to, Tile) or to.space != "L1" or self.transpose or to.transpose: raise TypeError("l1_copy expects L1 buffers")
    if depth is not None: raise ValueError("depth applies only to fresh copies")
    self.g._emit("l1_copy", (self,), to=to)
    return to

  def _word(self, index: Val | int) -> Val:
    assert self.g is not None and self.space == "L1"
    if self.dtype not in (dtypes.i32, dtypes.u32) or self.transpose or self.row_major or self.pitch != 1:
      raise TypeError("scalar expects a contiguous tiled i32/u32 L1 value")
    limit = self.faces * self.rows * 16
    idx = self.g._fit(val(index), limit - 1)
    if idx.vmin < 0 or idx.vmax >= limit: raise IndexError(f"scalar index [{idx.vmin}, {idx.vmax}] outside [0, {limit})")
    return idx

  def scalar(self, index: Val | int = 0) -> Val: return node("load_l1", (self._word(index),), self, -(1 << 31), (1 << 31) - 1)
  def store_l1(self, index: Val | int, value: Val | int) -> None:
    assert self.g is not None
    self.g._emit("store_l1", (self._word(index), val(value)), to=self)

  # Math / FPU / SFPU / Pack
  def sum(self, over: str | None = None) -> Tile: return _reduce("sum", self, over)
  def max(self, over: str | None = None) -> Tile: return _reduce("max", self, over)
  def log(self) -> Tile: return self.log2() * 0.6931471805599453
  def _pin(self) -> Tile: return _lane("pin", self)

  def bcast(self, *, row: int | None = None, col: int | None = None) -> Tile:
    if self.space == "DRAM": raise TypeError("read() DRAM tile before bcast()")
    return _math("bcast", (self,), self.shape if row is None else (*self.shape[:-2], max(self.shape[-2], 16), self.shape[-1]), _dtype(self), row=row, col=col)

  def matmul(self, other: Tile, *, T: bool = False, fidelity: int | None = None) -> Tile:
    if not isinstance(other, Tile) or self.space != "L1" or other.space != "L1" or self.transpose:
      raise TypeError("matmul multiplies L1 values: pack math operands first, and transpose only the right one")
    return _math("mma", (self, other), (*self.shape[:-2], *other.shape[:-2], self.shape[-2], other.shape[-1]), T=T ^ other.transpose, fidelity=fidelity)
  def __matmul__(self, other: Tile) -> Tile: return self.matmul(other)

  def _elementwise(self, name: str, other: Any, **opts: Any) -> Tile:
    def unwrap(v):
      if isinstance(v, Tile) and v.space == "L1": return v, 0
      if isinstance(v, Tile) and v.space == "Math" and v.g is not None and (nd := v.g.nodes.get(v.id)) is not None and nd.op == "bcast":
        s0, r, c = nd.src[0], nd.opts["row"], nd.opts["col"]
        if s0.space == "L1" and not s0.transpose and r in (None, 0) and c in (None, 0) and (r == 0 or c == 0):
          return s0, (2 if r == 0 else 0) | (1 if c == 0 else 0)
      raise TypeError(f"{name} takes L1 values: pack math operands first")
    (ls, l_bc), (rs, r_bc) = unwrap(self), unwrap(other)
    if l_bc and r_bc: raise ValueError(f"{name} can broadcast only one operand (SrcB)")
    if name == "elwsub":
      if l_bc or rs.transpose: raise ValueError("elwsub can only transpose the left one (a.T) and broadcast right (SrcB)")
      b_v, bc, a_v = rs, r_bc, ls
    else:
      if ls.transpose and rs.transpose: raise ValueError(f"{name} can transpose one operand")
      if (ls.transpose and l_bc) or (rs.transpose and r_bc): raise ValueError(f"{name} cannot transpose and broadcast the same operand")
      b_v, bc, a_v = (rs, r_bc, ls) if (r_bc or ls.transpose) else (ls, l_bc, rs)
    if a_v.transpose and a_v.rows != 16: raise ValueError(f"{name} transpose requires full 16-row faces")
    if bc == 0:
      if a_v.shape != b_v.shape: raise ValueError(f"{name} expects matching shapes")
    elif b_v.faces not in (1, a_v.faces) or (bc == 1 and b_v.rows != a_v.rows) or (bc in (2, 3) and b_v.rows not in (1, a_v.rows, 16)):
      raise ValueError(f"{name} broadcast shape mismatch")
    return _math(name, (b_v, a_v), a_v.shape, T=a_v.transpose, bcast=bc, **opts)

  def pack(self, dtype: DType | None = None, *, to: Tile | None = None, add: bool | Val | None = None,
           round: bool | None = None, relu: bool | float = False, mask: tuple[int, int] | None = None,
           fill: float = 0, layout: Layout | None = None, depth: int | None = None) -> Tile:
    if self.space == "DRAM": raise TypeError("read() DRAM tile before pack()")
    if (g := to.g if to is not None else self.g) is None:
      raise TypeError(f"{self!r} is in no graph yet: combine it with a graph value, or pack it to a buffer")
    x = g._bind(self)
    lay = (ROW_MAJOR if to is not None and to.row_major else TILED) if layout is None else layout
    if to is not None: out = to
    else:
      out_spec = ((x.rows, 16 * x.faces) if lay is ROW_MAJOR and len(x.tiles) == 1 and (x.block is None or x.block == (x.rows, 16))
                  else (*x.tiles[:-2], x.tiles[-2] * x.rows, x.tiles[-1] * 16) if mask is not None and x.valid is not None and len(x.tiles) >= 2
                  else (x.ref if x.valid is not None else x.shape))
      out = g._new("L1", out_spec, dtype or _dtype(x), layout=lay, depth=depth)
    return g._emit("pack", (x,), out, dtype=dtype, to=to, add=add, round=round, relu=relu, mask=mask, fill=fill, layout=layout, depth=depth)

  def dram(self, dtype: DType | None = None, *, round: bool | None = None, relu: bool | float = False,
           mask: tuple[int, int] | None = None, fill: float = 0, layout: Layout | None = None) -> Tile:
    if self.space == "DRAM": raise TypeError("tile is already in DRAM")
    if self.g is None: raise TypeError(f"{self!r} is in no graph yet: combine it with a graph value, or write it to a DRAM buffer")
    raw_l1 = (self.space == "L1" and not self.transpose and dtype in (None, self.dtype)
              and layout in (None, ROW_MAJOR if self.row_major else TILED) and round is None and relu is False and mask is None and fill == 0)
    src = self if raw_l1 else self.pack(dtype, round=round, relu=relu, mask=mask, fill=fill, layout=layout)
    out = self.g.dram(src)
    out.write(src)
    return out

for _m in (*MATH_APPROX, *MATH_EXACT): setattr(Tile, _m, lambda self, _m=_m, **kw: _lane(_m, self, **kw))
for _m in ("elwadd", "elwsub", "elwmul"): setattr(Tile, _m, lambda self, other, _m=_m, **kw: self._elementwise(_m, other, **kw))
for _m in ("send", "gather", "exchange", "remote_read"):
  setattr(Tile, _m, lambda self, *a, _m=_m, **kw: self.g._move(_m, self, **({**({"peer": a[0]} if _m == "remote_read" and a else {}), **kw})))

DRAM = L1 = Math = Tile

class Lane(_LaneOps, sfpu.LaneExpr):
  __slots__ = ("lane",)
  def __init__(self, lane): self.lane = lane
  @property
  def dtype(self): return self.lane.dtype
  def _as_lane(self): return self.lane
  def __repr__(self): return f"Lane({self.lane})"

def _is_math(x) -> bool: return isinstance(x, Tile) and x.space != "DRAM"
def _dtype(x): return dtypes.f32 if isinstance(x, Tile) and x.space == "L1" and x.dtype not in (dtypes.i32, dtypes.u32) else x.dtype

class Carry:
  def __init__(self, values: dict[str, Any], g: Graph): self._values, self._g, self._next = values, g, None
  def __getattr__(self, name: str) -> Any:
    if name in self._values: return self._values[name]
    raise AttributeError(name)
  @property
  def result(self) -> dict[str, Any]: return self._values
  def next(self, **updates: Any) -> None:
    if self._next is not None or updates.keys() != self._values.keys(): raise ValueError("carry.next must set each carried value exactly once")
    self._next = tuple(val(updates[k]) if isinstance(x, Val) else self._g._bind(updates[k]) for k, x in self._values.items())
    self._g._emit("next", self._next)

def _graph(xs):
  for x in xs:
    if isinstance(x, Tile) and x.g is not None: return x.g
    if isinstance(x, (tuple, list)) and (g := _graph(x)) is not None: return g
  return None

def _math(op, src, shape, dtype=dtypes.f32, **opts) -> Any:
  if (g := _graph(src)) is not None: return g._math(op, tuple(g._bind(x, lanes=op == "lane") for x in src), shape, dtype, **opts)
  s = _allocation(shape, dtype, TILED)
  assert s.face is not None
  return Tile(None, MemRef(-1, "Free", s.tiles, s.dtype, s.face[0], valid=s.valid, block=s.block), op=op, src=tuple(src), opts=tuple(opts.items()))

def _lane(name, *args, **kw):
  if any(isinstance(x, Tile) and x.space == "DRAM" for x in args): return NotImplemented
  heights = {x.rows for x in args if _is_math(x)}
  if 1 in heights and len(heights) == 2:
    args = tuple(_math("bcast", (x,), (*x.shape[:-2], max(heights), x.shape[-1]), _dtype(x), row=0, col=None)
                 if _is_math(x) and x.rows == 1 else x for x in args)
  inputs: list[Tile] = []
  lanes = tuple(x.lane if isinstance(x, Lane) else (inputs.append(x) or sfpu.LParam(len(inputs) - 1, _dtype(x))) if _is_math(x) else x for x in args)
  if name in MATH_APPROX + MATH_EXACT:
    if lanes[0].dtype is not dtypes.f32: raise TypeError("expected FP32 math")
    expr = name + ("_fast" if name in MATH_APPROX and kw.pop("fast", False) else "")
    if kw or len(lanes) != 1: raise TypeError(f"unexpected arguments to {name}")
  elif name == "pin": expr = None
  elif name in ("where", "maximum", "minimum") or name.startswith("sfpu."):
    expr = getattr(sfpu, name.removeprefix("sfpu."))(*lanes, **kw)
  else:
    if (expr := getattr(lanes[0], name)(*lanes[1:], **kw)) is NotImplemented: return NotImplemented
    if name == "stoch_round" and inputs: expr = expr.cast(dtypes.f32 if dtypes.is_float(expr.dtype) else dtypes.i32)
    if expr is lanes[0]: return args[0]
  like = max(inputs, key=lambda x: x.faces) if inputs else None
  mk = lambda e: Lane(e) if like is None else _math("lane", inputs, like.ref if like.valid else like.shape,
                                                   e.dtype if isinstance(e, sfpu.LaneExpr) else _dtype(inputs[0]), expr=e)
  if isinstance(expr, tuple): return tuple(map(mk, expr))
  return (Lane(expr) if isinstance(expr, sfpu.LaneExpr) else expr) if not inputs else mk(expr)

def _reduce(op, x, over):
  if x.space == "DRAM": raise TypeError("read() DRAM tile before reduction")
  shape = (1, 16) if over is None else ((*x.shape[:-2], *((x.shape[-2] // 16,) if x.shape[-2] > 16 else ()), 1, x.shape[-1]) if over == rows and x.rows != 1 else x.shape)
  return _math("reduce", (x,), shape, _dtype(x), kind=op, over=over)

def _select(p, x, y):
  if isinstance(x, (int, float)): x = full(y.shape, x)
  if isinstance(y, (int, float)): y = full(x.shape, y)
  if not _is_math(x) or not _is_math(y): raise TypeError("a scalar where selects math values or numbers")
  if x.shape != y.shape or _dtype(x) is not _dtype(y): raise ValueError("scalar where needs matching shapes and dtypes")
  return _math("select", (val(p), x, y), x.shape, _dtype(x))

def zeros(*shape: Any, dtype: DType | None = None) -> Tile:
  s, dt = _shape_dtype(shape, dtype)
  return _math("zero", (), s, dt or dtypes.f32)
def full(shape: tuple[int, ...] | int | Buffer | Tile, value: int | float | bool | Tile | Lane, dtype: DType = dtypes.f32) -> Tile:
  if type(value) not in (int, float, bool): return zeros(shape, dtype) + value
  return _math("lane", (), shape, dtype, expr=sfpu.LConst(float(value) if dtypes.is_float(dtype) else value, dtype))
def splat(v: Val | int, shape: tuple[int, ...] = (1, 16)) -> Tile: return _math("splat", (val(v),), shape, dtypes.i32)

def stack(*values: Tile) -> Tile:
  if not values or any(not _is_math(x) for x in values): raise TypeError("stack expects math values")
  x = values[0]
  if any(v.valid or v.shape != x.shape or v.rows != x.rows or _dtype(v) is not _dtype(x) for v in values):
    raise ValueError("stack needs matching unpadded values")
  return _math("stack", values, (len(values), *x.shape), _dtype(x))

def lane_row() -> Lane: return Lane(sfpu.lane_row())
def lane_col() -> Lane: return Lane(sfpu.lane_col())

_SFPU_INTRINSICS = ("arecip", "divp2", "exexp", "exman", "fold_rows", "lut6", "maximum", "minimum", "mul24", "ror8", "setexp", "transpose4", "where")

class Sfpu:
  def __dir__(self) -> list[str]: return list(_SFPU_INTRINSICS)
  def __getattr__(self, name: str) -> Callable[..., Any]:
    if name in _SFPU_INTRINSICS: return lambda *a, **kw: _lane(f"sfpu.{name}", *a, **kw)
    raise AttributeError(name)

sfpu_ops = Sfpu()

class Graph:
  """Build a concrete worker program. Inputs in declaration order form the launch ABI."""
  rect = staticmethod(rect)

  def __init__(self, name: str, *, grid: Grid | None = None, cores: int | Workers | None = None,
               bounds: Mapping[str, tuple[int, int]] | None = None):
    self.name, self.workers = name, cores
    self.grid, self.cores = launch_config(grid, cores)
    self.core = Core(self.cores, self.grid)
    self._ids, self._shared = count(), set()
    self.inputs, self.body, self.params, self._bounds = [], [], [], dict(bounds or {})
    self.nodes, self.scopes, self._cons, self._version = {}, {}, {}, Counter()
    self._depth, self._scope, self._fresh, self._seq = 0, 0, count(1), count()

  def _new(self, space: str, shape, dtype=None, layout=None, **kw) -> Tile:
    s = _allocation(shape.ref if isinstance(shape, Tile) else shape, dtype, layout)
    row_major, (tiles, r, block) = kw.pop("row_major", s.layout is ROW_MAJOR), _buf_geom(s)
    return Tile(self, MemRef(next(self._ids), space, tiles, s.dtype, r, block=block, valid=s.valid, row_major=row_major, **kw))

  def _input(self, spec, dtype=None) -> Tile:
    if self._depth: raise ValueError("declare inputs outside control flow")
    self.inputs.append(x := self._new("L1" if isinstance(spec, Buffer) and spec.space is AddrSpace.LOCAL else "DRAM", spec, dtype))
    return x

  def param(self, name: str, lo: int = -(1 << 31), hi: int = 1 << 31) -> Val:
    if self._depth: raise ValueError("declare params outside control flow")
    if not isinstance(name, str) or any(n == name for n, _, _ in self.params): raise ValueError(f"invalid or duplicate param {name!r}")
    if type(lo) is not int or type(hi) is not int or lo < -(1 << 31) or hi > 1 << 31: raise ValueError("param bounds must be RV32 integers")
    hi -= 1
    if (b := self._bounds.get(name)) is not None: lo, hi = max(lo, b[0]), min(hi, b[1])
    if lo > hi: raise ValueError(f"{name}: empty param bounds [{lo}, {hi}]")
    self.params.append((name, lo, hi))
    return param(len(self.params) - 1, name, lo, hi)

  def dram(self, *shape: Any, dtype: DType | None = None, layout: Layout | None = None) -> Tile:
    if self._depth: raise ValueError("declare outputs outside control flow")
    s, dt = _shape_dtype(shape, dtype)
    return self._emit("dram", (), self._new("DRAM", s, dt, layout=layout))

  def l1(self, *shape: Any, dtype: DType | None = None, shared: bool = False, layout: Layout | None = None) -> Tile:
    if shared and self._depth: raise ValueError("declare shared L1 outside control flow")
    s, dt = _shape_dtype(shape, dtype)
    x = self._emit("l1", (), self._new("L1", s, dt, layout=layout), shared=shared)
    if shared: self._shared.add(x.id)
    return x

  def barrier(self, group: CoreGroup | None = None) -> None: self._emit("barrier", (), group=group)
  def _dst(self, x): x = self._bind(x); return self._emit("dst", (x,), self._new("Math", x, _dtype(x), layout=TILED))

  def _emit(self, op, src, dst=None, **opts) -> Any:
    for x in (*src, dst, *opts.values()):
      if isinstance(x, Tile) and x.g is not self: raise ValueError("value belongs to another graph")
    if op in ("pack", "store_l1", "l1_copy") and (target := opts.get("to")) is not None: self._version[target.id] += 1
    self.body.append(Expr(op, src, dst, opts, _origin(), next(self._seq)))
    return dst

  def _move(self, op, x: Tile, **kw) -> Tile:
    if x.transpose: raise ValueError("transpose is a math operation")
    if op in ("send", "gather", "exchange", "remote_read") and x.space != "L1": raise AttributeError(op)
    return self._emit(op, (x,), self._new("L1", (kw["count"], *x.shape) if op == "gather" else x, x.dtype, layout=ROW_MAJOR if x.row_major else TILED), **kw)

  def _math(self, op, src, shape, dtype=dtypes.f32, **opts) -> Tile:
    for x in src:
      if isinstance(x, Tile) and x.g is not self: raise ValueError("value belongs to another graph")
    key = self._scope, op, self._key(src), self._key(opts), self._key(shape), dtype
    if (x := self._cons.get(key)) is None:
      x = self._cons[key] = self._new("Math", shape, dtype, layout=TILED)
      self.nodes[x.id], self.scopes[x.id] = Expr(op, src, x, opts, _origin(), next(self._seq)), self._scope
    return x

  def _key(self, x):
    if isinstance(x, Tile):
      r = x.ref
      return r.space, r.id, self._key(r.offset), r.tiles, r.rows, r.block, r.pitch, r.row_pitch, x.transpose, self._version[r.id]
    if isinstance(x, (tuple, list)): return type(x), tuple(map(self._key, x))
    if isinstance(x, dict): return tuple((k, self._key(v)) for k, v in x.items())
    if isinstance(x, Val): return Val, id(x), tuple(self._version[r.id] for r in load_refs(x))
    if isinstance(x, float): return float, x.hex()
    if x is None or isinstance(x, (int, str, DType)): return type(x), x
    if isinstance(x, sfpu.LaneExpr) and is_dataclass(x): return type(x), tuple(self._key(getattr(x, f.name)) for f in fields(x))
    return type(x), id(x)

  def _bind(self, x, lanes=True):
    if isinstance(x, Tile) and x.space == "Free": return self._math(x.op, tuple(self._bind(v, x.op == "lane") for v in x.src), x.shape, x.dtype, **dict(x.opts))
    if isinstance(x, Lane):
      if not lanes: raise TypeError(f"{x} takes its shape from the math it meets: combine it with a value first")
      return x.lane
    if isinstance(x, Tile) and x.g is not self: raise ValueError("value belongs to another graph")
    return x

  @staticmethod
  def _fit(x: Val, hi: int) -> Val:
    return x.clamp(0, hi) if (load_refs(x) or has_state(x)) and not (x.vmin >= 0 and x.vmax <= hi) else x

  def _index(self, x: MemRef, key) -> MemRef:
    if x.row_pitch: raise ValueError("consume a pitched DRAM view directly with read()")
    keys = key if isinstance(key, tuple) else (key,)
    if len(keys) > len(x.shape) - 2: raise IndexError("index the leading block dimensions, not elements inside a matrix")
    off, shape, strides = x.offset, [], []
    for i, n in enumerate(x.tiles):
      k = keys[i] if i < len(keys) else slice(None)
      if isinstance(k, slice):
        if k.step not in (None, 1): raise ValueError("expected contiguous slice")
        k, stop = 0 if k.start is None else k.start, n if k.stop is None else k.stop
        if (size_v := val(stop - k)).vmin != size_v.vmax or size_v.vmin <= 0: raise ValueError("expected fixed positive slice size")
        size = size_v.vmin; shape.append(size); strides.append(x.pitch * prod(x.tiles[i + 1:]))
      else: size = 1
      kv = self._fit(val(k), n - size)
      if kv.vmin < 0 or kv.vmax + size > n: raise IndexError(f"axis {i}: {kv} [{kv.vmin},{kv.vmax + size - 1}] outside [0,{n - 1}]")
      off += kv * (x.pitch * prod(x.tiles[i + 1:]))
    pitch = 1 if x.space == "DRAM" else next((s for n, s in reversed(list(zip(shape, strides))) if n > 1), 1)
    breaks = [i for i, n in enumerate(shape) if n > 1 and strides[i] != pitch * prod(shape[i + 1:])]
    if x.space == "DRAM" and breaks == [0] and pitch == 1 and not x.valid:
      return replace(x, tiles=tuple(shape), offset=off, row_pitch=strides[0])
    if breaks: raise ValueError("expected a uniform face stride")
    if pitch != 1 and (x.space != "L1" or x.row_major): raise ValueError("non-contiguous slice requires tiled L1")
    if x.valid and tuple(shape) != x.tiles: raise ValueError("cannot slice padded axes")
    return replace(x, tiles=tuple(shape), offset=off, pitch=pitch)

  @contextmanager
  def _block(self, body, scope):
    outer, self.body, (outer_scope, self._scope) = self.body, body, (self._scope, scope)
    self._depth += 1
    try: yield
    finally: self._depth -= 1; self.body, self._scope = outer, outer_scope

  def loop(self, n: Val | int, *, carry: dict[str, Any] | None = None,
           cond: Callable[..., Val | int] | Val | int | None = None, _shard: tuple[int, ...] | None = None) -> Iterator[Any]:
    if cond is not None:
      if type(n) is not int or n < 1: raise ValueError("max_trips must be a positive static integer")
      if not callable(cond) and not isinstance(cond, (int, Val)): raise TypeError("expected a scalar predicate")
    n = val(n)
    values = (carry or {}).values()
    if any(not (_is_math(x) or isinstance(x, (int, Val))) for x in values): raise ValueError("carry expects tiles or RV32 scalars")
    initial = tuple(self._bind(x) if _is_math(x) else val(x) for x in values)
    slot = lambda x, kind: register(kind, (object(), 0)) if isinstance(x, Val) else self._new("Math", x.shape, _dtype(x))
    args = tuple(slot(x, "state") for x in initial)
    loop = Loop(Val("iter", (), object(), 0, max(0, n.vmax - 1)), n, [], initial, args, _origin(), next(self._fresh), shard=_shard)
    self.body.append(loop)
    state = Carry(dict(zip(carry or {}, args)), self)
    with self._block(loop.body, loop.scope):
      if cond is not None:
        test = cond if not callable(cond) else cond(loop.index) if carry is None else cond(loop.index, state)
        if loop.body: raise ValueError("while predicate must be a scalar expression without effects")
        loop.test = val(test)
      yield loop.index if carry is None else (loop.index, state)
    if carry is not None:
      if state._next is None: raise ValueError("missing carry.next(...)")
      if any(not (isinstance(y, Val) if isinstance(x, Val) else _is_math(y)) for x, y in zip(args, state._next)):
        raise ValueError("invalid carry.next value")
      loop.backedge, loop.results = state._next, tuple(slot(x, "result") for x in args)
      state._values = dict(zip(carry, loop.results))

  def shard(self, *dims: int) -> Iterator[Any]:
    if not dims or any(type(n) is not int or n <= 0 for n in dims): raise ValueError("shard expects positive dimensions")
    q, r = divmod(prod(dims), self.cores)
    cid = self.core.id
    start = cid * q + (cid < r).where(cid, r) if r else cid * q
    for i in self.loop(q + (cid < r) if r else q, _shard=tuple(dims)):
      flat = node((f := start + i).op, f.src, f.arg, 0, prod(dims) - 1) if r else start + i
      yield flat if len(dims) == 1 else tuple(flat // prod(dims[j + 1:]) % n for j, n in enumerate(dims))

  @contextmanager
  def when(self, pred: Val | int) -> Iterator[None]:
    branch = Branch(val(pred), [], [next(self._fresh)])
    self.body.append(branch)
    with self._block(branch.taken, branch.scopes[0]): yield

  @contextmanager
  def otherwise(self) -> Iterator[None]:
    if not self.body or not isinstance(b := self.body[-1], Branch) or b.other is not None: raise ValueError("otherwise must follow when")
    b.other = []; b.scopes.append(next(self._fresh))
    with self._block(b.other, b.scopes[1]): yield

  def _build(self, *outputs):
    from .trace import lower_graph
    if any(not isinstance(x, Tile) or x.space not in ("L1", "DRAM") or x.g is not self for x in outputs):
      raise ValueError("return this graph's L1 or DRAM outputs")
    if self._depth: raise ValueError("unclosed region")
    mem_outputs = (outputs if outputs else
                   tuple(e.dst for e in self.body if isinstance(e, Expr) and e.op == "dram" and isinstance(e.dst, Tile)))
    return Kernel(None, self.workers, _trace=lower_graph(self, mem_outputs))

def _card(cores, buffers):
  card = cores.card if isinstance(cores, Workers) else None
  for b in buffers:
    if isinstance(b, Buffer) and b.mem is not None:
      if card is not None and card is not b.card: raise ValueError("kernel inputs and workers must share a device")
      card = b.card
  return card

_builds: dict[tuple, Kernel] = {}
def _layout(s): return s.replace(core_mask=None, mem=None).key if isinstance(s, Buffer) else s

class Kernel:
  """`@bh.kernel` definition or concrete built specialization (`trace is not None`)."""
  def __init__(self, fn: Callable[..., Any] | None, cores: int | Workers | None = None, *,
               _trace: KernelProgram | None = None, **options: Any):
    self.fn, self.cores, self.options, self.trace = fn, cores, options, _trace
    self.__name__ = _trace.name if _trace is not None else fn.__name__  # type: ignore[union-attr]
    self._cache: dict[tuple[str, int], KernelProgram] = {}
    if fn is not None:
      for k, v in options.items():
        try: hash(v)
        except TypeError: raise TypeError(f"{fn.__name__}: option {k}={v!r} is not hashable") from None
      self._key = fn, cores, tuple(sorted(options.items()))

  def specialize(self, **options: Any) -> Kernel: return Kernel(self.fn, self.cores, **(self.options | options))
  def compile(self, *args: Any, **kw: Any) -> Program: return self._emit(*args, **kw).binary  # type: ignore[return-value]
  def precision(self, *args: Any, **kw: Any) -> KernelReport: return self.lower(*args, to="select", **kw).precision()
  def cycles(self, *args: Any, params: dict[str, int] | None = None, **kw: Any) -> float: return self.lower(*args, to="place", **kw).cycles(params=params)
  def enqueue(self, graph: Queue, /, *args: Any, timed: bool = False, **scalars: Any) -> Any: return self._enqueue(graph, args, scalars, timed)

  def build(self, *inputs: Any, grid: Grid | None = None, **scalars: Any) -> Kernel:
    if self.trace is not None: return self
    bounds = tuple(sorted((k, v.bounds if isinstance(v, Param) else (vi[1], vi[2])) for k, v in scalars.items()
                          if (isinstance(v, Param) and v.bounds is not None) or ((vi := _var_info(v)) is not None and not isinstance(v, Param))))
    if grid is None and (card := _card(self.cores, inputs)) is not None: grid = card.grid
    grid, _ = launch_config(grid, self.cores)
    captured = specialization(self.fn) if getattr(self.fn, "__closure__", None) else ()
    key = (*self._key, grid, tuple(map(_layout, inputs)), bounds, captured)
    cache = TT_KERNEL_CACHE and captured is not None
    if (built := _builds.get(key) if cache else None) is None:
      g = Graph(self.__name__, grid=grid, cores=self.cores, bounds=dict(bounds))
      result = self.fn(g, *(None if s is None else g._input(s) for s in inputs), **self.options)  # type: ignore[misc]
      built = g._build(*(() if result is None else result if isinstance(result, tuple) else (result,)))
      if cache: _builds[key] = built
    return built

  def __call__(self, *args: Any, **scalars: Any) -> Any:
    if (graph := _capture.get()) is not None: return self._enqueue(graph, args, scalars, False)
    graph = Queue(); graph._eager = True
    result = self._enqueue(graph, args, scalars, False)
    graph.compile().run(wait=True)
    return result

  def _inputs(self, args: tuple[Any, ...]) -> list[Any]:
    assert (p := self.trace) is not None
    bufs = [b for b in args if b is not None]
    if len(bufs) != len(p.inputs): raise TypeError(f"{self.__name__}: expected {len(p.inputs)} input buffers, got {len(bufs)}")
    for x, b in zip(p.inputs, bufs):
      if not isinstance(b, Buffer): continue
      if b.replace(core_mask=None, mem=None).key != x.buffer().key: raise TypeError("graph input layout mismatch")
      if b.core_mask is not None and b.core_mask & ((1 << p.cores) - 1) != (1 << p.cores) - 1: raise ValueError("missing L1 workers")
    return bufs

  def _emit(self, *args: Any, grid: Grid | None = None, **scalars: Any) -> KernelProgram:
    return self.lower(*args, grid=grid, to="emit", _binary_only=True, **scalars)

  def lower(self, *args: Any, grid: Grid | None = None, to: str = "emit", _binary_only: bool = False, **scalars: Any) -> KernelProgram:
    if self.trace is None:
      built = self.build(*args, grid=grid, **scalars)
      return built.lower(*(args if all(s is None or isinstance(s, Buffer) for s in args) else ()), grid=grid, to=to, _binary_only=_binary_only, **scalars)
    p = self.trace
    if grid is not None and grid != p.grid: raise ValueError("grid differs from the built graph")
    if scalars.keys() - {n for n, _, _ in p.params}: raise TypeError(f"{self.__name__}: unknown launch scalars {sorted(scalars)}")
    if args:
      card = _card(self.cores, self._inputs(args))
      if card is not None and card.grid != p.grid: raise ValueError("grid does not match the selected device")
      p = replace(p, l1_limit=min(card.l1_limits[:p.cores]) if card is not None else L1_END)
    if not TT_KERNEL_CACHE or VIZ or DEBUG or to == "trace": return p.lower(to, _runtime=_binary_only)
    if _binary_only and (hit := self._cache.get(("emit", p.l1_limit))) is not None: return hit
    key = ("binary" if _binary_only else to, p.l1_limit)
    if key not in self._cache:
      self._cache[key] = cached_emit(p) if _binary_only else (cached_emit(p, p.lower(to)) if to == "emit" else p.lower(to))
    return self._cache[key]

  def _enqueue(self, graph: Queue, args: tuple[Any, ...], scalars: dict[str, Any], timed: bool) -> Any:
    if self.trace is None:
      offline = not graph._eager and (graph._offline or any(isinstance(b, Buffer) and b.mem is None for b in args))
      grid = graph.grid if offline else (_card(self.cores, args) or get_card()).grid
      return self.build(*args, grid=grid, **scalars)._enqueue(graph, args, scalars, timed)
    ins = self._inputs(args)
    if not graph._eager and (graph._offline or any(isinstance(b, Buffer) and b.mem is None for b in ins)):
      graph._offline = True
      p = self.lower(*args, grid=graph.grid, to=graph._stage, **scalars)
      upd, out = dict(p.updates), []
      for i, x in enumerate(p.outputs):
        if i in upd: out.append(ins[upd[i]])
        elif x.space == "L1":
          out.append(b := x.buffer().replace(cores=p.cores))
          graph.l1_floor -= round_up(max(64, b.nbytes), 64)
        else: out.append(x.buffer())
      graph._exec_offline(p, ins, out, timed=timed)
      return p.result(out)
    if any(not isinstance(b, Buffer) or b.mem is None for b in ins): raise TypeError("launch expects live input buffers")
    card = _card(self.cores, ins) or get_card()
    p = self._emit(*args, grid=card.grid, **scalars)
    values = []
    for name, lo, hi in p.params:
      if name not in scalars: raise TypeError(f"{self.__name__}: missing launch scalar {name!r}")
      if isinstance(v := scalars[name], Param):
        values.append(replace(v, bounds=(max(lo, v.bounds[0]), min(hi, v.bounds[1])) if v.bounds else (lo, hi)))
      elif (vi := _var_info(v)) is not None and vi[3] is None:
        values.append(Param(vi[0], "i", bounds=(max(lo, vi[1]), min(hi, vi[2]))))
      else:
        val_i = vi[3] if vi is not None else v
        if type(val_i) is not int or not lo <= val_i <= hi: raise ValueError(f"param {name}={val_i!r} outside [{lo}, {hi}]")
        values.append(val_i)
    upd = dict(p.updates)
    for arg_i in upd.values():
      if p.inputs[arg_i].space == "L1":
        m = ins[arg_i].mem
        for j, other in enumerate(ins):
          if j != arg_i and p.inputs[j].space == "L1" and other.mem is not None and m.addr < other.mem.addr + other.nbytes and other.mem.addr < m.addr + ins[arg_i].nbytes:
            raise ValueError("mutated L1 input cannot alias another L1 input")
    out = tuple(ins[upd[i]] if i in upd else (Buffer.l1(x.buffer(), device=card, cores=p.cores)
                if x.space == "L1" else Buffer.empty(x.buffer(), device=cast(Any, card))) for i, x in enumerate(p.outputs))
    reads, writes = [x.mem for x in ins], [m for x in out if (m := x.mem) is not None]
    assert p.binary is not None
    graph.exec(card, p.binary, reads + writes + values, reads=reads, writes=writes, timed=timed, _kernel=p, buf_reads=ins, buf_writes=out)
    return p.result(out)

BuiltKernel = Kernel

def kernel(fn: Callable[..., Any] | None = None, *, cores: int | Workers | None = None, **options: Any) -> Any:
  return (lambda f: Kernel(f, cores, **options)) if fn is None else Kernel(fn, cores, **options)
