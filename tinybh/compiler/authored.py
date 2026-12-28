"""Author movement in program order and math as expressions over local tiles.

A block orders effects: reads, writes, packs, collectives, regions and carry.next.
Math is a hash-consed DAG of pure nodes that belongs to the block it was written
in. Lowering emits, at each effect, the nodes it needs, so math nothing reaches is
never emitted. Expressions with free axes stay in the DAG until a reduction binds
them. Only _Lower creates register tokens, assigns trace ids and opens regions.
"""
from __future__ import annotations

import operator, sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from functools import reduce
from itertools import count
from math import prod
from typing import Any, Callable, Iterator, Mapping, Sequence, Self, TYPE_CHECKING, overload

from tinybh.runtime.abi import DST_F32_FACES, Program
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import DEBUG, VIZ, round_up
from tinybh.runtime import Queue, get_card
from tinybh.runtime.abi import L1_END
from tinybh.runtime.buffer import ROW_MAJOR, TILED, Buffer, Layout, split_shape
from tinybh.runtime.card import Workers
from tinybh.runtime.graph import Param, Variable, _capture
from tinybh.runtime.grid import Grid
from . import TT_KERNEL_CACHE, cached_emit, lower, sfpu, specialization
from .trace import Core, CoreGroup, Trace, rect, worker_rank
from .emit import launch_config
from .ir import (
  ALU, MATH, PACK, UNPACK, Gather, KernelProgram, Lanes, Matrix, MemRef, Multicast, Op, Pack, ProgramIndex, Region, Scalar, Send, Stack, Val, load_refs,
  node, BRISC, NCRISC, Barrier, Pop, Port, Push, RemoteRead, Shuffle, Store, has_state, opener_of, param, state as register, val,
)

if TYPE_CHECKING:
  from tinybh.precision import KernelReport

rows, cols = "rows", "cols"
MATH_APPROX = ("recip", "exp", "exp2", "rsqrt", "sigmoid", "silu", "tanh", "gelu")
MATH_EXACT = ("log2", "sqrt")


def _allocation(shape, dtype, layout=None) -> Buffer:
  if isinstance(shape, MemRef): shape = shape.buffer()
  if isinstance(shape, Buffer):
    if layout is not None and layout is not shape.layout:
      return Buffer(shape.shape, dtype or shape.dtype, shape.space, layout=layout)
    return shape if dtype is None or dtype is shape.dtype else shape.replace(dtype=dtype)
  return Buffer(shape, dtype or dtypes.f32, layout=TILED if layout is None else layout)


def _origin() -> str:
  f = sys._getframe(2)
  while f and f.f_globals.get("__package__") == __package__: f = f.f_back
  return f"{f.f_code.co_filename}:{f.f_lineno}" if f else ""


@dataclass(frozen=True)
class Span:
  """Block slice yielded by `g.blocks(n, size, ...)`; pass directly to buffer indexing (`x[blk]`)."""
  index: Val | int
  start: Val | int
  stop: Val | int
  length: int
  first: bool | Val
  last: bool | Val


@dataclass(frozen=True, eq=False)
class Expr:
  op: str
  src: tuple
  dst: Value | None
  opts: dict
  origin: str
  seq: int = 0  # program order, across effects and pure nodes


@dataclass(eq=False)
class Loop:
  index: Val
  bound: Val
  body: list[Expr | Loop | Branch]
  initial: tuple[MathOps | Val, ...]
  arguments: tuple[Math | Val, ...]
  origin: str
  scope: int
  backedge: tuple[MathOps | Val, ...] = ()
  results: tuple[Math | Val, ...] = ()
  test: Val | None = None


@dataclass(eq=False)
class Branch:
  pred: Val
  taken: list[Expr | Loop | Branch]
  scopes: list[int]
  other: list[Expr | Loop | Branch] | None = None


@dataclass(frozen=True)
class AuthoredProgram:
  name: str
  grid: Grid
  cores: int
  inputs: tuple[Memory, ...]
  outputs: tuple[Memory, ...]
  body: tuple[Expr | Loop | Branch, ...]
  nodes: dict[int, Expr]  # pure math by result id, each with the scope of the block that wrote it
  scopes: dict[int, int]
  params: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True, eq=False, repr=False)
class Value:
  """Base handle for traced DRAM, L1, and Dst math values inside a `Graph`."""
  g: Graph | None
  ref: MemRef
  transpose: bool = False

  @property
  def id(self) -> int: return self.ref.id  # noqa: A003
  @property
  def space(self) -> str: return self.ref.space
  @property
  def tiles(self) -> tuple[int, ...]: return self.ref.tiles
  @property
  def dtype(self) -> DType:
    """Element data type of this value."""
    return self.ref.dtype
  @property
  def shape(self) -> tuple[int, ...]:
    """Logical element shape `(..., H, W)` of this value."""
    return self.ref.shape
  @property
  def rows(self) -> int: return self.ref.rows
  @property
  def face(self) -> tuple[int, int]: return self.ref.face
  @property
  def faces(self) -> int: return self.ref.faces
  @property
  def nbytes(self) -> int: return self.ref.nbytes
  @property
  def valid(self) -> tuple[int, int] | None: return self.ref.valid
  @property
  def row_major(self) -> bool: return self.ref.row_major
  @property
  def offset(self) -> Val: return self.ref.offset
  @property
  def pitch(self) -> int: return self.ref.pitch
  @property
  def row_pitch(self) -> int: return self.ref.row_pitch
  @property
  def block(self) -> tuple[int, int] | None: return self.ref.block
  @property
  def signature(self) -> tuple[Any, ...]: return self.ref.signature

  def __repr__(self) -> str: return f"{type(self).__name__}<{self.dtype.name}>{self.shape}"

  def __getattr__(self, name: str) -> Any:
    if hasattr(MemRef, name): return getattr(self.ref, name)
    raise AttributeError(name)

  def __bool__(self) -> bool: raise TypeError("use g.when(pred) or pred.where(a, b) with symbolic values")

  def __getitem__(self, key: Any) -> Self:
    """Slice leading block dimensions using ints, slices, `Val`s, or `Span`s (never elements inside a face)."""
    if key is Ellipsis: return self
    return replace(self, ref=self.g._index(self.ref, key))

  def __iter__(self) -> Iterator[Self]:
    if len(self.shape) <= 2: raise TypeError("iteration requires a leading dimension")
    return (self[i] for i in range(self.shape[0]))

  def __setitem__(self, key: Any, x: Any) -> None:
    dst = self[key]
    x = _Accumulate(self.g._bind(x.value)) if isinstance(x, _Accumulate) else self.g._bind(x)
    if isinstance(x, _Accumulate):
      if dst.dtype is dtypes.f16:
        raise ValueError("FP16 Pack_L1_Acc can produce NaNs on Blackhole. Use explicit .pack(to=..., add=...) to opt in")
      x.value.pack(to=dst, add=self.g._accumulate(dst))
    elif isinstance(self, L1):
      if self.id in self.g._shared and isinstance(x, L1) and x.dtype is dst.dtype and x.row_major == dst.row_major and not x.transpose: x.l1_copy(to=dst)
      else: x.pack(to=dst)
    elif isinstance(self, DRAM):
      self.g._emit("write", (x.pack(dst.dtype, layout=ROW_MAJOR if dst.row_major else TILED)
                             if isinstance(x, Math) or x.transpose or x.dtype is not dst.dtype or x.row_major != dst.row_major else x, dst))
    else: raise TypeError("math values are immutable")

  def view(self, *shape: int) -> Self:
    """Zero-copy reshape of contiguous leading/face axes without moving bytes."""
    if self.pitch != 1 or self.row_pitch: raise ValueError("view needs contiguous storage")
    s = self.ref.buffer().view(*shape)
    tiles, rows, block = split_shape(s.shape) if s.layout is ROW_MAJOR else (s.tiles, s.face[0], s.block)
    if isinstance(self, Math) and self.rows != rows: raise ValueError("a math view must preserve face height")
    # Offsets are in faces. Keep the byte address when the face height changes.
    if self.rows % rows and (self.offset.op != "const" or self.offset.arg * self.rows % rows):
      raise ValueError("view changes the alignment of a slice")
    offset = self.offset if self.rows == rows else self.offset * self.rows // rows
    return replace(self, ref=replace(self.ref, tiles=tiles, rows=rows, block=block, offset=offset))


class Memory(Value):
  """A DRAM or L1 buffer handle inside a kernel graph."""
  def mcast(self, *, to: CoreGroup | None = None, root: tuple[Val | int, Val | int] | None = None,
            noc: int | None = None, depth: int | None = None) -> L1:
    """Multicast this block across `to=` (`g.core.all` by default, or `g.core.row`, `g.core.col`, `g.rect(...)`), optionally overriding `root=(x, y)` or `noc=0|1`."""
    return self.g._move("multicast", self, to=to, root=root, noc=noc, depth=depth)


class DRAM(Memory):
  """A DRAM buffer handle inside a kernel graph."""
  def read(self, *, depth: int | None = None) -> L1:
    """Stream this DRAM slice into worker L1 (BRISC DMA). `depth=None` auto-sizes the ring buffer (up to 8); `depth=1` disables ring buffering."""
    return self.g._move("read", self, depth=depth)


class _LaneOps:
  def __add__(self, x: Any) -> Math: return _lane("__add__", self, x)
  def __radd__(self, x: Any) -> Math: return _lane("__radd__", self, x)
  def __sub__(self, x: Any) -> Math: return _lane("__sub__", self, x)
  def __rsub__(self, x: Any) -> Math: return _lane("__rsub__", self, x)
  def __mul__(self, x: Any) -> Math: return _lane("__mul__", self, x)
  def __rmul__(self, x: Any) -> Math: return _lane("__rmul__", self, x)
  def __truediv__(self, x: Any) -> Math: return _lane("__truediv__", self, x)
  def __rtruediv__(self, x: Any) -> Math: return _lane("__rtruediv__", self, x)
  def __and__(self, x: Any) -> Any: return _Guard(x, self) if isinstance(x, Val) else _lane("__and__", self, x)
  def __rand__(self, x: Any) -> Any: return _Guard(x, self) if isinstance(x, Val) else _lane("__rand__", self, x)
  def __or__(self, x: Any) -> Math: return _lane("__or__", self, x)
  def __ror__(self, x: Any) -> Math: return _lane("__ror__", self, x)
  def __xor__(self, x: Any) -> Math: return _lane("__xor__", self, x)
  def __rxor__(self, x: Any) -> Math: return _lane("__rxor__", self, x)
  def __lt__(self, x: Any) -> Math: return _lane("__lt__", self, x)
  def __le__(self, x: Any) -> Math: return _lane("__le__", self, x)
  def __gt__(self, x: Any) -> Math: return _lane("__gt__", self, x)
  def __ge__(self, x: Any) -> Math: return _lane("__ge__", self, x)
  def __eq__(self, x: Any) -> Math: return _lane("__eq__", self, x)  # type: ignore[override]
  def __ne__(self, x: Any) -> Math: return _lane("__ne__", self, x)  # type: ignore[override]
  def __lshift__(self, x: Any) -> Math: return _lane("__lshift__", self, x)
  def __rshift__(self, x: Any) -> Math: return _lane("__rshift__", self, x)
  def __neg__(self) -> Math: return _lane("__neg__", self)
  def __invert__(self) -> Math: return _lane("__invert__", self)
  def __abs__(self) -> Math: return _lane("__abs__", self)

  def where(self, x: Any, y: Any) -> Math:
    """Elementwise select on this lane predicate: returns `x` where true, `y` where false."""
    return _lane("where", self, x, y)
  def maximum(self, other: Any) -> Math:
    """Elementwise maximum of `self` and `other` on the SFPU."""
    return _lane("maximum", self, other)
  def minimum(self, other: Any) -> Math:
    """Elementwise minimum of `self` and `other` on the SFPU."""
    return _lane("minimum", self, other)
  def cast(self, dtype: DType) -> Math:
    """Convert lane elements to `dtype` on the SFPU (e.g. `dtypes.f32`, `dtypes.i32`, `dtypes.bf16`)."""
    return _lane("cast", self, dtype)
  def bitcast(self, dtype: DType) -> Math:
    """Reinterpret the raw 32-bit lane bit pattern as `dtype` without numeric conversion."""
    return _lane("bitcast", self, dtype)
  def trunc(self) -> Math:
    """Round floating-point elements toward zero to integer values."""
    return _lane("trunc", self)
  def stoch_round(self, dtype: DType) -> Math:
    """Stochastically round FP32 lane values to `dtype` (`dtypes.bf16`, `dtypes.f16`, or `dtypes.fp8e4m3`)."""
    return _lane("stoch_round", self, dtype)


class MathOps(_LaneOps, Value):
  """Pure math, written as methods with tinygrad's names: (a + b).exp(), x.maximum(y), x.sum(over=bh.cols), x.cast(dtypes.i32),
  pred.where(a, b), a @ b. Nothing runs where it is written. An effect that needs it emits it."""
  def __radd__(self, x: Any) -> Math: return self if type(x) is int and x == 0 else self + x  # type: ignore[return-value]

  def sum(self, over: str | None = None) -> Math:
    """Reduce by sum: `over=bh.cols` (row sums), `over=bh.rows` (column sums), or `over=None` (scalar 1x16 total)."""
    return _reduce("sum", self, over)
  def max(self, over: str | None = None) -> Math:
    """Reduce by max: `over=bh.cols`, `over=bh.rows`, or `over=None` (1x16 total)."""
    return _reduce("max", self, over)

  def _shuffle(self, kind: str, *args: Any) -> Math:
    if self.valid: raise ValueError("shuffle expects unpadded faces")
    if kind in ("sort_step", "rotate_pairs") and _dtype(self) is not dtypes.f32: raise TypeError(f"{kind} expects floating-point data")
    return _math("shuffle", (self,), self.shape, _dtype(self), shuffle=Shuffle(kind, *args))

  def swap_adjacent(self) -> Math:
    """Swap adjacent column pairs `2k <-> 2k+1` within every face."""
    return self._shuffle("swap_adjacent")
  def shift_cols(self, by: int = 1) -> Math:
    """Shift right inside each face, filling with zero. Negative distances shift left."""
    return self._shuffle("shift_cols", by)
  def shift_rows(self, by: int = 1) -> Math:
    """Shift down inside each face, filling with zero. Negative distances shift up."""
    return self._shuffle("shift_rows", by)

  def rope(self, cos: MathOps, sin: MathOps) -> Math:
    """Interleaved rotary embedding. Repeat each cosine and sine on columns 2k and 2k+1."""
    return self * cos + self._shuffle("rotate_pairs") * sin

  def sort_step(self, distance: int, size: int = 16, *, descending: bool = False) -> Math:
    """One row-wise bitonic stage. Compare column j with j ^ distance, reversing direction every size columns."""
    return self._shuffle("sort_step", distance, size, descending)

  def sort(self, *, descending: bool = False) -> Math:
    """Sort each 16-column face row using ten bitonic compare-exchange stages."""
    return reduce(lambda x, sd: x.sort_step(sd[1], sd[0], descending=descending),
                  ((1 << s, 1 << d) for s in range(1, 5) for d in range(s - 1, -1, -1)), self)

  def bcast(self, *, row: int | None = None, col: int | None = None) -> Math:
    """Broadcast a row (`row=0..15`), column (`col=0..15`), or single element (`row=r, col=c`) across each face."""
    shape = self.shape if row is None else (*self.shape[:-2], max(self.shape[-2], 16), self.shape[-1])
    return _math("bcast", (self,), shape, _dtype(self), row=row, col=col)

  def to_src(self) -> Src:
    """Explicitly move this FP32 Dst value into SrcA/SrcB (via MOVD2A/MOVD2B, truncating FP32->TF32) for FPU ops without an L1 round-trip."""
    if _dtype(self) is not dtypes.f32: raise TypeError("to_src requires FP32 math")
    return Src(self)

  def matmul(self, other: L1 | Src, *, T: bool = False, fidelity: int | None = None) -> Math:  # noqa: N803
    """The FPU product self @ other of two L1 (or `.to_src()`) values, in Dst. T=True transposes other. `acc + a @ b` accumulates into acc."""
    b_dst, a_dst = isinstance(self, Src), isinstance(other, Src)
    lval, rval = (self.value if b_dst else self), (other.value if a_dst else other)
    if not isinstance(lval, (L1, MathOps) if b_dst else L1) or not isinstance(rval, (L1, MathOps) if a_dst else L1) or (not b_dst and lval.transpose):
      raise TypeError("matmul multiplies L1 values: pack math operands first, and transpose only the right one")
    rtrans = False if a_dst else (T ^ rval.transpose)
    if a_dst and T: raise ValueError("MOVD2A cannot transpose on load; transpose in L1 or use SFPU")
    # Explicit face axes remain indexable. Two matrix blocks instead give one matrix block.
    shape = (*lval.shape[:-2], *rval.shape[:-2], lval.shape[-2], rval.shape[-1])
    return _math("mma", (lval, rval), shape, T=rtrans, fidelity=fidelity, b_dst=b_dst, a_dst=a_dst)
  def __matmul__(self, other: L1 | Src) -> Math: return self.matmul(other)

  def _elementwise(self, name: str, other: Any, *, bcast: str | None = None, **opts: Any) -> Math:
    _BCAST = {None: 0, "none": 0, "col": 1, "row": 2, "scalar": 3}
    if bcast not in _BCAST: raise ValueError(f"unknown bcast {bcast!r}; expected None, 'row', 'col' or 'scalar'")
    def unwrap(v, bc):
      if isinstance(v, Src): return v.value, True, v.bcast or bc, False
      if isinstance(v, L1): return v, False, bc, v.transpose
      if isinstance(v, Math) and v.g is not None and (nd := v.g.nodes.get(v.id)) is not None and nd.op == "bcast":
        s0 = nd.src[0]
        r, c = nd.opts["row"], nd.opts["col"]
        if isinstance(s0, L1) and not s0.transpose and r in (None, 0) and c in (None, 0) and (r == 0 or c == 0):
          return s0, False, (2 if r == 0 else 0) | (1 if c == 0 else 0), False
      return None, False, 0, False
    ls, l_dst, l_bc, l_t = unwrap(self, 0)
    rs, r_dst, r_bc, r_t = unwrap(other, _BCAST[bcast])
    if ls is None or rs is None: raise TypeError(f"{name} takes L1 values: pack math operands first")
    if l_bc and r_bc: raise ValueError(f"{name} can broadcast only one operand (SrcB)")
    if name == "elwsub":
      if l_bc: raise ValueError("elwsub can only broadcast the right operand (SrcB)")
      b_v, b_dst, bc, a_v, a_dst, a_t = rs, r_dst, r_bc, ls, l_dst, l_t
      if r_t: raise ValueError("elwsub can transpose one operand, the left one: a.T.elwsub(b)")
    else:
      if l_t and r_t: raise ValueError(f"{name} can transpose one operand")
      # Put broadcast operand on SrcB (b_v) and transposed operand on SrcA (a_v); default self -> SrcB, other -> SrcA.
      if r_bc or l_t: b_v, b_dst, bc, a_v, a_dst, a_t = rs, r_dst, r_bc, ls, l_dst, l_t
      else: b_v, b_dst, bc, a_v, a_dst, a_t = ls, l_dst, l_bc, rs, r_dst, r_t
      if (l_t and l_bc) or (r_t and r_bc): raise ValueError(f"{name} cannot transpose and broadcast the same operand")
    if a_v.rows != 16: raise ValueError(f"{name} expects full 16-row faces on SrcA")
    if bc == 0:
      if a_v.shape != b_v.shape or b_v.rows != 16: raise ValueError(f"{name} expects matching full faces")
    else:
      if b_v.faces not in (1, a_v.faces): raise ValueError(f"{name} broadcast expects 1 face or matching face count")
      if bc == 1 and b_v.rows != 16: raise ValueError(f"{name} col broadcast expects 16-row SrcB")
      if bc in (2, 3) and b_v.rows not in (1, 16): raise ValueError(f"{name} row/scalar broadcast expects 1- or 16-row SrcB")
    return _math(name, (b_v, a_v), a_v.shape, T=a_t, bcast=bc, b_dst=b_dst, a_dst=a_dst, **opts)

  def elwadd(self, other: L1 | Src | Math, *, bcast: str | None = None) -> Math:
    """The FPU elementwise sum of two L1 (or `.to_src()`) values, in Dst. Supports `.T` on SrcA and `bcast='row'|'col'|'scalar'` or `.bcast(...)` on SrcB."""
    return self._elementwise("elwadd", other, bcast=bcast)

  def elwsub(self, other: L1 | Src | Math, *, bcast: str | None = None) -> Math:
    """The FPU elementwise difference self - other of two L1 (or `.to_src()`) values, in Dst. Only self may be transposed; other may broadcast on SrcB."""
    return self._elementwise("elwsub", other, bcast=bcast)

  def elwmul(self, other: L1 | Src | Math, *, fidelity: int | None = None, bcast: str | None = None) -> Math:
    """The FPU elementwise product of two L1 (or `.to_src()`) values, in Dst. Supports `.T` on SrcA, `bcast` on SrcB, fidelity phases, and `acc + a.elwmul(b)`."""
    return self._elementwise("elwmul", other, fidelity=fidelity, bcast=bcast)

  def pack(self, dtype: DType | None = None, *, to: L1 | None = None, add: bool | Val | None = None,
           round: bool | None = None, relu: bool | float = False, mask: tuple[int, int] | None = None,  # noqa: A002
           fill: float = 0, layout: Layout | None = None, depth: int = 1) -> L1:
    """Pack Dst math into L1 (`to=` reuses an L1 slot; `add=` enables Pack_L1_Acc; `relu=True` or positive float clamps to `[0, T]`; `mask=(h, w)` hardware-masks outside `[0..h) x [0..w)` with `fill=0` or `-inf`; `layout=bh.ROW_MAJOR` writes row-major)."""
    if (g := to.g if to is not None else self.g) is None:
      raise TypeError(f"{self!r} is in no graph yet: combine it with a graph value, or pack it to a buffer")
    x = g._bind(self)
    lay = (ROW_MAJOR if to is not None and to.row_major else TILED) if layout is None else layout
    if to is not None: out = to
    else:
      if lay is ROW_MAJOR and len(x.tiles) == 1 and (x.block is None or x.block == (x.rows, 16)):
        out_spec = (x.rows, 16 * x.faces)
      elif mask is not None and x.valid is not None:
        out_spec = (*x.tiles[:-2], x.tiles[-2] * x.rows, x.tiles[-1] * 16)
      else:
        out_spec = x.ref if x.valid is not None else x.shape
      out = g._new(L1, out_spec, dtype or _dtype(x), layout=lay, depth=depth)
    return g._emit("pack", (x,), out, dtype=dtype, to=to, add=add, round=round, relu=relu, mask=mask, fill=fill, layout=layout, depth=depth)

  def recip(self, *, fast: bool = False) -> Math:
    """Elementwise reciprocal `1 / x` on the SFPU (`fast=True` uses 1-step NR / load macro)."""
    return _lane("recip", self, fast=fast)
  def exp(self, *, fast: bool = False) -> Math:
    """Elementwise natural exponential `e^x` on the SFPU (`fast=True` uses degree-3 poly / load macro)."""
    return _lane("exp", self, fast=fast)
  def exp2(self, *, fast: bool = False) -> Math:
    """Elementwise base-2 exponential `2^x` on the SFPU (`fast=True` uses degree-3 poly / load macro)."""
    return _lane("exp2", self, fast=fast)
  def rsqrt(self, *, fast: bool = False) -> Math:
    """Elementwise reciprocal square root `1 / sqrt(x)` on the SFPU (`fast=True` uses 10-bit 1-step NR)."""
    return _lane("rsqrt", self, fast=fast)
  def sigmoid(self, *, fast: bool = False) -> Math:
    """Elementwise logistic sigmoid `1 / (1 + e^-x)` on the SFPU (`fast=True` uses 6-piece FP16 LUT)."""
    return _lane("sigmoid", self, fast=fast)
  def silu(self, *, fast: bool = False) -> Math:
    """Elementwise SiLU / Swish `x * sigmoid(x)` on the SFPU (`fast=True` uses 6-piece FP16 LUT)."""
    return _lane("silu", self, fast=fast)
  def tanh(self, *, fast: bool = False) -> Math:
    """Elementwise hyperbolic tangent `tanh(x)` on the SFPU (`fast=True` uses 6-piece FP16 LUT)."""
    return _lane("tanh", self, fast=fast)
  def gelu(self, *, fast: bool = False) -> Math:
    """Elementwise GELU activation on the SFPU (`fast=True` uses 6-piece FP16 LUT)."""
    return _lane("gelu", self, fast=fast)
  def log2(self) -> Math:
    """Elementwise base-2 logarithm `log2(x)` on the SFPU."""
    return _lane("log2", self)
  def sqrt(self) -> Math:
    """Elementwise square root `sqrt(x)` on the SFPU."""
    return _lane("sqrt", self)
  def log(self) -> Math:
    """Elementwise natural logarithm `ln(x)` on the SFPU."""
    return _lane("log", self)

  def _pin(self) -> Math: return _lane("pin", self)


class Math(MathOps):
  """A traced Dst math expression inside a kernel `Graph`."""


@dataclass(frozen=True, eq=False)
class Src:
  """An FP32 Dst math value marked for MOVD2A/MOVD2B transfer into SrcA/SrcB (TF32 truncation, no L1 round-trip)."""
  value: MathOps
  bcast: int = 0

  def bcast_src(self, *, row: int | None = None, col: int | None = None) -> Src:
    """Mark this SrcB operand for hardware row (`row=0`), column (`col=0`), or scalar (`row=0, col=0`) broadcast."""
    if row not in (None, 0) or col not in (None, 0) or (row is None and col is None):
      raise ValueError("SrcB broadcast supports row=0, col=0, or both")
    return Src(self.value, (2 if row == 0 else 0) | (1 if col == 0 else 0))

  def matmul(self, other: L1 | Src, *, T: bool = False, fidelity: int | None = None) -> Math:  # noqa: N803
    """FPU matrix product using this `Src` value directly from Dst without an L1 round-trip."""
    return MathOps.matmul(self, other, T=T, fidelity=fidelity)
  def __matmul__(self, other: L1 | Src) -> Math: return self.matmul(other)
  def elwadd(self, other: L1 | Src | Math, *, bcast: str | None = None) -> Math:
    """FPU elementwise sum using this `Src` value directly from Dst."""
    return MathOps._elementwise(self, "elwadd", other, bcast=bcast)
  def elwsub(self, other: L1 | Src | Math, *, bcast: str | None = None) -> Math:
    """FPU elementwise difference using this `Src` value directly from Dst."""
    return MathOps._elementwise(self, "elwsub", other, bcast=bcast)
  def elwmul(self, other: L1 | Src | Math, *, fidelity: int | None = None, bcast: str | None = None) -> Math:
    """FPU elementwise product using this `Src` value directly from Dst."""
    return MathOps._elementwise(self, "elwmul", other, fidelity=fidelity, bcast=bcast)


@dataclass(frozen=True, eq=False, repr=False)
class Free(MathOps):
  """Math that touches no graph value yet, such as bh.zeros(shape). It joins the graph of the first value or effect it meets."""
  op: str = ""
  src: tuple = ()
  opts: tuple = ()


class Lane(_LaneOps, sfpu.LaneExpr):
  """A lane expression with no shape of its own, such as bh.lane_row(). It takes the shape of the math it meets."""
  __slots__ = ("lane",)
  def __init__(self, lane): self.lane = lane
  @property
  def dtype(self): return self.lane.dtype
  def _as_lane(self): return self.lane
  def __repr__(self): return f"Lane({self.lane})"


@dataclass(frozen=True)
class _Accumulate:
  value: MathOps


class L1(MathOps, Memory):
  """A worker-local L1 SRAM buffer handle (supports both math ops and NoC/peer transfers)."""
  def __iadd__(self, x: MathOps) -> _Accumulate: return _Accumulate(x)

  @property
  def T(self) -> L1:
    """Mark this L1 value for hardware transpose on unpack (valid on the right matmul operand or one FPU elementwise operand)."""
    return replace(self, transpose=not self.transpose)
  def send(self, *, to: tuple[Val | int, Val | int], source: tuple[Val | int, Val | int] | None = None,
           when: Val | int | None = None, recv_when: Val | int | None = None, depth: int | None = None) -> L1:
    """Point-to-point NoC exchange of an L1 block with a peer (`to=(x, y)`, optional `source=(x, y)`, `when=`, `recv_when=`)."""
    return self.g._move("send", self, to=to, source=source, when=when, recv_when=recv_when, depth=depth)
  def gather(self, *, root: tuple[Val | int, Val | int], at: Val | int, count: int,
             when: Val | int | None = None, root_when: Val | int | None = None, depth: int | None = None) -> L1:
    """Gather `count` L1 blocks from peers into `root=(x, y)` at slot `at=` (optional `when=`, `root_when=`)."""
    return self.g._move("gather", self, root=root, at=at, count=count, when=when, root_when=root_when, depth=depth)
  def exchange(self) -> L1:
    """Swap this L1 block across Ethernet with the paired card's matching worker."""
    return self.g._move("exchange", self)
  def l1_copy(self, *, to: L1 | None = None, depth: int | None = None) -> L1:
    """Copy the bytes with the local NoC, including BFP exponents and integer bits."""
    if to is None: return self.g._move("l1_copy", self, depth=depth)
    if not isinstance(to, L1) or self.transpose or to.transpose: raise TypeError("l1_copy expects L1 buffers")
    if depth is not None: raise ValueError("depth applies only to fresh copies")
    self.g._emit("l1_copy", (self,), to=to)
    return to

  def remote_read(self, peer: Val | int | tuple[Any, Any], *, depth: int | None = None) -> L1:
    """Pull a published `shared=True` L1 block from `peer` (logical worker ID or `(x, y)` coordinate) after `g.barrier(...)`."""
    return self.g._move("remote_read", self, peer=peer, depth=depth)

  def route(self, *, to_core: Val | int, capacity: int, group: CoreGroup | None = None) -> tuple[L1, Val]:
    """Send one block to a worker. Return this worker's bounded inbox and number of accepted blocks."""
    if type(capacity) is not int or capacity <= 0: raise ValueError("route capacity must be a positive integer")
    count = self.g.l1((1, 16), dtypes.i32)
    inbox = self.g._move("route", self, to_core=to_core, capacity=capacity, group=group, counter=count)
    return inbox, node("load_l1", (val(0),), count, 0, min(capacity, self.g.cores))

  def _word(self, index: Val | int) -> Val:
    if self.dtype not in (dtypes.i32, dtypes.u32): raise TypeError("scalar expects an i32/u32 L1 tile")
    if self.transpose or self.row_major or self.pitch != 1: raise TypeError("scalar expects a contiguous tiled L1 value")
    limit = self.faces * self.rows * 16
    if (idx := self.g._fit(val(index), limit - 1)).vmin < 0 or idx.vmax >= limit:
      raise IndexError(f"scalar index [{idx.vmin}, {idx.vmax}] outside [0, {limit})")
    return idx

  def scalar(self, index: Val | int = 0) -> Val:
    """Load a signed RV32 word in face order. Buffer indexing clamps a loaded value to the axis."""
    return node("load_l1", (self._word(index),), self, -(1 << 31), (1 << 31) - 1)

  def store_l1(self, index: Val | int, value: Val | int) -> None:
    """Store one signed RV32 word into this `i32`/`u32` L1 tile at word offset `index` (in face order)."""
    self.g._store_l1(self, index, value)


@dataclass(frozen=True)
class Channel:
  """Bounded typed FIFO channel connecting producer (`src`) and consumer (`dst`) worker roles."""
  _ring: L1
  src: tuple[int, ...]
  dst: tuple[int, ...]
  depth: int

  def _port(self, kind: type[Port], peer: Val | int | None) -> Port:
    ids = self.dst if kind is Push else self.src
    if peer is None:
      if len(ids) != 1: raise ValueError("specify a peer for a channel with multiple workers")
      peer = ids[0]
    return kind(val(peer), self.src, self.dst, self.depth)

  def push(self, x: L1, *, to: Val | int | None = None) -> None:
    """Enqueue one contiguous L1 block, waiting for a free slot on the receiver."""
    if not isinstance(x, L1) or x.transpose or x.pitch != 1 or x.row_major: raise TypeError("push expects a contiguous L1 block")
    self._ring.g._emit("channel", (self._ring, x), port=self._port(Push, to))

  def pop(self, *, from_: Val | int | None = None) -> L1:
    """Take the next block from this sender's FIFO and return its slot."""
    ring, g = self._ring, self._ring.g
    return g._emit("channel", (ring,), g._new(L1, ring.shape[2:], ring.dtype), port=self._port(Pop, from_))


_BIG, _HALF = 1 << 40, 1 << 30


def _walk(v):
  yield v
  for s in v.src: yield from _walk(s)


def _has(v, p): return any(x is p for x in _walk(v))


def _solve(ctx, x, p, lo, hi):
  """The range of param p that keeps x in [lo, hi] for every value of the rest of x. None unless x is monotone in one p."""
  if x is p: return max(lo, -(1 << 31)), min(hi, (1 << 31) - 1)
  if x.op in ("add", "sub"):
    a, b = x.src
    if (left := _has(a, p)) == _has(b, p): return None
    y, (olo, ohi) = (a, ctx._refined_bounds(b)) if left else (b, ctx._refined_bounds(a))
    lo, hi = (lo - olo, hi - ohi) if x.op == "add" else (lo + ohi, hi + olo) if left else (ohi - hi, olo - lo)
    return _solve(ctx, y, p, lo, hi)
  if x.op in ("mul", "div"):
    a, b = x.src
    y, c = (a, b.arg) if b.op == "const" else (b, a.arg) if x.op == "mul" and a.op == "const" else (None, 0)
    return _solve(ctx, y, p, *((-(-lo // c), hi // c) if x.op == "mul" else (lo * c, hi * c + c - 1))) if c > 0 else None
  return None


def _dtype(x):
  return dtypes.f32 if isinstance(x, L1) and x.dtype not in (dtypes.i32, dtypes.u32) else x.dtype


class Carry:
  """Loop-carried state handle yielded by `g.loop(..., carry=...)` and `g.while_loop(..., carry=...)`.

  Read carried tiles/scalars as attributes (`s.acc`), update them once per iteration via `s.next(...)`, and read
  the final post-loop values on the same attributes after the loop finishes.
  """
  def __init__(self, values: dict[str, Any], g: Graph): self._values, self._next, self._g = values, None, g

  def __getattr__(self, name: str) -> Any:
    if name in self._values: return self._values[name]
    raise AttributeError(name)

  @property
  def result(self) -> dict[str, Any]:
    """Dictionary of carried values (live state inside the loop, final outputs after the loop)."""
    return self._values

  def next(self, **updates: Any) -> None:
    """Commit the next-iteration value for every carried state variable (must be called exactly once per loop body)."""
    if self._next is not None or updates.keys() != self._values.keys():
      raise ValueError("carry.next must set each carried value exactly once")
    self._next = tuple(val(updates[k]) if isinstance(x, Val) else self._g._bind(updates[k]) for k, x in self._values.items())
    # An effect: the math of the next values is emitted here, in program order.
    self._g._emit("next", self._next)


# **** math without a builder: graph nodes where a graph value takes part, free values where none does ****

def _graph(xs):
  for x in xs:
    if isinstance(x, Value) and x.g is not None: return x.g
    if isinstance(x, (tuple, list)) and (g := _graph(x)) is not None: return g
  return None


def _math(op, src, shape, dtype=dtypes.f32, **opts):
  if (g := _graph(src)) is not None: return g._math(op, tuple(g._bind(x, lanes=op == "lane") for x in src), shape, dtype, **opts)
  s = _allocation(shape, dtype, TILED)
  return Free(None, MemRef(-1, "Free", s.tiles, s.dtype, s.face[0], valid=s.valid, block=s.block), op=op, src=tuple(src), opts=tuple(opts.items()))


def _lane(name, *args, **kw):
  """Build the hardware lane expression once. Only shaped inputs need slots in Dst."""
  if name == "log": return args[0].log2() * 0.6931471805599453
  heights = {x.rows for x in args if isinstance(x, MathOps)}
  if 1 in heights and len(heights) == 2:
    args = tuple(_math("bcast", (x,), (*x.shape[:-2], max(heights), x.shape[-1]), _dtype(x), row=0, col=None)
                 if isinstance(x, MathOps) and x.rows == 1 else x for x in args)
  inputs = []
  def operand(x):
    if isinstance(x, Lane): return x.lane
    if not isinstance(x, MathOps): return x
    inputs.append(x)
    return sfpu.LParam(len(inputs) - 1, _dtype(x))
  lanes = tuple(map(operand, args))
  if name in MATH_APPROX + MATH_EXACT:
    if lanes[0].dtype is not dtypes.f32: raise TypeError("expected FP32 math")
    expr = name + ("_fast" if name in MATH_APPROX and kw.pop("fast", False) else "")
    if kw or len(lanes) != 1: raise TypeError(f"unexpected arguments to {name}")
  elif name == "pin": expr = None
  elif name in ("where", "maximum", "minimum") or name.startswith("sfpu."):
    expr = getattr(sfpu, name.removeprefix("sfpu."))(*lanes, **kw)
  else:
    if (expr := getattr(lanes[0], name)(*lanes[1:], **kw)) is NotImplemented: return NotImplemented
    if name == "stoch_round" and inputs: expr = expr.cast(dtypes.f32)
    if expr is lanes[0]: return args[0]
  if isinstance(expr, tuple):
    like = max(inputs, key=lambda x: x.faces) if inputs else None
    return tuple(Lane(e) if not inputs else _math("lane", inputs, like.ref if like.valid else like.shape, e.dtype, expr=e) for e in expr)
  if not inputs: return Lane(expr) if isinstance(expr, sfpu.LaneExpr) else expr
  like = max(inputs, key=lambda x: x.faces)
  return _math("lane", inputs, like.ref if like.valid else like.shape,
               expr.dtype if isinstance(expr, sfpu.LaneExpr) else _dtype(inputs[0]), expr=expr)


def _reduce(op, x, over):
  shape = x.shape
  if over is None: shape = (1, 16)
  elif over == rows and x.rows != 1:
    shape = (*x.shape[:-2], *((x.shape[-2] // 16,) if x.shape[-2] > 16 else ()), 1, x.shape[-1])
  return _math("reduce", (x,), shape, _dtype(x), kind=op, over=over)


def _select(p, x, y):
  """Select per worker on a scalar predicate: the graph branches, and each arm computes only its own math."""
  if isinstance(x, (int, float)): x = full(y.shape, x)
  if isinstance(y, (int, float)): y = full(x.shape, y)
  if not isinstance(x, MathOps) or not isinstance(y, MathOps): raise TypeError("a scalar where selects math values or numbers")
  if x.shape != y.shape or _dtype(x) is not _dtype(y): raise ValueError("scalar where needs matching shapes and dtypes")
  return _math("select", (val(p), x, y), x.shape, _dtype(x))


_LaneOps._select = staticmethod(_select)


@dataclass(frozen=True)
class _Guard:
  """A scalar predicate and a lane predicate: (kt == qt) & (bh.lane_row() < bh.lane_col())."""
  scalar: Val
  lane: Lane | MathOps

  def where(self, x, y): return self.scalar.where(self.lane.where(x, y), y)


def zeros(shape: tuple[int, ...] | int | Buffer | Value, dtype: DType = dtypes.f32) -> Free:
  """Pure zero-filled Dst tile expression of `shape` and `dtype`."""
  return _math("zero", (), shape, dtype)
def full(shape: tuple[int, ...] | int | Buffer | Value, value: int | float | bool | MathOps | Lane, dtype: DType = dtypes.f32) -> Free:
  """Pure constant-filled Dst tile expression of `shape` and `dtype`."""
  if type(value) not in (int, float, bool): return zeros(shape, dtype) + value
  expr = sfpu.LConst(float(value) if dtypes.is_float(dtype) else value, dtype)
  return _math("lane", (), shape, dtype, expr=expr)
def splat(v: Val | int, shape: tuple[int, ...] = (1, 16)) -> Free:
  """Broadcast an RV32 scalar integer `v` into every lane of an `i32` Dst tile."""
  return _math("splat", (val(v),), shape, dtypes.i32)


def stack(*values: MathOps) -> Math:
  """Stack matching math values along a new leading axis."""
  if not values or any(not isinstance(x, MathOps) for x in values): raise TypeError("stack expects math values")
  x = values[0]
  if any(v.valid or v.shape != x.shape or v.rows != x.rows or _dtype(v) is not _dtype(x) for v in values):
    raise ValueError("stack needs matching unpadded values")
  return _math("stack", values, (len(values), *x.shape), _dtype(x))


def lane_row() -> Lane:
  """Shapeless `i32` zero-based row coordinate within each face (0..rows-1)."""
  return Lane(sfpu.lane_row())
def lane_col() -> Lane:
  """Shapeless `i32` zero-based column coordinate within each 16-wide face (0..15)."""
  return Lane(sfpu.lane_col())


class _Sfpu:
  """The raw SFPU intrinsics of compiler/sfpu.py: bh.sfpu.exexp(x), bh.sfpu.lut6(x, slopes, offsets)."""
  def __dir__(self) -> list[str]:
    skip = {"allocate", "compile_sfpu", "expand_lanes", "iter_lane", "map_lane", "map_lanes"}
    return sorted(n for n, v in vars(sfpu).items() if not n.startswith("_") and n not in skip and getattr(v, "__module__", "") == sfpu.__name__ and callable(v) and not isinstance(v, type))
  def __getattr__(self, name: str) -> Any:
    fn = getattr(sfpu, name)
    return (lambda *args, **kw: _lane(f"sfpu.{name}", *args, **kw)) if callable(fn) and not isinstance(fn, type) else fn


sfpu_ops = _Sfpu()


class Graph:
  """Build a concrete worker program. Inputs in declaration order form the launch ABI."""
  def __init__(self, name: str, *, grid: Grid | None = None, cores: int | Workers | None = None,
               bounds: Mapping[str, tuple[int, int]] | None = None, exact: bool = True):
    self.name, self.workers = name, cores
    self.grid, self.cores = launch_config(grid, cores)
    self.core = Core(self.cores, self.grid)
    self.bounds_stack, self._limits, self._ids, self._shared = [], {}, count(), set()
    self.inputs, self.body, self.params, self._bounds = [], [], [], dict(bounds or {})
    self.nodes, self.scopes, self._cons, self._version = {}, {}, {}, Counter()
    self._depth, self._scope, self._fresh, self._seq = 0, 0, count(1), count()
    self._iterations, self._written, self._allocated = [], set(), {}
    self.narrow = {}  # param name -> [lo, hi] its indices need. The build traces again with these bounds.
    self.exact, self.provisional = exact, False

  def _new(self, cls, shape, dtype=None, layout=None, **kw):
    s = _allocation(shape.ref if isinstance(shape, Value) else shape, dtype, layout)
    row_major = kw.pop("row_major", s.layout is ROW_MAJOR)
    tiles, rows, block = split_shape(s.shape) if s.layout is ROW_MAJOR else (s.tiles, s.face[0], s.block)
    return cls(self, MemRef(next(self._ids), cls.__name__, tiles, s.dtype, rows, block=block, valid=s.valid, row_major=row_major, **kw))

  def _input(self, spec, dtype=None):
    if self._depth: raise ValueError("declare inputs outside control flow")
    self.inputs.append(x := self._new(L1 if isinstance(spec, Buffer) and spec.space is AddrSpace.LOCAL else DRAM, spec, dtype))
    return x

  def param(self, name: str, lo: int = -(1 << 31), hi: int = 1 << 31) -> Val:
    """A launch scalar in [lo, hi), passed by keyword: k(*buffers, name=value). bh.kernel narrows the bounds to every buffer
    axis the param indexes, and the launch checks the value on the host."""
    if self._depth: raise ValueError("declare params outside control flow")
    if not isinstance(name, str) or any(n == name for n, _, _ in self.params): raise ValueError(f"invalid or duplicate param {name!r}")
    if type(lo) is not int or type(hi) is not int or lo < -(1 << 31) or hi > 1 << 31: raise ValueError("param bounds must be RV32 integers")
    hi -= 1
    if (b := self._bounds.get(name)) is not None: lo, hi = max(lo, b[0]), min(hi, b[1])
    if lo > hi: raise ValueError(f"{name}: empty param bounds [{lo}, {hi}]")
    self.params.append((name, lo, hi))
    if not self.exact and (lo < -_HALF or hi >= _HALF):
      # While bounds are inferred, half the range lets `p + 1` trace. The last trace has the full range.
      lo, hi, self.provisional = max(lo, -_HALF), min(hi, _HALF - 1), True
    return param(len(self.params) - 1, name, lo, hi)

  def dram(self, shape: tuple[int, ...] | int | Buffer | Value, dtype: DType | None = None, *, layout: Layout | None = None) -> DRAM:
    """Declare a shared DRAM output buffer (same shape/dtype/layout as a Buffer/Value or explicit `(..., H, W)`)."""
    if self._depth: raise ValueError("declare outputs outside control flow")
    return self._emit("dram", (), self._new(DRAM, shape, dtype, layout=layout))

  def l1(self, shape: tuple[int, ...] | int | Buffer | Value, dtype: DType | None = None, *,
         shared: bool = False, layout: Layout | None = None) -> L1:
    """Allocate per-worker L1 scratch (`shared=True` allows peers to `remote_read` after `g.barrier`). Returning it makes it persistent."""
    if shared and self._depth: raise ValueError("declare shared L1 outside control flow")
    x = self._emit("l1", (), self._new(L1, shape, dtype, layout=layout), shared=shared)
    if shared: self._shared.add(x.id)
    return x

  def barrier(self, group: CoreGroup | None = None) -> None:
    """Wait for every worker in the group and publish initialized shared L1 as read-only."""
    self._emit("barrier", (), group=group)

  @contextmanager
  def role(self, workers: int | Sequence[int]) -> Iterator[Val]:
    """Run on these logical workers. The optional context value is the worker's rank in the role."""
    ids, cid = self.core.workers(workers), self.core.id
    pred = (cid >= ids[0]) & (cid <= ids[-1]) if ids == tuple(range(ids[0], ids[-1] + 1)) else reduce(operator.or_, (cid == k for k in ids), val(0))
    with self.when(pred): yield worker_rank(cid, ids)

  def channel(self, shape: tuple[int, ...], dtype: DType = dtypes.f32, *, depth: int,
              src: int | Sequence[int], dst: int | Sequence[int]) -> Channel:
    """Create a depth-bounded FIFO for each source/destination worker pair."""
    if self._depth: raise ValueError("declare channels outside control flow")
    if type(depth) is not int or depth <= 0: raise ValueError("channel depth must be a positive integer")
    src, dst = self.core.workers(src), self.core.workers(dst)
    if set(src) & set(dst): raise ValueError("channel roles must be disjoint")
    return Channel(self.l1((len(src), depth, *shape), dtype), src, dst, depth)

  def _store_l1(self, dst, index, value):
    """Store one RV32 word into an i32/u32 tile. The index counts words in face order."""
    if not isinstance(dst, L1): raise TypeError("store_l1 expects L1")
    self._emit("store_l1", (dst._word(index), val(value)), to=dst)

  def _dst(self, x, *, via_srca=False, via_srcb=False):
    """Internal: materialize math in Dst here (for microbenchmarks and compiler tests)."""
    x = self._bind(x)
    if (via_srca or via_srcb) and not isinstance(x, L1): raise TypeError("via_srca/via_srcb requires an L1 input")
    return self._emit("dst", (x,), self._new(Math, x, _dtype(x), layout=TILED), via_srca=via_srca, via_srcb=via_srcb)

  def _accumulate(self, dst):
    if not self._iterations: return None
    if dst.id in self._written or any(x.id == dst.id for x in self.inputs): return True
    # Ignore dimensions enumerating distinct output slices and loops outside
    # the allocation. Only the remaining iterations revisit the same tile.
    add = None
    for index, start in self._iterations[self._allocated.get(dst.id, 0):]:
      if index is None: return start > 0
      if not _has(dst.offset, index):
        add = start > 0
        if index.vmax: break
    return add

  def _emit(self, op, src, dst=None, **opts):
    for x in (*src, dst, opts.get("to")):
      if isinstance(x, Value) and x.g is not self: raise ValueError("value belongs to another graph")
    if op == "l1": self._allocated[dst.id] = len(self._iterations)
    if op in ("pack", "store_l1", "l1_copy"):
      target = opts.get("to") if opts.get("to") is not None else dst
      self._written.add(target.id)
      if opts.get("to") is not None: self._version[target.id] += 1
    self.body.append(Expr(op, src, dst, opts, _origin(), next(self._seq)))
    return dst

  def _move(self, op, x, **kw):
    if x.transpose: raise ValueError("transpose is a math operation")
    shape = (kw[k], *x.shape) if (k := {"gather": "count", "route": "capacity"}.get(op)) else x
    return self._emit(op, (x,), self._new(L1, shape, x.dtype, layout=ROW_MAJOR if x.row_major else TILED), **kw)

  def _math(self, op, src, shape, dtype=dtypes.f32, **opts):
    """A pure node. Identical math written in the same block, over the same L1 contents, is one node."""
    for x in src:
      if isinstance(x, Value) and x.g is not self: raise ValueError("value belongs to another graph")
    key = self._scope, op, self._key(src), self._key(opts), self._key(shape), dtype
    if (x := self._cons.get(key)) is None:
      x = self._cons[key] = self._new(Math, shape, dtype, layout=TILED)
      self.nodes[x.id], self.scopes[x.id] = Expr(op, src, x, opts, _origin(), next(self._seq)), self._scope
    return x

  def _key(self, x):
    if isinstance(x, Value):
      r = x.ref
      # An L1 value is read when its node runs. A pack into it starts a new version, so earlier reads stay distinct.
      return type(x), r.id, self._key(r.offset), r.tiles, r.rows, r.block, r.pitch, r.row_pitch, x.transpose, self._version[r.id]
    if isinstance(x, (tuple, list)): return type(x), tuple(map(self._key, x))
    if isinstance(x, dict): return tuple((k, self._key(v)) for k, v in x.items())
    if isinstance(x, Val): return Val, id(x), tuple(self._version[r.id] for r in load_refs(x))
    if isinstance(x, float): return float, x.hex()
    if x is None or isinstance(x, (int, str, DType, Shuffle)): return type(x), x
    if isinstance(x, sfpu.LaneExpr): return type(x), tuple(self._key(getattr(x, f.name)) for f in fields(x))
    return type(x), id(x)  # kept alive by the node that holds it

  def _bind(self, x, lanes=True):
    """Bring free math (bh.zeros, ...) into this graph. A shapeless lane expression only enters as an operand of lane math."""
    if isinstance(x, Free): return self._math(x.op, tuple(self._bind(v, x.op == "lane") for v in x.src), x.shape, x.dtype, **dict(x.opts))
    if isinstance(x, Lane):
      if not lanes: raise TypeError(f"{x} takes its shape from the math it meets: combine it with a value first")
      return x.lane
    if isinstance(x, Value) and x.g is not self: raise ValueError("value belongs to another graph")
    return x

  rect = staticmethod(rect)

  def _constraints(self, pred: Val) -> dict[int, tuple[int, int]]:
    """The scalar ranges a true predicate implies, keyed by scalar identity."""
    out: dict[int, tuple[int, int]] = {}
    def add(v: Val, lo: int, hi: int):
      cur = out.get(id(v), (v.vmin, v.vmax))
      out[id(v)] = max(cur[0], lo), min(cur[1], hi)
    def walk(p: Val):
      match p.op:
        case "and":
          for s in p.src: walk(s)
        case "slt":
          a, b = p.src
          add(a, a.vmin, b.vmax - 1)
          add(b, a.vmin + 1, b.vmax)
        case "eq":
          a, b = p.src
          add(a, b.vmin, b.vmax)
          add(b, a.vmin, a.vmax)
          if b.vmin == b.vmax == 0:
            if a.op == "special" and a.arg == "x": add(self.core.id, 0, self.grid.rows - 1)
            elif a.op == "div": add(a.src[0], 0, a.src[1].vmax - 1)
        case "xor" if p.src[1].op == "const" and p.src[1].arg == 1 and p.src[0].op == "slt":
          a, b = p.src[0].src  # !(a < b)  <=>  a >= b
          add(a, b.vmin, a.vmax)
          add(b, b.vmin, a.vmax)
    walk(pred)
    return out

  def _refined_bounds(self, v: Val) -> tuple[int, int]:
    lo, hi = v.vmin, v.vmax
    for frame in self.bounds_stack:
      if (b := frame.get(id(v))) is not None: lo, hi = max(lo, b[0]), min(hi, b[1])
    if v.op in ("add", "sub") or (v.op in ("mul", "div") and v.src[1].op == "const" and v.src[1].arg >= (v.op == "div")):
      a, b = self._refined_bounds(v.src[0]), self._refined_bounds(v.src[1])
      xs = [ALU[v.op](x, y) for x in a for y in b]
      return max(lo, min(xs)), min(hi, max(xs))
    return lo, hi

  def _within(self, x: Val, hi: int) -> bool:
    """Prove 0 <= x <= hi from the enclosing loops and branches when the scalar's own range is too wide."""
    if x.op == "const": return False
    lo, top = self._refined_bounds(x)
    if lo >= 0 and top <= hi: return True
    if x.vmin >= 0 and x.op == "add":
      base, i = x.src
      if i.op == "iter" and (stop := self._limits.get(i.arg)) is not None:
        return stop.op == "sub" and stop.src[1] is base and stop.src[0].vmax <= hi + 1
    return False

  def _index(self, x: MemRef, key) -> MemRef:
    """Select leading blocks. The last two dimensions are the elements of one matrix and are never indexed."""
    if x.row_pitch: raise ValueError("consume a pitched DRAM view directly with read()")
    keys = key if isinstance(key, tuple) else (key,)
    if len(keys) > len(x.shape) - 2: raise IndexError("index the leading block dimensions, not elements inside a matrix")
    off, shape, strides = x.offset, [], []
    for i, n in enumerate(x.tiles):
      k = keys[i] if i < len(keys) else slice(None)
      if isinstance(k, Span): k = slice(k.start, k.stop)
      if isinstance(k, slice):
        if k.step not in (None, 1): raise ValueError("expected contiguous slice")
        k, stop = 0 if k.start is None else k.start, n if k.stop is None else k.stop
        if (size_v := val(stop - k)).vmin != size_v.vmax or size_v.vmin <= 0: raise ValueError("expected fixed positive slice size")
        size = size_v.vmin
        shape.append(size)
        strides.append(x.pitch * prod(x.tiles[i + 1:]))
      else: size = 1
      kv = self._fit(val(k), n - size)
      if (kv.vmin < 0 or kv.vmax + size > n) and not self._within(kv, n - size):
        raise IndexError(f"axis {i}: {kv} [{kv.vmin},{kv.vmax + size - 1}] outside [0,{n - 1}]")
      off += kv * (x.pitch * prod(x.tiles[i + 1:]))
    pitch = 1 if x.space == "DRAM" else next((s for n, s in reversed(list(zip(shape, strides))) if n > 1), 1)
    breaks = [i for i, n in enumerate(shape) if n > 1 and strides[i] != pitch * prod(shape[i + 1:])]
    if x.space == "DRAM" and breaks == [0] and pitch == 1 and not x.valid:
      return replace(x, tiles=tuple(shape), offset=off, row_pitch=strides[0])
    if breaks: raise ValueError("expected a uniform face stride")
    if pitch != 1 and (x.space != "L1" or x.row_major):
      raise ValueError("non-contiguous slice requires tiled L1")
    if x.valid and tuple(shape) != x.tiles: raise ValueError("cannot slice padded axes")
    return replace(x, tiles=tuple(shape), offset=off, pitch=pitch)

  def _fit(self, x, hi):
    """Keep a runtime index in [0, hi]. A loaded scalar is clamped in the kernel. A launch param instead narrows its bounds:
    the trace goes on with a clamp, and bh.kernel traces again with the bounds and no clamp."""
    if x.op == "const" or (x.vmin >= 0 and x.vmax <= hi): return x
    if load_refs(x) or has_state(x): return x.clamp(0, hi)
    params = {id(v): v for v in _walk(x) if v.op == "param"}
    lo_, hi_ = self._refined_bounds(x)
    if (lo_ >= 0 and hi_ <= hi) or self._within(x, hi):
      # In range here, but the param's own bounds may still be wide before inference: a clamp keeps the offset in RV32.
      if self.exact or not params: return node(x.op, x.src, x.arg, max(0, lo_), min(hi, hi_))
      self.provisional = True
      return x.clamp(0, hi)
    if len(params) != 1: return x
    (p,) = params.values()
    if (r := _solve(self, x, p, 0 if lo_ < 0 else -_BIG, hi if hi_ > hi else _BIG)) is None: return x
    name, (plo, phi) = p.arg[1], self.narrow.get(p.arg[1], (-(1 << 31), (1 << 31) - 1))
    self.narrow[name] = max(plo, r[0]), min(phi, r[1])
    return x.clamp(0, hi)

  @contextmanager
  def _block(self, body, scope, pred=None):
    outer, self.body, (outer_scope, self._scope) = self.body, body, (self._scope, scope)
    self._depth += 1
    if pred is not None: self.bounds_stack.append(self._constraints(pred))
    try: yield
    finally:
      if pred is not None: self.bounds_stack.pop()
      self._depth -= 1
      self.body, self._scope = outer, outer_scope

  def while_loop(self, cond: Callable[..., Val | int] | Val | int, *, max_trips: int, carry: dict[str, Any] | None = None) -> Iterator[Any]:
    """Test cond(i, state) before each trip, or cond(i) without carry. max_trips is a static upper bound."""
    if type(max_trips) is not int or max_trips < 1: raise ValueError("max_trips must be a positive static integer")
    if not callable(cond) and not isinstance(cond, (int, Val)): raise TypeError("expected a scalar predicate")
    return self.loop(max_trips, carry=carry, _test=cond)

  def loop(self, n: Val | int, *, carry: dict[str, Any] | None = None, _test: Any = None) -> Iterator[Any]:
    """Emit a counted device loop for `0..n-1`. Pass `carry=dict(acc=...)` to carry Dst tiles and/or RV32 scalars across trips (update via `s.next(...)`)."""
    n = val(n)
    values = (carry or {}).values()
    if any(not isinstance(x, (MathOps, int, Val)) for x in values): raise ValueError("carry expects tiles or RV32 scalars")
    initial = tuple(self._bind(x) if isinstance(x, MathOps) else val(x) for x in values)
    def slot(x, kind): return register(kind, (object(), 0)) if isinstance(x, Val) else self._new(Math, x.shape, _dtype(x))
    args = tuple(slot(x, "state") for x in initial)
    loop = Loop(Val("iter", (), object(), 0, max(0, n.vmax - 1)), n, [], initial, args, _origin(), next(self._fresh))
    self.body.append(loop)
    state = Carry(dict(zip(carry or {}, args)), self)
    self._limits[loop.index.arg] = n
    self._iterations.append((loop.index, loop.index))
    with self._block(loop.body, loop.scope):
      try:
        if _test is not None:
          test = _test if not callable(_test) else _test(loop.index) if carry is None else _test(loop.index, state)
          if loop.body: raise ValueError("while predicate must be a scalar expression without effects")
          loop.test = val(test)
        yield loop.index if carry is None else (loop.index, state)
      finally:
        self._iterations.pop()
        del self._limits[loop.index.arg]
    if carry is not None:
      if state._next is None: raise ValueError("missing carry.next(...)")
      if any(not isinstance(y, Val if isinstance(x, Val) else MathOps) for x, y in zip(args, state._next)):
        raise ValueError("invalid carry.next value")
      loop.backedge, loop.results = state._next, tuple(slot(x, "result") for x in args)
      state._values = dict(zip(carry, loop.results))

  def shard(self, *dims: int) -> Iterator[Any]:
    """Partition `prod(dims)` work items contiguously across all active workers and emit the per-worker device loop."""
    if not dims or any(type(n) is not int or n <= 0 for n in dims): raise ValueError("shard expects positive dimensions")
    q, r = divmod(prod(dims), self.cores)
    cid = self.core.id
    start = cid * q + (cid < r).where(cid, r) if r else cid * q
    for i in self.loop(q + (cid < r) if r else q):
      flat = node((f := start + i).op, f.src, f.arg, 0, prod(dims) - 1) if r else start + i
      yield flat if len(dims) == 1 else tuple(flat // prod(dims[j + 1:]) % n for j, n in enumerate(dims))

  def blocks(self, n: int, size: int, *, first: int | None = None, last: int | None = None) -> Iterator[Span]:
    """Yield `Span` slices partitioning `0..n` into optional `first`/`last` peeled blocks, a device loop of `size`-wide blocks, and any short remainder."""
    if any(type(x) is not int or x < 1 for x in (n, size, *(x for x in (first, last) if x is not None))):
      raise ValueError("blocks expects positive static lengths")
    lo, hi = first or 0, n - (last or 0)
    if lo > hi: raise ValueError("peeled blocks overlap")
    def peeled(span):
      self._iterations.append((None, span.start))
      try: yield span
      finally: self._iterations.pop()
    if first: yield from peeled(Span(0, 0, first, first, True, first == n))
    count, rem = divmod(hi - lo, size)
    index = int(bool(first))
    if count:
      for i in self.loop(count):
        start = lo + i * size
        self._iterations[-1] = i, start
        yield Span(index + i, start, start + size, size, False if first else i == 0, False if last or rem else i == count - 1)
    if rem: yield from peeled(Span(index + count, hi - rem, hi, rem, hi == rem, not last))
    if last: yield from peeled(Span(index + count + bool(rem), hi, n, last, hi == 0, True))

  @contextmanager
  def when(self, pred: Val | int) -> Iterator[None]:
    """Conditional effect block evaluated per worker on an RV32 scalar predicate; follow optionally with `with g.otherwise():`."""
    branch = Branch(val(pred), [], [next(self._fresh)])
    self.body.append(branch)
    with self._block(branch.taken, branch.scopes[0], branch.pred): yield

  @contextmanager
  def otherwise(self) -> Iterator[None]:
    """Else arm for the immediately preceding `with g.when(pred):` block."""
    if not self.body or not isinstance(b := self.body[-1], Branch) or b.other is not None: raise ValueError("otherwise must follow when")
    b.other = []
    b.scopes.append(next(self._fresh))
    with self._block(b.other, b.scopes[1], ~b.pred): yield

  def _build(self, *outputs):
    if any(not isinstance(x, Memory) or x.g is not self for x in outputs): raise ValueError("return this graph's L1 or DRAM outputs")
    if self._depth: raise ValueError("unclosed region")
    if self.narrow:
      raise IndexError("params index buffers beyond their bounds: " + ", ".join(f"{k} needs [{lo}, {hi + 1})" for k, (lo, hi) in self.narrow.items())
                       + ". Pass the bounds to g.param, or build with bh.kernel, which infers them")
    outputs = outputs or tuple(e.dst for e in self.body if isinstance(e, Expr) and e.op == "dram")
    return BuiltKernel(AuthoredProgram(self.name, self.grid, self.cores, tuple(self.inputs), outputs, tuple(self.body),
                                       dict(self.nodes), dict(self.scopes), tuple(self.params)), self.workers)


def _effects(body):
  for e in body:
    if isinstance(e, Branch): yield from _effects((*e.taken, *(e.other or ())))
    elif isinstance(e, Loop):
      yield e
      yield from _effects(e.body)
    else: yield e


def _l1_ids(x):
  if isinstance(x, L1): yield from (x.id, *_l1_ids(x.offset))
  elif isinstance(x, Val): yield from (r.id for r in load_refs(x) if isinstance(r, Value))
  elif isinstance(x, (tuple, list)):
    for y in x: yield from _l1_ids(y)


class _Lower:
  def __init__(self, ap):
    self.ap, self.t = ap, Trace(ap.grid, ap.cores)
    self.values, self.indices, self.loads, self.held = {}, {}, {}, {}
    self.invariant_loads, self.views, self.notes = {}, {}, []
    self.nodes, self.scopes = dict(ap.nodes), ap.scopes
    self.liveness()
    # acc + a @ b accumulates the product into acc on the FPU, where nothing else reads a @ b.
    for n in list(self.users):
      e = self.nodes.get(n)
      if e is None or e.op != "lane" or not (isinstance(ex := e.opts["expr"], sfpu.LBinary) and ex.op == "add") or len(e.src) != 2: continue
      for m, acc in (e.src, e.src[::-1]):
        product = self.nodes.get(m.id) if isinstance(m, Math) else None
        if product is None or product.op not in ("mma", "elwmul") or len(product.src) != 2 or m is not product.dst: continue
        if self.users[m.id] != {n}: continue
        if not isinstance(acc, MathOps) or (acc.faces, acc.rows, _dtype(acc)) != (m.faces, m.rows, dtypes.f32): continue
        self.nodes[n] = Expr(product.op, (acc, *product.src), e.dst, product.opts, e.origin, e.seq)
        break
    self.liveness()

  def liveness(self):
    """A node no effect reaches is never emitted, and does not count as a user."""
    roots = self.roots(*self.ap.body)
    self.users, live, stack = {}, set(), list(roots)
    while stack:
      if (n := stack.pop()) not in live:
        live.add(n)
        stack.extend(self.deps(n))
    for n in live:
      for d in self.deps(n): self.users.setdefault(d, set()).add(n)
    for r in roots: self.users.setdefault(r, set()).add(None)

  # **** the pure DAG ****

  def deps(self, n): return [x.id for x in self.nodes[n].src if isinstance(x, Math) and x.id in self.nodes]

  def roots(self, *es):
    """The pure nodes effects read. A region reads what its initial values and its body read."""
    out = []
    for e in _effects(es):
      xs = e.initial if isinstance(e, Loop) else (*e.src, *(v for v in e.opts.values() if isinstance(v, Value)))
      out.extend(x.id for x in xs if isinstance(x, Math) and x.id in self.nodes)
    return out

  def writes(self, *es):
    """The L1 buffers effects pack into, each with the program position of its first write there. Math written before
    that position reads the old contents, so it must run first."""
    out = {}
    for e in _effects(es):
      if isinstance(e, Expr) and isinstance(to := e.opts.get("to"), L1): out[to.id] = min(e.seq, out.get(to.id, e.seq))
    return out

  def reads(self, n): return set(_l1_ids(self.nodes[n].src))

  def inputs(self, n): return self.deps(n)

  def pending(self, roots, scope):
    """Unemitted nodes of this block that the roots need. Nodes of inner blocks are emitted there."""
    out, seen, stack = set(), set(), list(roots)
    while stack:
      n = stack.pop()
      if n in seen or n in self.values: continue
      seen.add(n)
      if self.scopes[n] == scope: out.add(n)
      stack.extend(self.deps(n))
    return out

  def available(self, n, writes):
    """Whether a node can run now: every value it reads exists, and no pack it was written after is still to come."""
    if any(b in writes and writes[b] < self.nodes[n].seq for b in self.reads(n)): return False
    def defined(x):
      if isinstance(x, Val): return all(defined(r) for r in load_refs(x))
      if isinstance(x, (tuple, list)): return all(map(defined, x))
      return not isinstance(x, Value) or x.id in self.values or x.id in self.nodes
    return defined(self.nodes[n].src)

  def operands(self, ns):
    """The Dst faces the lane nodes of a set read from outside it: L1 loads and values made before."""
    out = {}
    for n in ns:
      if self.nodes[n].op != "lane": continue
      for x in self.nodes[n].src:
        if isinstance(x, L1): out[_Lower.key(x, x.transpose)] = x.faces
        elif isinstance(x, Value) and not (x.id in ns and self.nodes[x.id].op == "lane"):
          out[x.id] = (self.nodes[x.id].dst if x.id in self.nodes else x).faces
    return out

  def companions(self, group, rest, scope):
    """Pending lane nodes a later effect needs that extend a lane value of this group: one pass can compute both. They may
    not need more operands than Dst holds, or the values they keep resident would be spilled instead."""
    writes, wanted, extra = self.writes(*rest), self.pending(self.roots(*rest[1:]), scope) - group, set()
    kept = {r: self.nodes[r].dst.faces for r in self.roots(rest[0]) if r in group}
    def lane(n): return self.nodes[n].op == "lane"
    while True:
      start = len(extra)
      for n in sorted(wanted - extra):
        if not lane(n): continue
        need = self.pending([n], scope) - group - extra
        if not (all(lane(m) and self.available(m, writes) for m in need)
                and any(d in group or d in extra for m in need for d in self.deps(m) if lane(d))): continue
        before, after = self.operands(group | extra), self.operands(group | extra | need)
        outs = sum(kept.values()) + sum(self.nodes[m].dst.faces for m in (extra | need) if m in wanted)
        if not (after.keys() - before.keys() and sum(after.values()) + outs > DST_F32_FACES): extra |= need
      if len(extra) == start: return extra

  def arms(self, s, group):
    """The nodes of the group only one arm of a scalar select reads. They run inside that arm."""
    e = self.nodes[s]
    out = []
    for i, x in enumerate(e.src[1:]):
      other = e.src[2 - i]
      mine = set()
      if isinstance(x, Math) and x.id in group:
        for n in sorted(self.pending([x.id], self.scopes[s]) & group, reverse=True):
          if all(u in mine or (u == s and n == x.id and not (isinstance(other, Math) and other.id == n)) for u in self.users.get(n, ())):
            mine.add(n)
      group -= mine
      out.append(mine)
    return out

  def emit(self, group):
    """Run a set of nodes whose other inputs exist, in rounds. A round runs the non-lane nodes that are ready, then the lane
    nodes they make ready, contiguous after their Dst loads, so each run of lane operations is as large as the DAG allows.
    Inside a round, what reads only Dst goes first. The reads the round needs come next, then everything that unpacks L1."""
    group, arms = set(group), {}
    for n in sorted(group, reverse=True):
      if n in group and self.nodes[n].op == "select": arms[n] = self.arms(n, group)
    def ready(n):
      # A select can enter its arms only after their common dependencies have run.
      inside = set().union(*arms[n]) if n in arms else set()
      return all(d in self.values or d in inside for m in (n, *inside) for d in self.inputs(m))
    def unpacks(n): return any(isinstance(x, L1) for x in self.nodes[n].src)
    def lanes(made):
      out = set()
      while add := {n for n in group - out if self.nodes[n].op == "lane"
                    and all(d in self.values or d in made or d in out for d in self.deps(n))}:
        out |= add
      return out
    while group:
      while early := sorted(sorted(n for n in group if self.nodes[n].op != "lane" and ready(n)), key=unpacks):
        for i, n in enumerate(early):
          if unpacks(n) and not (i and unpacks(early[i - 1])):
            self.need(tuple(x for m in (*early[i:], *lanes(set(early))) for x in self.nodes[m].src))
          group.discard(n)
          # A reduction over a lazy axis or a scalar select opens a region: no read may sink into it.
          self.need(self.nodes[n].src, everything=self.nodes[n].op in ("fold", "select"))
          self.node(n, self.nodes[early[i + 1]] if i + 1 < len(early) else None, arms.get(n))
      if not group: return
      if not (run := lanes(set())): raise ValueError("pure math depends on a value no effect provides")
      group.difference_update(run)
      self.prepare_lanes(sorted(run))
      for n in sorted(run): self.node(n)

  def prepare_lanes(self, lanes):
    """Load L1 operands ahead of the whole run of lane operations."""
    for n in lanes: self.need(self.nodes[n].src)
    ops, base = self.t.ops, len(self.t.ops)
    self.t.origin = self.nodes[lanes[0]].origin
    for n in lanes:
      for x in self.nodes[n].src:
        if isinstance(x, L1): self.math(x)
    # unpack_dst may emit exponent correction for FP16 and E4M3. These
    # lane ops depend only on their widen, so fuse them with the user math.
    ops[base:] = [replace(o, id=i) for i, o in enumerate(sorted(ops[base:], key=lambda o: o.kind == "SFPU"), base)]

  def node(self, n, following=None, arms=None):
    e = self.nodes[n]
    if e.op not in ("mma", "elwmul"): self.held.clear()
    self.t.origin = e.origin
    self.values[n] = self.select(e, arms) if e.op == "select" else self.expr(e, following)

  # **** scalars and values ****

  def scalar(self, v):
    if isinstance(v, tuple): return tuple(map(self.scalar, v))
    if isinstance(v, CoreGroup): return replace(v, root=self.scalar(v.root), bounds=self.scalar(v.bounds))
    if not isinstance(v, Val): return v
    if v.op in ("iter", "axis", "state", "result"):
      k = v.arg[0] if v.op == "axis" else v.arg
      if k not in self.indices: raise ValueError("index escapes its loop or lazy reduction")
      self.t.scalar(self.indices[k])
      return self.indices[k]
    # Authored loads name a builder value. Load from its lowered reference once.
    if v.op == "load_l1" and isinstance(v.arg, Value):
      x, idx = self.value(v.arg), self.scalar(v.src[0])
      self.t.use(x)
      return node(v.op, (idx,), x, v.vmin, v.vmax)
    return node(v.op, tuple(map(self.scalar, v.src)), v.arg, v.vmin, v.vmax)

  def value(self, x):
    if not isinstance(x, Value): return self.scalar(x)
    if x.id not in self.values: raise ValueError("value escapes its region or has an unbound lazy axis")
    ref = self.values[x.id]
    if x.tiles == ref.tiles and x.shape == ref.shape and x.rows == ref.rows and x.offset is val(0) and x.pitch == 1 and not x.row_pitch:
      return ref
    offset = ref.offset + self.scalar(x.offset)
    key = ref.id, id(offset), x.signature, x.pitch, x.row_pitch
    if key not in self.views:
      self.views[key] = replace(ref, tiles=x.tiles, rows=x.rows, block=x.block, offset=offset, pitch=x.pitch, row_pitch=x.row_pitch)
    return self.views[key]

  @staticmethod
  def key(x, transpose): return x.id, id(x.offset), x.pitch, x.signature, transpose

  def math(self, x):
    v = self.value(x)
    if not isinstance(x, L1): return v
    key = self.key(v, x.transpose)
    if key in self.invariant_loads: return self.invariant_loads[key]
    if key not in self.loads: self.loads[key] = self.t.load(v, x.transpose)
    return self.loads[key]

  def zero(self, x, dtype=None):
    out = self.t.like(x, "Dst", dtype=dtype or x.dtype)
    return self.t.emit("SFPU", dst=(out,), arg=Lanes("zero"), role=MATH)

  def mma(self, e, acc=None, following=None):
    b_src, a_src = e.src[-2:]
    b_dst, a_dst, bcast = e.opts.get("b_dst", False), e.opts.get("a_dst", False), e.opts.get("bcast", 0)
    left, right = self.math(b_src) if b_dst else self.value(b_src), self.math(a_src) if a_dst else self.value(a_src)
    if acc is None: acc = self.math(e.src[0]) if len(e.src) == 3 else self.zero(e.dst)
    if e.op == "mma":
      if left.shape[-1] != 16 or right.shape[-2] != 16: raise ValueError("matmul contracts groups of 16 elements")
      if acc.faces != left.faces * right.faces or acc.rows != left.rows: raise ValueError("matmul shape mismatch")
    elif bcast == 0 and not (acc.tiles == left.tiles == right.tiles): raise ValueError("elwmul expects matching full faces")
    elif bcast and (acc.tiles != right.tiles or left.faces not in (1, right.faces)): raise ValueError("elwmul broadcast shape mismatch")
    operands = (("B", left, False, b_dst), ("A", right, e.opts["T"], a_dst))
    # Load the resident operand first so the changing operand can stream.
    if not (a_dst or b_dst) and isinstance(following, Expr) and following.op in ("mma", "elwmul"):
      if self.key(e.src[-1], e.opts["T"]) == self.key(following.src[-1], following.opts["T"]): operands = operands[::-1]
    decisions = []
    for bank, x, trans, from_dst in operands:
      if from_dst:
        self.held[bank] = None, self.t.to_src(x, bank)
        decisions.append(f"movd2{bank.lower()} from {x}")
        continue
      key = self.key(x, trans)
      if bank in self.held and self.held[bank][0] == key: action = "held"
      else:
        action = "re-unpacked" if bank in self.held else "unpacked"
        self.held[bank] = key, self.t.unpack(x, bank, trans)
      decisions.append(f"{action} Src{bank} from {x}")
    args = acc, self.held["B"][1], self.held["A"][1]
    result = self.t.emit("FPU", args, (self.t.like(acc),), Matrix("mma" if e.op == "mma" else "mul", e.opts["fidelity"], bcast), MATH)
    self.notes.append(f"{result} = {e.op}, {', '.join(decisions)}")
    return result

  def barrier(self):
    self.loads.clear()
    self.held.clear()

  def _outer_val(self, v):
    if not isinstance(v, Val): return True
    if v.op in ("iter", "state", "result"): return v.arg in self.indices
    if v.op == "load_l1" and isinstance(v.arg, Value): return v.arg.id in self.values and self._outer_val(v.src[0])
    return all(self._outer_val(s) for s in v.src)

  @staticmethod
  def _fpu_bcast(e) -> bool:
    s0, out, row, col = e.src[0], e.dst, e.opts["row"], e.opts["col"]
    return (isinstance(s0, L1) and not s0.transpose and not s0.valid and s0.faces <= 4 and col in (None, 0)
            and (out.rows == 16 or row is None) and s0.dtype in (dtypes.bf16, dtypes.f16, dtypes.fp8e4m3, dtypes.bfp8, dtypes.bfp4))

  @staticmethod
  def _fpu_reduce(e) -> bool:
    s0, kind, over = e.src[0], e.opts["kind"], e.opts["over"]
    if over not in ("rows", None) or not isinstance(s0, L1) or s0.transpose or s0.valid or s0.rows != 16 or s0.faces > 4: return False
    return s0.dtype in ((dtypes.bf16, dtypes.bfp8, dtypes.bfp4) if kind == "max" else (dtypes.bf16, dtypes.bfp8, dtypes.bfp4, dtypes.fp8e4m3))

  def _hoist_loads(self, loop):
    """Hoist loop-invariant L1 -> Dst unpacks before `loop` when Dst has headroom."""
    if loop.bound.vmax <= 1: return {}
    mutated = set(self.writes(loop))
    for e in _effects(loop.body):
      if isinstance(e, Expr) and e.op in ("store_l1", "l1_copy") and isinstance(to := e.opts.get("to"), L1): mutated.add(to.id)
    cands, seen_nodes, other_faces = {}, set(), sum(x.faces for x in loop.initial if isinstance(x, MathOps))
    def visit_node(nid):
      if nid in seen_nodes or nid not in self.nodes: return
      seen_nodes.add(nid)
      ne = self.nodes[nid]
      if ne.op in ("mma", "elwadd", "elwsub", "elwmul"): return
      if (ne.op == "bcast" and self._fpu_bcast(ne)) or (ne.op == "reduce" and self._fpu_reduce(ne)): return
      for x in ne.src:
        if isinstance(x, L1): add_cand(x)
        elif isinstance(x, Math) and x.id in self.nodes: visit_node(x.id)
    def add_cand(x):
      if x.id in self.values and x.id not in mutated and self._outer_val(x.offset):
        v = self.value(x)
        if (k := self.key(v, x.transpose)) not in self.invariant_loads: cands.setdefault(k, x)
    def scan(body, top=True):
      nonlocal other_faces
      for e in body:
        if isinstance(e, Branch):
          other_faces += 1
          continue
        if isinstance(e, Loop):
          other_faces += sum(x.faces for x in e.initial if isinstance(x, MathOps))
          scan(e.body, False)
          continue
        if e.op == "read": other_faces += 2 * e.dst.faces
        elif top and e.op in ("pack", "next"):
          for x in e.src:
            if isinstance(x, L1): add_cand(x)
            elif isinstance(x, Math) and x.id in self.nodes: visit_node(x.id)
    scan(loop.body)
    if not cands: return {}
    hoisted, used = {}, sum(r.faces for r in self.invariant_loads.values())
    for k, x in sorted(cands.items(), key=lambda kv: (kv[1].faces, kv[1].id)):
      if (other_faces == 0 and used + x.faces <= DST_F32_FACES) or (used + x.faces + other_faces <= DST_F32_FACES - 4):
        hoisted[k] = self.math(x)
        used += x.faces
    return hoisted

  def loop(self, loop):
    self.t.origin = loop.origin
    def scalars(xs): return tuple(self.scalar(x) for x in xs if isinstance(x, Val))
    def bind(xs, refs, kind):
      refs, slots = iter(refs), count()
      for x in xs:
        if isinstance(x, Val): self.indices[x.arg] = register(kind, (r.opener, next(slots)))
        else: self.values[x.id] = next(refs)
    hoisted = self._hoist_loads(loop)
    states, taken = [], set()
    for x in loop.initial:
      if isinstance(x, Val): continue
      v = self.math(x)
      # Each zero may be folded into its own FPU op.
      if v.id in taken and x.id in self.nodes and self.nodes[x.id].op == "zero": v = self.zero(x)
      taken.add(v.id)
      states.append(v)
    initial = scalars(loop.initial)
    r = self.t.begin("RANGE", self.scalar(loop.bound), states)
    self.indices[loop.index.arg] = r.index
    bind(loop.arguments, self.t.ops[r.opener].dst, "state")
    if initial or loop.test is not None:
      r = replace(r, scalars=initial, test=self.scalar(loop.test))
      self.t.ops[r.opener] = replace(self.t.ops[r.opener], arg=r)
    self.invariant_loads.update(hoisted)
    self.block(loop.body, loop.scope)
    updates = tuple(self.math(x) for x in loop.backedge if not isinstance(x, Val))
    for k in hoisted: self.invariant_loads.pop(k, None)
    if any(x.signature != y.signature for x, y in zip(states, updates, strict=True)):
      raise TypeError("loop carry update must match shape, dtype, face and validity")
    self.t.origin = loop.origin
    results = self.t.close(replace(r, scalars=scalars(loop.backedge)) if initial else r, updates)
    del self.indices[loop.index.arg]
    for x in loop.arguments:
      if isinstance(x, Val): del self.indices[x.arg]
    bind(loop.results, results, "result")
    self.barrier()

  def branch(self, b):
    if (pred := self.scalar(b.pred)).vmin == pred.vmax:
      if pred.vmin: self.block(b.taken, b.scopes[0])
      elif b.other is not None: self.block(b.other, b.scopes[1])
      return
    r = self.t.begin("IF", pred)
    self.block(b.taken, b.scopes[0])
    if b.other is not None:
      self.t.close(r, other=True)
      self.block(b.other, b.scopes[1])
    self.t.close(r)
    self.barrier()

  def select(self, e, arms):
    pred, x, y = self.scalar(e.src[0]), e.src[1], e.src[2]
    def arm(i):
      self.barrier()
      self.emit(arms[i])
      return self.math((x, y)[i])
    if pred.vmin == pred.vmax: return arm(int(not pred.vmin))
    r = self.t.begin("IF", pred)
    self.t.close(r, (arm(0),), other=True)
    result, = self.t.close(r, (arm(1),))
    self.barrier()
    return result

  def expr(self, e, following):
    t, src, out, kw = self.t, e.src, e.dst, e.opts
    match e.op:
      case "dram" | "l1": return t.allocate(out, **kw)
      case "barrier": return t.barrier(self.scalar(kw["group"]))
      case "channel":
        port = replace(kw["port"], peer=self.scalar(kw["port"].peer))
        ring = self.value(src[0])
        t.written_l1.add(ring.id)
        if isinstance(port, Push): return t.emit("COMM", (self.value(src[1]),), (ring,), port, NCRISC)
        return t.emit("COMM", (ring,), (t.like(out, depth=None),), port, BRISC)
      case "read" | "multicast" | "send" | "gather" | "exchange" | "remote_read" | "route" | "l1_copy":
        if isinstance(kw.get("to"), L1): self.barrier()
        return t.move(e.op, self.value(src[0]), **{k: self.value(v) for k, v in kw.items()})
      case "write": t.write(*map(self.value, src))
      case "store_l1":
        t.store(self.value(kw["to"]), *map(self.scalar, src))
        self.barrier()
      case "dst":
        if kw.get("via_srca") or kw.get("via_srcb"): return t.load(self.value(src[0]), src[0].transpose, kw.get("via_srca", False), kw.get("via_srcb", False))
        return self.math(src[0])
      case "pack":
        result = t.pack(self.math(src[0]), **{k: self.value(v) for k, v in kw.items()})
        if kw["to"] is not None: self.barrier()
        return result
      case "stack": return t.emit("SFPU", tuple(map(self.math, src)), (t.like(out, "Dst"),), Stack(), MATH)
      case "elwadd" | "elwsub":
        b = t.to_src(self.math(src[0]), "B") if kw.get("b_dst") else t.unpack(self.value(src[0]), "B")
        a = t.to_src(self.math(src[1]), "A") if kw.get("a_dst") else t.unpack(self.value(src[1]), "A", kw["T"])
        args = (b, a) if e.op == "elwadd" else (a, b)
        return t.emit("FPU", args, (t.like(out, "Dst"),), Matrix(e.op[3:], 1, kw.get("bcast", 0)), MATH)
      case "zero": return self.zero(out)
      case "splat": return t.emit("SFPU", (), (t.like(out, "Dst"),), Scalar(self.scalar(src[0])), MATH)
      case "mma" | "elwmul": return self.mma(e, following=following)
      case "reduce":
        if self._fpu_reduce(e):
          r = t.reduce_fpu(self.value(src[0]), kw["kind"])
          return t.reduce(r, kw["kind"], None) if kw["over"] is None else r
        return t.reduce(self.math(src[0]), **kw)
      case "shuffle": return t.emit("SFPU", (self.math(src[0]),), (t.like(out, "Dst"),), kw["shuffle"], MATH)
      case "bcast":
        if self._fpu_bcast(e): return t.bcast_fpu(self.value(src[0]), out, **kw)
        return t.broadcast(self.math(src[0]), out, **kw)
      case "lane":
        xs = tuple(map(self.math, src))
        if not xs: return t.emit("SFPU", (), (t.like(out, "Dst"),), Lanes(kw["expr"]), MATH)
        if kw["expr"] is not None: return t.lane(xs, kw["expr"])
        t.pin(xs[0])
        return xs[0]
      case _: raise ValueError(f"unknown authored op {e.op}")

  def need(self, xs, everything=False):
    """Lower the deferred reads up to the last one these operands need, in program order."""
    ids = set(_l1_ids(xs))
    last = len(self.deferred) if everything else max((i + 1 for i, e in enumerate(self.deferred) if e.dst.id in ids), default=0)
    reads, self.deferred[:last] = self.deferred[:last], []
    for e in reads: self.effect(e)

  def effect(self, e):
    self.t.origin = e.origin
    result = self.expr(e, None)
    if e.dst is not None and (e.op != "pack" or e.opts["to"] is None): self.values[e.dst.id] = result

  def block(self, body, scope):
    """Lower the effects of one block in order. Before each, emit the math it needs that is not emitted yet, the pending
    reads of an L1 buffer it overwrites, and the lane math later effects need that can share a pass with that math.

    A read is lowered where its value is first needed, and never after the next other effect or into a region: movement
    keeps its order, and math that does not need the read runs before it. The backend hands a read's value to the unpacker
    together with every read issued before it, so a read issued early would delay the math that needs only earlier ones."""
    self.barrier()
    outer, self.deferred = getattr(self, "deferred", []), []
    for i, e in enumerate(body):
      if isinstance(e, Expr) and e.op == "read":
        self.deferred.append(e)
        continue
      group = self.pending(self.roots(e), scope)
      for b, at in self.writes(e).items():
        group |= self.pending([n for n, s in self.scopes.items() if s == scope and n not in self.values and n in self.users
                               and self.nodes[n].seq < at and b in self.reads(n)], scope)
      if group: self.emit(group | self.companions(group, body[i:], scope))
      self.need((), everything=True)
      if isinstance(e, Loop): self.loop(e)
      elif isinstance(e, Branch): self.branch(e)
      elif e.op != "next":
        self.held.clear()
        self.effect(e)
    self.need((), everything=True)
    self.deferred = outer

  def run(self):
    t, ap = self.t, self.ap
    for x in ap.inputs:
      self.values[x.id] = ref = t.like(x, row_major=x.row_major)
      t.inputs.append(ref)
    self.block(ap.body, 0)
    result = tuple(map(self.value, ap.outputs))
    outputs, updates = t.returns(result)
    p = KernelProgram(ap.name, ap.grid, ap.cores, tuple(t.inputs), outputs, tuple(t.ops), params=ap.params, updates=updates,
                      scratch=tuple(t.scratch_l1.values()), return_count=len(result), lowering_notes=tuple(self.notes))
    return _fit(p, t)


# Probe selection and coalescing, but keep only edits to the trace. In
# particular, never hand selected plans or placement copies to the verifier.
def _lane_passes(selected):
  """The trace lane ops each selected SFPU pass covers, keyed by the id of every member."""
  by_id = {o.id: o for o in selected.trace.ops}
  passes = [[by_id[i] for i in o.arg.members] for o in selected.ops if o.kind == "SFPU" and getattr(o.arg, "members", ())]
  return {o.id: group for group in passes for o in group}


def _split_pass(p, group, reason):
  """Cut a pass in two after its middle operation: the first half keeps the pass, the rest becomes a new one."""
  cut = (len(group) - 1) // 2
  fresh = 1 + max((o.arg.group for o in p.ops if isinstance(o.arg, Lanes) and o.arg.group is not None), default=-1)
  later = {o.id for o in group[cut + 1:]}
  ops = tuple(replace(o, arg=replace(o.arg, group=fresh)) if o.id in later else o for o in p.ops)
  cut = group[cut]
  note = f"auto-split SFPU at {cut.dst[0]} ({reason})"
  return replace(p, ops=ops, lowering_notes=(*p.lowering_notes, note))


def _pressure(selected, reloads):
  """First-fit Dst intervals, with exactly the backend's join copies and aliases."""
  ops, groups = lower._coalesce(selected)
  idx = ProgramIndex(ops)
  spans, required = {}, []
  for i, o in enumerate(ops):
    need = set()
    for x in (*o.dst, *o.src):
      if x.space != "Dst": continue
      key = groups.get(x.id, x.id)
      need.add(key)
      span = spans.setdefault(key, [i, i, x.faces, o.scope])
      span[1] = max(i, span[1], *(idx.ends[l] for l in o.scope if l in idx.loops and l not in span[3]))
    # Loop arguments remain resident across backedges. An arm's parallel
    # copies must also fit alongside the other results of that join.
    need.update(groups[x.id] for l in o.scope if l in idx.loops for x in idx.by_id[l].dst)
    if o.id < 0 and o.scope and (arm := opener_of(o.scope[-1])) in idx.branches:
      need.update(groups.get(x.id, x.id) for x in idx.end_ops[arm].dst)
    required.append(need)
  active = {}
  for key, (i, end, size, _) in spans.items():
    active = {k: slot for k, slot in active.items() if slot[2] >= i}
    at = 0
    for lo, hi, _ in sorted(active.values()):
      if at < hi and lo < at + size: at = hi
    if at + size > DST_F32_FACES:
      # A copy inserted by coalescing belongs to the next real instruction.
      op = next(o for o in ops[i:] if o.id >= 0)
      if ops[i].id < 0 and op.kind in ("END", "ELSE") and op.arg.opener in idx.branches: return op, None
      candidates = {k: x for o in ops[:i] for x in o.dst if (k := groups.get(x.id, x.id)) in active and k not in required[i]
                    and x.id >= 0 and x.id not in reloads and x.dtype is dtypes.f32 and not x.valid}
      choices = []
      def reads(sequence, loop=None):
        for user in sequence:
          for x in user.src:
            k = groups.get(x.id, x.id)
            if k in candidates and candidates[k].id == x.id and loop not in x.scope:
              choices.append(candidates.pop(k))
      reads(ops[i:])
      # A loop-invariant value read earlier in this trip still has its
      # next use on the backedge, even when there is no later textual use.
      for l in reversed(ops[i].scope):
        if l in idx.loops: reads(ops[idx.pos[l]:i], l)
      if choices: return op, choices[-1]
      raise ValueError(f"{op.origin}: Dst cannot fit the simultaneous operands of {op.kind}")
    active[key] = at, at + size, end


def _renumber(p, ops):
  """Inserting ops shifts region ids. Preserve reference identity for fusion and UIR."""
  ids = {o.id: i for i, o in enumerate(ops) if o.kind in ("RANGE", "IF")}
  refs = {}
  def scope(s): return tuple(ids[k] if k >= 0 else ~ids[~k] for k in s)
  def remap(x):
    if isinstance(x, tuple): return tuple(map(remap, x))
    if isinstance(x, MemRef):
      if id(x) not in refs: refs[id(x)] = replace(x, scope=scope(x.scope), offset=remap(x.offset))
      return refs[id(x)]
    if isinstance(x, Val):
      if x.op in ("state", "result"): arg = (ids[x.arg[0]], x.arg[1])
      else: arg = ids[x.arg] if x.op == "index" else remap(x.arg)
      return node(x.op, remap(x.src), arg, x.vmin, x.vmax)
    if isinstance(x, Region): return Region(ids[x.opener], remap(x.bound), remap(x.index), remap(x.scalars), remap(x.test))
    if isinstance(x, (Pack, Scalar, Gather, Send, Multicast, Store, RemoteRead, Barrier, Port)):
      return replace(x, **{f.name: remap(getattr(x, f.name)) for f in fields(x)})
    return x
  result = tuple(Op(i, o.kind, remap(o.src), remap(o.dst), remap(o.arg), o.role, o.origin, scope(o.scope)) for i, o in enumerate(ops))
  return replace(p, ops=result, inputs=remap(p.inputs), outputs=remap(p.outputs), scratch=remap(p.scratch))


def _spill_join(p, op, t):
  """Let both arms pack the widest result to one scratch slot before closing."""
  idx = ProgramIndex(p.ops)
  end = idx.end_ops[op.arg.opener]
  slot = max(range(len(end.dst)), key=lambda i: end.dst[i].faces)
  x = end.dst[slot]
  buf = t.like(x, "L1", scope=end.scope)
  def omit(xs): return xs[:slot] + xs[slot+1:]
  ops = []
  for o in p.ops:
    if o.kind not in ("ELSE", "END") or o.arg.opener != end.arg.opener:
      ops.append(o)
      continue
    arm = o.arg.opener if o.kind == "ELSE" else ~o.arg.opener
    ops.append(Op(-1, "PACK", (o.src[slot],), (buf,), Pack(), PACK, o.origin, o.scope + (arm,)))
    ops.append(replace(o, src=omit(o.src), dst=omit(o.dst)))
    if o is end: ops.append(Op(-1, "UNPACK", (buf,), (x,), "unpack", UNPACK, o.origin, o.scope))
  note = f"auto-spilled {x} ({x.faces} face{'s' if x.faces != 1 else ''}) to L1 {buf} across branch join"
  return _renumber(replace(p, scratch=(*p.scratch, buf), lowering_notes=(*p.lowering_notes, note)), ops)


def _spill(p, x, t, passes):
  """Pack once and reload in the consuming arm, before its fused lane pass."""
  buf, idx = t.like(x, "L1", scope=x.scope), ProgramIndex(p.ops)
  starts = {i: group[0].id for i, group in passes.items()}
  definition = next(o.id for o in p.ops if any(v.id == x.id for v in o.dst))
  before, replacements = {}, {}
  for user in idx.users[x.id]:
    scope = user.scope + ((user.arg.opener if user.kind == "ELSE" or user.arg.opener in idx.loops else ~user.arg.opener,)
                          if user.kind in ("ELSE", "END") else ())
    start = max(definition + 1, starts.get(user.id, user.id))
    if start not in before: before[start] = t.like(x, scope=scope)
    replacements[user.id] = before[start]
  ops = []
  for o in p.ops:
    if (y := before.get(o.id)) is not None: ops.append(Op(-1, "UNPACK", (buf,), (y,), "unpack", UNPACK, o.origin, y.scope))
    if (y := replacements.get(o.id)) is not None:
      o = replace(o, src=tuple(v if v.id != x.id else (y if v is x else replace(v, id=y.id, scope=y.scope)) for v in o.src))
    ops.append(o)
    if o.id == definition: ops.append(Op(-1, "PACK", (x,), (buf,), Pack(), PACK, o.origin, x.scope))
  note = f"auto-spilled {x} ({x.faces} face{'s' if x.faces != 1 else ''}) to L1 {buf}"
  return _renumber(replace(p, lowering_notes=(*p.lowering_notes, note)), ops)


def _hoist(p):
  """Once the passes are decided, move a broadcast or reduction up to the pass boundary after its last input. The passes
  stay what they are. Only the run they were chosen in is cut where the value is already complete."""
  ops = list(p.ops)
  for i, o in enumerate(ops):
    if o.kind != "SFPU" or isinstance(o.arg, Lanes) or not o.src or any(x.space != "Dst" for x in o.src): continue
    srcs, j = {x.id for x in o.src}, i
    while j and isinstance(ops[j-1].arg, Lanes) and ops[j-1].scope == o.scope and not srcs & {x.id for x in ops[j-1].dst}: j -= 1
    while 0 < j < i and isinstance(ops[j-1].arg, Lanes) and ops[j-1].arg.group is not None and ops[j-1].arg.group == ops[j].arg.group: j += 1
    if j < i: ops[j:i+1] = [replace(x, id=k) for k, x in enumerate((o, *ops[j:i]), j)]
  return replace(p, ops=tuple(ops))


def _fit(p, t):
  # Decide the SFPU passes first and write them into the trace, each one contiguous. Spills then go between passes.
  p = _hoist(lower.fuse(p))
  # Small graphs fit even without aliasing. They need no instruction
  # selection until the image or precision cache actually misses.
  if sum(x.faces for o in p.ops for x in o.dst if x.space == "Dst") <= min(8, DST_F32_FACES): return p
  reloads = set()
  while True:
    selected = lower.select(replace(p, trace=p))
    passes = _lane_passes(selected)
    # A long reduction can use few LRegs yet need all its inputs resident in
    # Dst. Split that pass before spilling, so its reloads can fit as well.
    if (grp := next((g for op in selected.ops if op.kind == "SFPU" and len({x.id for x in op.src}) > 8
                     and len(g := passes.get(op.arg.members[-1], ()) if getattr(op.arg, "members", ()) else ()) > 1), None)):
      p = _split_pass(p, grp, "Dst operands")
      continue
    if (overflow := _pressure(selected, reloads)) is None: return p
    (op, victim), start = overflow, t.next_id
    p = _spill_join(p, op, t) if victim is None else _spill(p, victim, t, passes)
    reloads.update(range(start, t.next_id))


def lower_authored(ap: AuthoredProgram) -> KernelProgram: return _Lower(ap).run()


def _launch(k, args, kwargs, run):
  if (graph := _capture.get()) is not None: return run(graph)
  graph = Queue()
  graph._eager = True
  result = run(graph)
  graph.compile().run(wait=True)
  return result


def _card(cores, buffers):
  card = cores.card if isinstance(cores, Workers) else None
  for b in buffers:
    if isinstance(b, Buffer) and b.mem is not None:
      if card is not None and card is not b.card: raise ValueError("kernel inputs and workers must share a device")
      card = b.card
  return card


class _Launch:
  """Shared offline inspection and launch methods for `Kernel` and `BuiltKernel`."""
  def lower(self, *args: Any, grid: Grid | None = None, to: str = "emit", **scalars: Any) -> KernelProgram: ...
  def compile(self, *args: Any, **kw: Any) -> Program:
    """Compile and return the worker binary `Program`."""
    return self.lower(*args, **kw).binary  # type: ignore[return-value]  # noqa: A003
  def precision(self, *args: Any, **kw: Any) -> KernelReport:
    """Return the offline `KernelReport` auditing hardware precision and quirks."""
    return self.lower(*args, to="select", **kw).precision()
  def cycles(self, *args: Any, params: dict[str, int] | None = None, **kw: Any) -> float:
    """Predict device cycles offline using the P150 GNN simulator."""
    return self.lower(*args, to="place", **kw).cycles(params=params)
  def __call__(self, *args: Any, **scalars: Any) -> Any:
    """Launch this kernel eagerly (or record it into the active `@bh.jit`/`Queue.capture` queue) and return its output buffer(s)."""
    return _launch(self, args, scalars, lambda graph: self._enqueue(graph, args, scalars, False))
  def enqueue(self, graph: Queue, /, *args: Any, timed: bool = False, **scalars: Any) -> Any:
    """Enqueue this kernel onto an explicit `Queue`."""
    return self._enqueue(graph, args, scalars, timed)
  def _enqueue(self, graph: Queue, args: tuple[Any, ...], scalars: dict[str, Any], timed: bool) -> Any: ...


class BuiltKernel(_Launch):
  """A concrete specialization: positional input buffers, keyword launch scalars.

  There is no Python function to re-trace or introspect. Pass None for an input
  the builder received as None; it is not part of the launch ABI.
  """
  def __init__(self, ap: AuthoredProgram, workers: int | Workers | None):
    self.authored, self.cores, self.__name__ = ap, workers, ap.name
    self.trace = lower_authored(ap)
    self._cache: dict[tuple[str, int], KernelProgram] = {}

  def _inputs(self, args: tuple[Any, ...]) -> list[Any]:
    bufs, p = [b for b in args if b is not None], self.trace
    if len(bufs) != len(p.inputs): raise TypeError(f"{self.__name__}: expected {len(p.inputs)} input buffers, got {len(bufs)}")
    for x, b in zip(p.inputs, bufs):
      if not isinstance(b, Buffer): continue
      if b.replace(cores=None, mem=None).key != x.buffer().key: raise TypeError("graph input layout mismatch")
      if b.core_mask is not None and b.core_mask & ((1 << p.cores) - 1) != (1 << p.cores) - 1: raise ValueError("missing L1 workers")
    return bufs

  def lower(self, *args: Any, grid: Grid | None = None, to: str = "emit", **scalars: Any) -> KernelProgram:
    """Lower this built kernel to stage `to` (`'trace'`, `'select'`, `'place'`, `'streams'`, or `'emit'`)."""
    p = self.trace
    if grid is not None and grid != p.grid: raise ValueError("grid differs from the built graph")
    if scalars.keys() - {n for n, _, _ in p.params}: raise TypeError(f"{self.__name__}: unknown launch scalars {sorted(scalars)}")
    if args:
      card = _card(self.cores, self._inputs(args))
      if card is not None and card.grid != p.grid: raise ValueError("grid does not match the selected device")
      p = replace(p, l1_limit=min(card.l1_limits[:p.cores]) if card is not None else L1_END)
    if not TT_KERNEL_CACHE or VIZ or DEBUG or to == "trace": return p.lower(to)
    key = to, p.l1_limit
    if key not in self._cache: self._cache[key] = cached_emit(p) if to == "emit" else p.lower(to)
    return self._cache[key]

  def _enqueue(self, graph, args, scalars, timed):
    ins = self._inputs(args)
    if not graph._eager and (graph._offline or any(isinstance(b, Buffer) and b.mem is None for b in ins)):
      graph._offline = True
      p = self.lower(*args, grid=graph.grid, to=graph._stage, **scalars)
      upd = dict(p.updates)
      out = []
      for i, x in enumerate(p.outputs):
        if i in upd: out.append(ins[upd[i]])
        elif x.space == "L1":
          b = x.buffer().replace(cores=(1 << p.cores) - 1)
          graph.l1_floor -= round_up(max(64, b.nbytes), 64)
          out.append(b)
        else: out.append(x.buffer())
      graph._exec_offline(p, ins, out, timed=timed)
      return p.result(out)
    if any(not isinstance(b, Buffer) or b.mem is None for b in ins): raise TypeError("launch expects live input buffers")
    card = _card(self.cores, ins) or get_card()
    p = self.lower(*args, grid=card.grid, **scalars)
    values = []
    for name, lo, hi in p.params:  # checked before anything is allocated or sent
      if name not in scalars: raise TypeError(f"{self.__name__}: missing launch scalar {name!r}")
      if isinstance(v := scalars[name], Param):
        b = (max(lo, v.bounds[0]), min(hi, v.bounds[1])) if v.bounds is not None else (lo, hi)
        values.append(replace(v, bounds=b))
      elif isinstance(v, Variable):
        if v.val is None: values.append(Param(v.name, "i", bounds=(max(lo, v.vmin), min(hi, v.vmax))))
        elif not lo <= v.val <= hi: raise ValueError(f"param {name}={v.val!r} outside [{lo}, {hi}]")
        else: values.append(v.val)
      elif hasattr(v, "unbind"):
        _, uval = v.unbind()
        if not lo <= uval <= hi: raise ValueError(f"param {name}={uval!r} outside [{lo}, {hi}]")
        values.append(uval)
      elif type(v) is not int or not lo <= v <= hi: raise ValueError(f"param {name}={v!r} outside [{lo}, {hi}]")
      else: values.append(v)
    upd = dict(p.updates)
    out = tuple(ins[upd[i]] if i in upd else (Buffer.l1(x.buffer(), device=card, cores=(1 << p.cores) - 1)
                if x.space == "L1" else graph._empty(x.buffer(), device=card)) for i, x in enumerate(p.outputs))
    reads, writes = [x.mem for x in ins], [x.mem for x in out]
    graph.exec(card, p.binary, reads + writes + values, reads=reads, writes=writes, timed=timed, _kernel=p)
    return p.result(out)


_builds: dict[tuple, BuiltKernel] = {}


def _layout(s): return s.replace(cores=None, mem=None).key if isinstance(s, Buffer) else s


class Kernel(_Launch):
  """fn(g, *inputs, **options) bound to workers and static options.

  Every Kernel with the same function, workers, options, grid, input layouts
  and Param bounds shares one build, so k = bh.kernel(fn, cores=n, x=1) is
  cheap to write inline at a call site.
  """
  def __init__(self, fn: Callable[..., Any], cores: int | Workers | None = None, **options: Any):
    self.fn, self.cores, self.options, self.__name__ = fn, cores, options, fn.__name__
    for k, v in options.items():
      try: hash(v)
      except TypeError: raise TypeError(f"{fn.__name__}: option {k}={v!r} is not hashable") from None
    self._key = fn, cores, tuple(sorted(options.items()))

  def specialize(self, **options: Any) -> Kernel:
    """Bind compile-time options. Launch scalars remain keyword arguments of the resulting kernel."""
    return Kernel(self.fn, self.cores, **(self.options | options))

  def build(self, *inputs: Any, grid: Grid | None = None, **scalars: Any) -> BuiltKernel:
    """Trace this kernel for `inputs` (live `Buffer`s or offline descriptors) and return a cached `BuiltKernel`."""
    bounds = tuple(sorted((k, v.bounds) for k, v in scalars.items() if isinstance(v, (Param, Variable)) and v.bounds is not None))
    if grid is None and (card := _card(self.cores, inputs)) is not None: grid = card.grid
    grid, _ = launch_config(grid, self.cores)
    captured = specialization(self.fn) if getattr(self.fn, "__closure__", None) else ()
    key = (*self._key, grid, tuple(map(_layout, inputs)), bounds, captured)
    cache = TT_KERNEL_CACHE and captured is not None
    if (built := _builds.get(key) if cache else None) is None:
      def trace(need, exact):
        g = Graph(self.fn.__name__, grid=grid, cores=self.cores, bounds=need, exact=exact)
        return g, self.fn(g, *(None if s is None else g._input(s) for s in inputs), **self.options)
      # A param that indexes buffers takes the bounds its indices need. Trace until they settle, then once more without clamps.
      need = dict(bounds)
      for _ in range(8):
        g, result = trace(need, False)
        if not g.narrow: break
        for k, (lo, hi) in g.narrow.items(): need[k] = (max(lo, need[k][0]), min(hi, need[k][1])) if k in need else (lo, hi)
      if g.provisional: g, result = trace(need, True)
      built = g._build(*(() if result is None else result if isinstance(result, tuple) else (result,)))
      if cache: _builds[key] = built
    return built

  def lower(self, *inputs: Any, grid: Grid | None = None, to: str = "emit", **scalars: Any) -> KernelProgram:
    """Trace and lower this kernel to stage `to` (`'trace'`, `'select'`, `'place'`, `'streams'`, or `'emit'`)."""
    built = self.build(*inputs, grid=grid, **scalars)
    live = all(s is None or isinstance(s, Buffer) for s in inputs)
    return built.lower(*(inputs if live else ()), grid=grid, to=to, **scalars)

  def _enqueue(self, graph: Queue, args: tuple[Any, ...], scalars: dict[str, Any], timed: bool) -> Any:
    if not graph._eager and (graph._offline or any(isinstance(b, Buffer) and b.mem is None for b in args)):
      return self.build(*args, grid=graph.grid, **scalars)._enqueue(graph, args, scalars, timed)
    card = _card(self.cores, args) or get_card()
    return self.build(*args, grid=card.grid, **scalars)._enqueue(graph, args, scalars, timed)


@overload
def kernel(fn: Callable[..., Any], *, cores: int | Workers | None = None, **options: Any) -> Kernel: ...
@overload
def kernel(fn: None = None, *, cores: int | Workers | None = None, **options: Any) -> Callable[[Callable[..., Any]], Kernel]: ...
def kernel(fn: Callable[..., Any] | None = None, *, cores: int | Workers | None = None, **options: Any) -> Kernel | Callable[[Callable[..., Any]], Kernel]:
  """Bind a builder fn(g, *inputs, **options) to workers and static options. Call it with buffers and keyword scalars."""
  return (lambda f: Kernel(f, cores, **options)) if fn is None else Kernel(fn, cores, **options)


def build_kernel(fn: Callable[..., Any], *inputs: Any, grid: Grid | None = None,
                 cores: int | Workers | None = None, **options: Any) -> BuiltKernel:
  """Call fn(g, *handles, **options) once and bind its returned outputs. An input passed as None reaches fn as None."""
  return Kernel(fn, cores, **options).build(*inputs, grid=grid)
