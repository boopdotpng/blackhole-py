"""Frontend kernel DSL: author movement in program order and math as lazy expressions over local tiles.

A block orders effects: reads, writes, packs, collectives, regions, and `carry.next`.
Math is a hash-consed DAG of pure nodes belonging to the block where it was written.
Lowering (in `trace.py` / `lower.py`) emits only nodes reached by effects.
"""
from __future__ import annotations

import operator, sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import reduce
from itertools import count
from math import prod
from typing import Any, Callable, Iterator, Mapping, Sequence, Self, TYPE_CHECKING, cast, overload

from tinygrad.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import DEBUG, VIZ, round_up
from tinybh.runtime.abi import L1_END, Program
from tinybh.runtime.buffer import ROW_MAJOR, TILED, Buffer, Layout, _shape_dtype, split_shape
from tinybh.runtime.card import Workers
from tinybh.runtime.cluster import get_card
from tinybh.runtime.graph import Param, Queue, _capture, _var_info
from tinybh.runtime.grid import Grid, launch_config
from . import TT_KERNEL_CACHE, cache_put, cached_emit, sfpu, specialization
from .ir import (
  ALU, KernelProgram, MemRef, Pop, Port, Push, Shuffle, Val, has_state, load_refs, node, param,
  state as register, val,
)

if TYPE_CHECKING:
  from tinybh.verify.precision import KernelReport
  from .trace import CoreGroup

rows, cols = "rows", "cols"
MATH_APPROX = ("recip", "exp", "exp2", "rsqrt", "sigmoid", "silu", "tanh", "gelu")
MATH_EXACT = ("log2", "sqrt")


def _allocation(shape, dtype, layout=None) -> Buffer:
  if isinstance(shape, MemRef): shape = shape.buffer()
  if isinstance(shape, Buffer):
    if layout is not None and layout is not shape.layout:
      return Buffer(shape.shape, dtype or shape.dtype, space=shape.space, layout=layout)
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
  """Authored effect or pure math node recorded inside a `Graph` block."""
  op: str
  src: tuple
  dst: Value | None
  opts: dict
  origin: str
  seq: int = 0  # program order, across effects and pure nodes


@dataclass(eq=False)
class Loop:
  """Authored counted or `while` device loop with carried tile/scalar state."""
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
  hint: tuple[str, tuple[Any, ...]] | None = None


@dataclass(eq=False)
class Branch:
  """Authored per-worker conditional (`g.when` / `g.otherwise`) effect block."""
  pred: Val
  taken: list[Expr | Loop | Branch]
  scopes: list[int]
  other: list[Expr | Loop | Branch] | None = None


@dataclass(frozen=True)
class AuthoredProgram:
  """High-level traced kernel representation produced by `Graph._build` before lowering to IR."""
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
  guard_scope: tuple[int, ...] = ()

  @property
  def id(self) -> int:  # noqa: A003
    """Unique graph-local `MemRef` identifier."""
    return self.ref.id
  @property
  def space(self) -> str:
    """Storage space name (`'DRAM'`, `'L1'`, `'Dst'`, or `'Free'`)."""
    return self.ref.space
  @property
  def tiles(self) -> tuple[int, ...]:
    """Tile/face grid dimensions of this value."""
    return self.ref.tiles
  @property
  def dtype(self) -> DType:
    """Element data type of this value."""
    return self.ref.dtype
  @property
  def shape(self) -> tuple[int, ...]:
    """Logical element shape `(..., H, W)` of this value."""
    return self.ref.shape
  @property
  def rows(self) -> int:
    """Height in rows of each hardware face (1, 2, 4, 8, or 16)."""
    return self.ref.rows
  @property
  def face(self) -> tuple[int, int]:
    """Single hardware face shape `(rows, 16)`."""
    return self.ref.face
  @property
  def faces(self) -> int:
    """Total number of faces in this value."""
    return self.ref.faces
  @property
  def nbytes(self) -> int:
    """Total byte footprint of this value in storage."""
    return self.ref.nbytes
  @property
  def valid(self) -> tuple[int, int] | None:
    """Optional unpadded valid `(rows, cols)` extent within the trailing face grid."""
    return self.ref.valid
  @property
  def row_major(self) -> bool:
    """Whether this value uses row-major storage layout."""
    return self.ref.row_major
  @property
  def offset(self) -> Val:
    """Symbolic face offset relative to the base allocation."""
    return self.ref.offset
  @property
  def pitch(self) -> int:
    """Face stride between consecutive sliced elements."""
    return self.ref.pitch
  @property
  def row_pitch(self) -> int:
    """Row stride in faces for pitched 2D DRAM slices (0 if contiguous)."""
    return self.ref.row_pitch
  @property
  def block(self) -> tuple[int, int] | None:
    """Optional logical `(H, W)` block shape."""
    return self.ref.block
  @property
  def signature(self) -> tuple[Any, ...]:
    """Layout/type compatibility signature tuple."""
    return self.ref.signature

  def __repr__(self) -> str: return f"{type(self).__name__}<{self.dtype.name}>{self.shape}"

  def __bool__(self) -> bool: raise TypeError("use g.when(pred) or pred.where(a, b) with symbolic values")

  def __getitem__(self, key: Any) -> Self:
    """Slice leading block dimensions using ints, slices, `Val`s, or `Span`s (never elements inside a face)."""
    if key is Ellipsis: return self
    g = self.g
    assert g is not None
    ref, guarded = g._index(self.ref, key)
    scope = g._scope_stack if guarded else self.guard_scope
    if self.guard_scope and len(self.guard_scope) > len(scope): scope = self.guard_scope
    return replace(self, ref=ref, guard_scope=scope)

  def __iter__(self) -> Iterator[Self]:
    if len(self.shape) <= 2: raise TypeError("iteration requires a leading dimension")
    return (self[i] for i in range(self.shape[0]))

  def __setitem__(self, key: Any, x: Any) -> None:
    g = self.g
    assert g is not None
    dst = self[key]
    x = _Accumulate(g._bind(x.value)) if isinstance(x, _Accumulate) else g._bind(x)
    if isinstance(x, _Accumulate):
      if dst.dtype is dtypes.f16:
        raise ValueError("FP16 Pack_L1_Acc can produce NaNs on Blackhole. Use explicit .pack(to=..., add=...) to opt in")
      if not isinstance(dst, L1): raise TypeError("pack destination must be a contiguous L1 output or scratch buffer")
      x.value.pack(to=dst, add=g._accumulate(dst))
    elif isinstance(dst, L1):
      if self.id in g._shared and isinstance(x, L1) and x.dtype is dst.dtype and x.row_major == dst.row_major and not x.transpose: x.l1_copy(to=dst)
      else: x.pack(to=dst)
    elif isinstance(dst, DRAM):
      dst.write(x)
    else: raise TypeError("math values are immutable")

  def view(self, *shape: int) -> Self:
    """Zero-copy reshape of contiguous leading/face axes without moving bytes."""
    if self.pitch != 1 or self.row_pitch: raise ValueError("view needs contiguous storage")
    s = self.ref.buffer().view(*shape)
    if s.layout is ROW_MAJOR: tiles, rows, block = split_shape(s.shape)
    else:
      assert s.face is not None
      tiles, rows, block = s.tiles, s.face[0], s.block
    if isinstance(self, Math) and self.rows != rows: raise ValueError("a math view must preserve face height")
    if self.rows % rows and (self.offset.op != "const" or self.offset.arg * self.rows % rows):
      raise ValueError("view changes the alignment of a slice")
    offset = self.offset if self.rows == rows else self.offset * self.rows // rows
    return replace(self, ref=replace(self.ref, tiles=tiles, rows=rows, block=block, offset=offset))


class Memory(Value):
  """A DRAM or L1 buffer handle inside a kernel `Graph`."""
  g: Graph
  def mcast(self, *, to: CoreGroup | None = None, root: tuple[Val | int, Val | int] | None = None,
            noc: int | None = None, depth: int | None = None) -> L1:
    """Multicast this DRAM or L1 block across a group of workers into each participant's L1.

    All participating workers must agree on group, root, and shape.

    Args:
      to: Target `CoreGroup` (`g.core.all`, `g.core.row`, `g.core.col`, or `g.rect(...)`). Defaults to `g.core.all`.
      root: Optional `(x, y)` override for the multicast root worker.
      noc: Optional NoC index (`0` or `1`) override.
      depth: Optional L1 ring depth (`None` auto-sizes up to 8; `1` disables double-buffering).

    Returns:
      An `L1` handle representing the received block on every participating worker.
    """
    return self.g._move("multicast", self, to=to, root=root, noc=noc, depth=depth)


class DRAM(Memory):
  """A DRAM buffer handle inside a kernel `Graph`."""
  def read(self, *, depth: int | None = None) -> L1:
    """Stream this DRAM slice into worker L1 via BRISC NoC DMA.

    Args:
      depth: L1 ring buffer depth. `None` auto-sizes up to 8 slots for BRISC/TRISC pipelining;
        pass `depth=1` when L1 budget is tight.

    Returns:
      An `L1` handle for the streamed slice.
    """
    return self.g._move("read", self, depth=depth)
  def write(self, x: Any, *, depth: int | None = None) -> None:
    """Pack (if needed) and stream `x` out to this DRAM slice via NCRISC NoC DMA.

    Equivalent to `out[i] = x` when indexed.

    Args:
      x: `L1` or `Math` expression to write. `Math` values (or mismatched dtypes/layouts) are packed into an
        L1 output ring first.
      depth: Output L1 ring depth when packing is required (`None` auto-sizes up to 8; `1` disables ring buffering).
    """
    x = self.g._bind(x)
    if isinstance(x, Math) or x.transpose or x.dtype is not self.dtype or x.row_major != self.row_major:
      x = x.pack(self.dtype, layout=ROW_MAJOR if self.row_major else TILED, depth=depth)
    elif depth is not None:
      raise ValueError("write(depth=...) applies only when packing into a fresh L1 output ring; set depth= on read()/pack() directly")
    self.g._emit("write", (x, self))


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
    """Elementwise select on this lane predicate.

    Args:
      x: Value selected where predicate is nonzero/true.
      y: Value selected where predicate is zero/false.

    Returns:
      `Math` expression with selected elements on the SFPU.
    """
    return _lane("where", self, x, y)
  def maximum(self, other: Any) -> Math:
    """Elementwise maximum `max(self, other)` on the SFPU."""
    return _lane("maximum", self, other)
  def minimum(self, other: Any) -> Math:
    """Elementwise minimum `min(self, other)` on the SFPU."""
    return _lane("minimum", self, other)
  def cast(self, dtype: DType) -> Math:
    """Convert lane elements to `dtype` on the SFPU.

    Args:
      dtype: Target dtype (e.g. `dtypes.f32`, `dtypes.i32`, `dtypes.u32`, `dtypes.bf16`).
    """
    return _lane("cast", self, dtype)
  def bitcast(self, dtype: DType) -> Math:
    """Reinterpret the raw 32-bit lane bit pattern as `dtype` without numeric conversion."""
    return _lane("bitcast", self, dtype)
  def trunc(self) -> Math:
    """Round floating-point elements toward zero to integer values on the SFPU."""
    return _lane("trunc", self)
  def stoch_round(self, dtype: DType, *, shift: int = 0) -> Math:
    """Stochastically round lanes on the SFPU using the hardware PRNG (`SFPSTOCHRND`).

    Args:
      dtype: Target narrow format — for FP32 inputs: `f16`, `bf16`, `u8`, `i8`, `u16`, `i16`;
        for I32 inputs: `u8`, `i8`.
      shift: Right-shift amount (`0..31`) applied before rounding I32 inputs.
    """
    return _lane("stoch_round", self, dtype, shift=shift)
  @staticmethod
  def _select(p: Any, x: Any, y: Any) -> Any: return _select(p, x, y)


class MathOps(_LaneOps, Value):
  """Lazy pure math over local tiles using tinygrad-style method names.

  Nothing executes where an expression is written; lowering emits only nodes reachable from an effect
  (`out[i] = ...`, `.pack(...)`, `carry.next(...)`). Consecutive SFPU lane operations auto-fuse into
  single-pass register sequences.

  Supports Python operators `+`, `-`, `*`, `/`, `-x`, `abs(x)`, comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`),
  bitwise ops (`&`, `|`, `^`, `~`, `<<`, `>>`), and FPU matrix multiplication `a @ b`.
  """
  def __radd__(self, x: Any) -> Math: return self if type(x) is int and x == 0 else self + x  # type: ignore[return-value]

  def sum(self, over: str | None = None) -> Math:
    """Reduce elements by summation on the FPU/SFPU.

    Args:
      over: Reduction axis:
        - `bh.cols`: reduce across the 16 columns of each face (row sums, repeated across columns).
        - `bh.rows`: reduce across face rows (1 row per face).
        - `None`: full reduction to a `(1, 16)` face total.
    """
    return _reduce("sum", self, over)
  def max(self, over: str | None = None) -> Math:
    """Reduce elements by maximum on the FPU/SFPU.

    Args:
      over: Reduction axis: `bh.cols` (row max), `bh.rows` (column max), or `None` (full `(1, 16)` max).
    """
    return _reduce("max", self, over)

  def _shuffle(self, kind: str, *args: Any) -> Math:
    if self.valid: raise ValueError("shuffle expects unpadded faces")
    if kind in ("sort_step", "rotate_pairs") and _dtype(self) is not dtypes.f32: raise TypeError(f"{kind} expects floating-point data")
    return _math("shuffle", (self,), self.shape, _dtype(self), shuffle=Shuffle(kind, *args))

  def swap_adjacent(self) -> Math:
    """Swap adjacent column pairs `2k <-> 2k + 1` within every unpadded face."""
    return self._shuffle("swap_adjacent")
  def shift_cols(self, by: int = 1) -> Math:
    """Shift columns inside each face, filling vacated lanes with zero.

    Args:
      by: Positive shifts right; negative shifts left.
    """
    return self._shuffle("shift_cols", by)
  def shift_rows(self, by: int = 1) -> Math:
    """Shift rows inside each face, filling vacated rows with zero.

    Args:
      by: Positive shifts down; negative shifts up.
    """
    return self._shuffle("shift_rows", by)

  def rope(self, cos: MathOps, sin: MathOps) -> Math:
    """Apply interleaved rotary positional embedding (`x * cos + rotate_pairs(x) * sin`).

    Args:
      cos: Cosine tensor with each frequency repeated across column pairs `(2k, 2k + 1)`.
      sin: Sine tensor with each frequency repeated across column pairs `(2k, 2k + 1)`.
    """
    return self * cos + self._shuffle("rotate_pairs") * sin

  def sort_step(self, distance: int, size: int = 16, *, descending: bool = False) -> Math:
    """Execute one row-wise bitonic compare-exchange stage across each 16-column face.

    Args:
      distance: Partner column offset (`j ^ distance`).
      size: Bitonic subsequence width over which sort direction alternates.
      descending: Reverse sort order when `True`.
    """
    return self._shuffle("sort_step", distance, size, descending)

  def sort(self, *, descending: bool = False) -> Math:
    """Sort each 16-column face row using all ten bitonic compare-exchange stages.

    Args:
      descending: Sort from largest to smallest when `True`.
    """
    return cast(Math, reduce(lambda x, sd: x.sort_step(sd[1], sd[0], descending=descending),
                             ((1 << s, 1 << d) for s in range(1, 5) for d in range(s - 1, -1, -1)), self))

  def bcast(self, *, row: int | None = None, col: int | None = None) -> Math:
    """Broadcast a row, column, or single scalar element across each hardware face.

    Args:
      row: Source row index (`0..15`) to replicate vertically across all rows.
      col: Source column index (`0..15`) to replicate horizontally across all 16 columns.
    """
    shape = self.shape if row is None else (*self.shape[:-2], max(self.shape[-2], 16), self.shape[-1])
    return _math("bcast", (self,), shape, _dtype(self), row=row, col=col)

  def to_src(self) -> Src:
    """Transfer this FP32 Dst value directly into SrcA/SrcB (`MOVD2A`/`MOVD2B`) without an L1 round-trip.

    Note:
      Hardware `MOVD2A`/`MOVD2B` truncates FP32 (23-bit mantissa) to TF32 (10-bit mantissa).
    """
    if _dtype(self) is not dtypes.f32: raise TypeError("to_src requires FP32 math")
    return Src(self)

  def matmul(self: MathOps | Src, other: L1 | Src, *, T: bool = False, fidelity: int | None = None) -> Math:  # noqa: N803
    """Compute the FPU matrix product `self @ other` into FP32 Dst registers.

    Writing `acc + a @ b` (including inside a `g.loop(..., carry=...)`) fuses into in-place `MVMUL` accumulation.

    Args:
      other: Right-hand `L1` (or `.to_src()`) operand. May be transposed via `.T` or `T=True`.
      T: Transpose `other` on unpack (cannot be combined with `.to_src()`).
      fidelity: Math fidelity phases (`1..4`). Defaults to exact for the input dtypes
        (`bf16`: 3, `f16`/`tf32`: 4, `bfp8`: 2, `bfp4`: 1).

    Returns:
      FP32 `Math` result in Dst.
    """
    b_dst, a_dst = isinstance(self, Src), isinstance(other, Src)
    lval: Any = self.value if isinstance(self, Src) else self
    rval: Any = other.value if isinstance(other, Src) else other
    if not isinstance(lval, (L1, MathOps) if b_dst else L1) or not isinstance(rval, (L1, MathOps) if a_dst else L1) or (not b_dst and lval.transpose):
      raise TypeError("matmul multiplies L1 values: pack math operands first, and transpose only the right one")
    rtrans = False if a_dst else (T ^ rval.transpose)
    if a_dst and T: raise ValueError("MOVD2A cannot transpose on load; transpose in L1 or use SFPU")
    shape = (*lval.shape[:-2], *rval.shape[:-2], lval.shape[-2], rval.shape[-1])
    return _math("mma", (lval, rval), shape, T=rtrans, fidelity=fidelity, b_dst=b_dst, a_dst=a_dst)
  def __matmul__(self, other: L1 | Src) -> Math: return self.matmul(other)

  def _elementwise(self: MathOps | Src, name: str, other: Any, *, bcast: str | None = None, **opts: Any) -> Math:
    _BCAST = {None: 0, "none": 0, "col": 1, "row": 2, "scalar": 3}
    if bcast not in _BCAST: raise ValueError(f"unknown bcast {bcast!r}; expected None, 'row', 'col' or 'scalar'")
    def unwrap(v, bc):
      if isinstance(v, Src): return v.value, True, v._bcast or bc, False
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
      if r_bc or l_t: b_v, b_dst, bc, a_v, a_dst, a_t = rs, r_dst, r_bc, ls, l_dst, l_t
      else: b_v, b_dst, bc, a_v, a_dst, a_t = ls, l_dst, l_bc, rs, r_dst, r_t
      if (l_t and l_bc) or (r_t and r_bc): raise ValueError(f"{name} cannot transpose and broadcast the same operand")
    if a_t and a_v.rows != 16: raise ValueError(f"{name} transpose requires full 16-row faces")
    if bc == 0:
      if a_v.shape != b_v.shape: raise ValueError(f"{name} expects matching shapes")
    else:
      if b_v.faces not in (1, a_v.faces): raise ValueError(f"{name} broadcast expects 1 face or matching face count")
      if bc == 1 and b_v.rows != a_v.rows: raise ValueError(f"{name} col broadcast expects matching face height on SrcB")
      if bc in (2, 3) and b_v.rows not in (1, a_v.rows, 16): raise ValueError(f"{name} row/scalar broadcast expects 1-row or matching SrcB")
    return _math(name, (b_v, a_v), a_v.shape, T=a_t, bcast=bc, b_dst=b_dst, a_dst=a_dst, **opts)

  def elwadd(self, other: L1 | Src | Math, *, bcast: str | None = None) -> Math:
    """FPU elementwise sum `self + other` over L1 (or `.to_src()`) faces into Dst.

    Runs at dual-bank FPU throughput (~236 B/cyc). Supports `.T` on one `16x16` operand and hardware
    broadcast on SrcB. For full FP32 precision without TF32 truncation, use `+` (SFPU) instead.

    Args:
      other: Matching `L1`, `.to_src()`, or broadcasted operand.
      bcast: Optional SrcB broadcast mode: `'row'`, `'col'`, `'scalar'`, or `None`.
    """
    return self._elementwise("elwadd", other, bcast=bcast)

  def elwsub(self, other: L1 | Src | Math, *, bcast: str | None = None) -> Math:
    """FPU elementwise difference `self - other` over L1 (or `.to_src()`) faces into Dst.

    Only `self` (SrcA) may be transposed (`.T`); only `other` (SrcB) may broadcast.

    Args:
      other: Matching `L1`, `.to_src()`, or broadcasted operand.
      bcast: Optional SrcB broadcast mode: `'row'`, `'col'`, `'scalar'`, or `None`.
    """
    return self._elementwise("elwsub", other, bcast=bcast)

  def elwmul(self, other: L1 | Src | Math, *, fidelity: int | None = None, bcast: str | None = None) -> Math:
    """FPU elementwise product `self * other` over L1 (or `.to_src()`) faces into Dst.

    Supports `acc + a.elwmul(b)` accumulation, `.T` on SrcA, and hardware broadcast on SrcB.

    Args:
      other: Matching `L1`, `.to_src()`, or broadcasted operand.
      fidelity: Optional fidelity phase count (`1..4`).
      bcast: Optional SrcB broadcast mode: `'row'`, `'col'`, `'scalar'`, or `None`.
    """
    return self._elementwise("elwmul", other, fidelity=fidelity, bcast=bcast)

  def pack(self, dtype: DType | None = None, *, to: L1 | None = None, add: bool | Val | None = None,
           round: bool | None = None, relu: bool | float = False, mask: tuple[int, int] | None = None,  # noqa: A002
           fill: float = 0, layout: Layout | None = None, depth: int | None = None) -> L1:
    """Pack a Dst math expression into L1 SRAM via TRISC2.

    Args:
      dtype: Output L1 element dtype (defaults to the destination's or expression's dtype).
      to: Existing `L1` scratch/output slice to write into; allocates a fresh L1 slot if `None`.
      add: Enable hardware `Pack_L1_Acc` accumulation (`True`, `False`, or dynamic `Val` predicate).
        Avoid `Pack_L1_Acc` with FP16 due to Blackhole's underflow-saturation hardware quirk.
      round: Override BF16 round-to-nearest-even behavior before packing.
      relu: Apply hardware packer ReLU (`True` clamps negatives to `0`; a positive `float` clamps to `[0, relu]`).
      mask: Optional `(h, w)` hardware edge mask filling elements outside `[0..h) x [0..w)` with `fill`.
      fill: Fill value used outside `mask` (`0` or `-inf`).
      layout: `bh.TILED` (default) or `bh.ROW_MAJOR` for contiguous row-major output strips.
      depth: Output L1 ring depth when writing to DRAM (`None` auto-sizes up to 8; `1` disables ring buffering).

    Returns:
      The packed `L1` handle.
    """
    if (g := to.g if to is not None else self.g) is None:
      raise TypeError(f"{self!r} is in no graph yet: combine it with a graph value, or pack it to a buffer")
    x = g._bind(self)
    lay = (ROW_MAJOR if to is not None and to.row_major else TILED) if layout is None else layout
    if to is not None: out = to
    else:
      if lay is ROW_MAJOR and len(x.tiles) == 1 and (x.block is None or x.block == (x.rows, 16)):
        out_spec = (x.rows, 16 * x.faces)
      elif mask is not None and x.valid is not None and len(x.tiles) >= 2:
        out_spec = (*x.tiles[:-2], x.tiles[-2] * x.rows, x.tiles[-1] * 16)
      else:
        out_spec = x.ref if x.valid is not None else x.shape
      out = g._new(L1, out_spec, dtype or _dtype(x), layout=lay, depth=depth)
    return g._emit("pack", (x,), out, dtype=dtype, to=to, add=add, round=round, relu=relu, mask=mask, fill=fill, layout=layout, depth=depth)

  def dram(self, dtype: DType | None = None, *, round: bool | None = None, relu: bool | float = False,  # noqa: A002
           mask: tuple[int, int] | None = None, fill: float = 0, layout: Layout | None = None) -> DRAM:
    """Allocate a DRAM output matching this value, pack (if needed) and write to it, and return the DRAM handle (top-level only)."""
    if self.g is None:
      raise TypeError(f"{self!r} is in no graph yet: combine it with a graph value, or write it to a DRAM buffer")
    cur_lay = ROW_MAJOR if self.row_major else TILED
    raw_l1 = (isinstance(self, L1) and not self.transpose and dtype in (None, self.dtype)
              and layout in (None, cur_lay) and round is None and relu is False and mask is None and fill == 0)
    src = self if raw_l1 else self.pack(dtype, round=round, relu=relu, mask=mask, fill=fill, layout=layout)
    out = self.g.dram(src)
    out.write(src)
    return out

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
  _bcast: int = 0

  def bcast(self, *, row: int | None = None, col: int | None = None) -> Src:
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
  def dtype(self):
    """Element data type of this lane expression."""
    return self.lane.dtype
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
    """Point-to-point NoC exchange of an L1 block with a peer worker.

    Args:
      to: Logical `(x, y)` destination worker coordinate.
      source: Logical `(x, y)` sender coordinate from which this worker receives (defaults to `to`).
      when: Optional scalar predicate guarding whether this worker sends.
      recv_when: Optional scalar predicate guarding whether this worker receives.
      depth: Optional L1 ring buffer depth.

    Returns:
      The received `L1` block.
    """
    return self.g._move("send", self, to=to, source=source, when=when, recv_when=recv_when, depth=depth)
  def gather(self, *, root: tuple[Val | int, Val | int], at: Val | int, count: int,
             when: Val | int | None = None, root_when: Val | int | None = None, depth: int | None = None) -> L1:
    """Gather `count` L1 blocks from peer workers into `root` at indexed slot `at`.

    Args:
      root: Logical `(x, y)` coordinate of the gathering root worker.
      at: Slot index in `[0, count)` written by this sender.
      count: Total number of gathered blocks (leading dimension of the returned `L1` buffer on `root`).
      when: Optional scalar predicate guarding whether this worker sends.
      root_when: Optional scalar predicate guarding whether this worker acts as a root.
      depth: Optional L1 ring buffer depth.

    Returns:
      An `L1` handle of shape `(count, *self.shape)` populated on `root`.
    """
    return self.g._move("gather", self, root=root, at=at, count=count, when=when, root_when=root_when, depth=depth)
  def exchange(self) -> L1:
    """Swap this L1 block over Ethernet with the paired card's matching worker core."""
    return self.g._move("exchange", self)
  def l1_copy(self, *, to: L1 | None = None, depth: int | None = None) -> L1:
    """Copy raw bytes locally via the NoC, preserving BFP exponents and exact integer bit patterns.

    Args:
      to: Existing `L1` destination (allocates a fresh `L1` slot if `None`).
      depth: Ring depth for fresh copies (`to` must be `None`).
    """
    if to is None: return self.g._move("l1_copy", self, depth=depth)
    if not isinstance(to, L1) or self.transpose or to.transpose: raise TypeError("l1_copy expects L1 buffers")
    if depth is not None: raise ValueError("depth applies only to fresh copies")
    self.g._emit("l1_copy", (self,), to=to)
    return to

  def remote_read(self, peer: Val | int | tuple[Any, Any], *, depth: int | None = None) -> L1:
    """Pull a published `shared=True` L1 block from `peer` after `g.barrier(...)`.

    Args:
      peer: Peer logical worker ID (`0..cores-1`) or `(x, y)` logical coordinate.
      depth: Optional L1 ring depth.

    Returns:
      Local `L1` copy of `peer`'s shared buffer slice.
    """
    return self.g._move("remote_read", self, peer=peer, depth=depth)

  def route(self, *, to_core: Val | int, capacity: int, group: CoreGroup | None = None) -> tuple[L1, Val]:
    """Data-dependent MoE-style dispatch: route one block to `to_core` into a bounded per-worker inbox.

    Args:
      to_core: Destination logical worker ID for this worker's block.
      capacity: Maximum number of accepted blocks in each worker's inbox.
      group: Optional `CoreGroup` participating in the route (defaults to all workers).

    Returns:
      Tuple `(inbox, count)` where `inbox` has shape `(capacity, *self.shape)` and `count` is a `Val`
      in `[0, min(capacity, cores)]` giving the number of received blocks.
    """
    if type(capacity) is not int or capacity <= 0: raise ValueError("route capacity must be a positive integer")
    count = self.g.l1((1, 16), dtypes.i32)
    inbox = self.g._move("route", self, to_core=to_core, capacity=capacity, group=group, counter=count)
    return inbox, node("load_l1", (val(0),), count, 0, min(capacity, self.g.cores))

  def _word(self, index: Val | int) -> Val:
    self.g._check_guard(self)
    if self.dtype not in (dtypes.i32, dtypes.u32): raise TypeError("scalar expects an i32/u32 L1 tile")
    if self.transpose or self.row_major or self.pitch != 1: raise TypeError("scalar expects a contiguous tiled L1 value")
    limit = self.faces * self.rows * 16
    raw = val(index)
    idx, _ = self.g._fit(raw, limit - 1)
    if idx.vmin < 0 or idx.vmax >= limit:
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
  def __init__(self, values: dict[str, Any], g: Graph):
    self._values, self._g = values, g
    self._next: tuple[Any, ...] | None = None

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
    self._g._emit("next", self._next)


# **** math without a builder: graph nodes where a graph value takes part, free values where none does ****

def _graph(xs):
  for x in xs:
    if isinstance(x, Value) and x.g is not None: return x.g
    if isinstance(x, (tuple, list)) and (g := _graph(x)) is not None: return g
  return None


def _math(op, src, shape, dtype=dtypes.f32, **opts) -> Any:
  if (g := _graph(src)) is not None: return g._math(op, tuple(g._bind(x, lanes=op == "lane") for x in src), shape, dtype, **opts)
  s = _allocation(shape, dtype, TILED)
  assert s.face is not None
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
    if name == "stoch_round" and inputs: expr = expr.cast(dtypes.f32 if dtypes.is_float(expr.dtype) else dtypes.i32)
    if expr is lanes[0]: return args[0]
  if isinstance(expr, tuple):
    like = max(inputs, key=lambda x: x.faces) if inputs else None
    return tuple(Lane(e) if like is None else _math("lane", inputs, like.ref if like.valid else like.shape, e.dtype, expr=e) for e in expr)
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


@dataclass(frozen=True)
class _Guard:
  """A scalar predicate and a lane predicate: (kt == qt) & (bh.lane_row() < bh.lane_col())."""
  scalar: Val
  lane: _LaneOps

  def where(self, x, y): return self.scalar.where(self.lane.where(x, y), y)


def zeros(*shape: Any, dtype: DType | None = None) -> Free:
  """Pure zero-filled Dst tile expression of `shape` and `dtype` (accepts `(16, 16)` or `16, 16`)."""
  s, dt = _shape_dtype(shape, dtype)
  return _math("zero", (), s, dt or dtypes.f32)
def full(shape: tuple[int, ...] | int | Buffer | Value, value: int | float | bool | MathOps | Lane, dtype: DType = dtypes.f32) -> MathOps:
  """Pure constant-filled Dst tile expression of `shape` and `dtype`."""
  if type(value) not in (int, float, bool): return zeros(shape, dtype) + value
  assert isinstance(value, (int, float, bool))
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


_SFPU_INTRINSICS = ("arecip", "divp2", "exexp", "exman", "fold_rows", "lut6", "maximum", "minimum", "mul24", "ror8", "setexp", "transpose4", "where")


class Sfpu:
  """Allowlisted user-facing SFPU hardware intrinsics, exposed as `bh.sfpu`.

  Each method operates lazily on Dst `Math` or shapeless `Lane` expressions and fuses cleanly with
  ordinary `+`, `-`, `*`, and `.where()` expressions into a single SFPU pass.
  """
  def __dir__(self) -> list[str]: return list(_SFPU_INTRINSICS)

  def arecip(self, x: MathOps | Lane) -> Math:
    """Fast hardware approximate reciprocal `SFPARECIP` (FP32, ~11-bit accuracy)."""
    return _lane("sfpu.arecip", x)
  def divp2(self, x: MathOps | Lane, exp: int) -> Math:
    """Scale FP32 elements by `2**exp` via direct exponent addition (`SFPDIVP2`).

    Args:
      x: FP32 math or lane expression.
      exp: Signed integer exponent shift in `[-128, 127]`.
    """
    return _lane("sfpu.divp2", x, exp)
  def exexp(self, x: MathOps | Lane) -> Math:
    """Extract unbiased FP32 exponent as `i32` (`SFPEXEXP`)."""
    return _lane("sfpu.exexp", x)
  def exman(self, x: MathOps | Lane) -> Math:
    """Extract FP32 mantissa bits as `i32` (`SFPEXMAN`)."""
    return _lane("sfpu.exman", x)
  def fold_rows(self, x: MathOps | Lane, op: str, rows: int = 4) -> Math:
    """Transpose 4-row lane groups (`SFPTRANSP`) and reduce `rows` (`1..4`) with `op` (`'add'`, `'max'`, etc.)."""
    return _lane("sfpu.fold_rows", x, op, rows)
  def lut6(self, x: MathOps | Lane, slopes: Sequence[float], offsets: Sequence[float], cut: int = 3, odd: bool = False) -> Math:
    """6-piece piecewise-linear FP16 LUT (`SFPLUT` / `SFPLUTFP32`).

    Args:
      x: FP32 input expression.
      slopes: Sequence of 3 (or 6) piece slopes.
      offsets: Sequence of 3 (or 6) piece offsets.
      cut: Breakpoint exponent selector (`3` or `4`).
      odd: Mirror odd symmetry across zero when `True`.
    """
    return _lane("sfpu.lut6", x, slopes, offsets, cut, odd)
  def maximum(self, a: MathOps | Lane | float | int, b: MathOps | Lane | float | int) -> Math:
    """Elementwise maximum on the SFPU."""
    return _lane("sfpu.maximum", a, b)
  def minimum(self, a: MathOps | Lane | float | int, b: MathOps | Lane | float | int) -> Math:
    """Elementwise minimum on the SFPU."""
    return _lane("sfpu.minimum", a, b)
  def mul24(self, a: MathOps | Lane, b: MathOps | Lane, *, upper: bool = False) -> Math:
    """24-bit integer multiply (`SFPMUL24`); set `upper=True` for the high 24 bits."""
    return _lane("sfpu.mul24", a, b, upper=upper)
  def ror8(self, x: MathOps | Lane) -> Math:
    """Rotate 32-bit lane values right by 8 bits (`SFPSHFT2`)."""
    return _lane("sfpu.ror8", x)
  def setexp(self, x: MathOps | Lane, e: int) -> Math:
    """Replace FP32 exponent field with biased 8-bit integer `e` (`SFPSETEXP`)."""
    return _lane("sfpu.setexp", x, e)
  def transpose4(self, *xs: MathOps | Lane) -> tuple[Math, ...]:
    """In-register 4x4 lane transpose across 4 or 8 SFPU values (`SFPTRANSP`)."""
    return _lane("sfpu.transpose4", *xs)
  def where(self, cond: MathOps | Lane, t: MathOps | Lane | float | int, f: MathOps | Lane | float | int) -> Math:
    """Elementwise select: returns `t` where `cond` is true, `f` where false."""
    return _lane("sfpu.where", cond, t, f)


_Sfpu = Sfpu
sfpu_ops = Sfpu()


class Graph:
  """Build a concrete worker program. Inputs in declaration order form the launch ABI."""
  def __init__(self, name: str, *, grid: Grid | None = None, cores: int | Workers | None = None,
               bounds: Mapping[str, tuple[int, int]] | None = None, exact: bool = True):
    from .trace import Core
    self.name, self.workers = name, cores
    self.grid, self.cores = launch_config(grid, cores)
    self.core = Core(self.cores, self.grid)
    self.bounds_stack, self._limits, self._ids, self._shared = [], {}, count(), set()
    self.inputs, self.body, self.params, self._bounds = [], [], [], dict(bounds or {})
    self.nodes, self.scopes, self._cons, self._version = {}, {}, {}, Counter()
    self._depth, self._scope, self._scope_stack, self._fresh, self._seq = 0, 0, (), count(1), count()
    self._iterations, self._written, self._allocated, self._val_guards = [], set(), {}, {}
    self.narrow = {}  # param name -> [lo, hi] its indices need. The build traces again with these bounds.
    self.exact, self.provisional = exact, False

  def _check_guard(self, x: Any) -> None:
    if isinstance(x, Value):
      if x.guard_scope and self._scope_stack[:len(x.guard_scope)] != x.guard_scope:
        raise ValueError("slice proved in-bounds inside g.when(...) cannot escape that block")
      self._check_guard(x.offset)
    elif isinstance(x, Val):
      for v in _walk(x):
        if (scopes := self._val_guards.get(id(v))) is not None and not any(self._scope_stack[:len(gs)] == gs for gs in scopes):
          raise ValueError("value proved in-bounds inside g.when(...) cannot escape that block")
        if v.op == "load_l1" and isinstance(v.arg, Value): self._check_guard(v.arg)
    elif isinstance(x, Port):
      self._check_guard(x.peer)
    elif isinstance(x, (tuple, list)):
      for y in x: self._check_guard(y)
    elif isinstance(x, dict):
      for y in x.values(): self._check_guard(y)
    elif hasattr(x, "root") and hasattr(x, "bounds"):
      self._check_guard(x.root)
      self._check_guard(x.bounds)

  def _new(self, cls, shape, dtype=None, layout=None, **kw):
    s = _allocation(shape.ref if isinstance(shape, Value) else shape, dtype, layout)
    row_major = kw.pop("row_major", s.layout is ROW_MAJOR)
    if s.layout is ROW_MAJOR: tiles, rows, block = split_shape(s.shape)
    else:
      assert s.face is not None
      tiles, rows, block = s.tiles, s.face[0], s.block
    return cls(self, MemRef(next(self._ids), cls.__name__, tiles, s.dtype, rows, block=block, valid=s.valid, row_major=row_major, **kw))

  def _input(self, spec, dtype=None):
    if self._depth: raise ValueError("declare inputs outside control flow")
    self.inputs.append(x := self._new(L1 if isinstance(spec, Buffer) and spec.space is AddrSpace.LOCAL else DRAM, spec, dtype))
    return x

  def param(self, name: str, lo: int = -(1 << 31), hi: int = 1 << 31) -> Val:
    """Declare a runtime launch scalar in `[lo, hi)`, passed as a keyword argument (`k(*bufs, name=val)`).

    `@bh.kernel` automatically narrows `[lo, hi)` to every buffer axis indexed by the param, and
    the runtime validates the concrete value on the host before launch.

    Args:
      name: Keyword parameter name used at launch time.
      lo: Inclusive lower bound (signed RV32 integer).
      hi: Exclusive upper bound (signed RV32 integer).

    Returns:
      Symbolic RV32 scalar `Val`.
    """
    if self._depth: raise ValueError("declare params outside control flow")
    if not isinstance(name, str) or any(n == name for n, _, _ in self.params): raise ValueError(f"invalid or duplicate param {name!r}")
    if type(lo) is not int or type(hi) is not int or lo < -(1 << 31) or hi > 1 << 31: raise ValueError("param bounds must be RV32 integers")
    hi -= 1
    if (b := self._bounds.get(name)) is not None: lo, hi = max(lo, b[0]), min(hi, b[1])
    if lo > hi: raise ValueError(f"{name}: empty param bounds [{lo}, {hi}]")
    self.params.append((name, lo, hi))
    if not self.exact and (lo < -_HALF or hi >= _HALF):
      lo, hi, self.provisional = max(lo, -_HALF), min(hi, _HALF - 1), True
    return param(len(self.params) - 1, name, lo, hi)

  def dram(self, *shape: Any, dtype: DType | None = None, layout: Layout | None = None) -> DRAM:
    """Declare a shared DRAM output buffer inside this kernel (accepts `(M, N, 16, 16)` or `M, N, 16, 16`).

    1D shapes (`V` or `(V,)`) automatically use contiguous `1x16` faces (`(1, V)`), matching the
    X280 `sample()` 16-hart RVV fast path (as do `(..., 1, 16)` and `layout=bh.ROW_MAJOR`).
    """
    if self._depth: raise ValueError("declare outputs outside control flow")
    s, dt = _shape_dtype(shape, dtype)
    return self._emit("dram", (), self._new(DRAM, s, dt, layout=layout))

  def l1(self, *shape: Any, dtype: DType | None = None,
         shared: bool = False, layout: Layout | None = None) -> L1:
    """Allocate per-worker L1 SRAM scratch (or persistent output when returned by the kernel)."""
    if shared and self._depth: raise ValueError("declare shared L1 outside control flow")
    s, dt = _shape_dtype(shape, dtype)
    x = self._emit("l1", (), self._new(L1, s, dt, layout=layout), shared=shared)
    if shared: self._shared.add(x.id)
    return x

  def barrier(self, group: CoreGroup | None = None) -> None:
    """Synchronize all workers in `group` and publish initialized `shared=True` L1 buffers as read-only.

    Args:
      group: Target `CoreGroup` (`g.core.all`, `g.core.row`, `g.core.col`, or `g.rect(...)`). Defaults to all workers.
    """
    self._emit("barrier", (), group=group)

  @contextmanager
  def role(self, workers: int | Sequence[int]) -> Iterator[Val]:
    """Restrict execution to a static subset of logical worker IDs.

    Args:
      workers: Single worker ID or sequence of distinct worker IDs (e.g. `g.core[:4]`).

    Yields:
      `Val` giving this worker's dense rank `0..len(workers)-1` within the role.
    """
    from .trace import worker_rank
    ids, cid = self.core.workers(workers), self.core.id
    pred = (cid >= ids[0]) & (cid <= ids[-1]) if ids == tuple(range(ids[0], ids[-1] + 1)) else reduce(operator.or_, (cid == k for k in ids), val(0))
    with self.when(pred): yield worker_rank(cid, ids)

  def channel(self, shape: tuple[int, ...], dtype: DType = dtypes.f32, *, depth: int,
              src: int | Sequence[int], dst: int | Sequence[int]) -> Channel:
    """Create a statically verified, depth-bounded typed FIFO channel between disjoint worker roles.

    Args:
      shape: Block shape transferred per `push`/`pop`.
      dtype: Element dtype of each transferred block.
      depth: Positive FIFO ring depth per `(src, dst)` pair.
      src: Producer worker ID(s).
      dst: Consumer worker ID(s) (must be disjoint from `src`).

    Returns:
      A `Channel` supporting `.push(x, to=...)` and `.pop(from_=...)`.
    """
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
    add = None
    for index, start in self._iterations[self._allocated.get(dst.id, 0):]:
      if index is None: return start > 0
      if not _has(dst.offset, index):
        add = start > 0
        if index.vmax: break
    return add

  def _emit(self, op, src, dst=None, **opts) -> Any:
    for x in (*src, dst, *opts.values()):
      if isinstance(x, Value) and x.g is not self: raise ValueError("value belongs to another graph")
      self._check_guard(x)
    if op == "l1" and dst is not None: self._allocated[dst.id] = len(self._iterations)
    if op in ("pack", "store_l1", "l1_copy"):
      target = opts.get("to") if opts.get("to") is not None else dst
      if target is not None:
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
      self._check_guard(x)
    key = self._scope, op, self._key(src), self._key(opts), self._key(shape), dtype
    if (x := self._cons.get(key)) is None:
      x = self._cons[key] = self._new(Math, shape, dtype, layout=TILED)
      self.nodes[x.id], self.scopes[x.id] = Expr(op, src, x, opts, _origin(), next(self._seq)), self._scope
    return x

  def _key(self, x):
    if isinstance(x, Value):
      r = x.ref
      return type(x), r.id, self._key(r.offset), r.tiles, r.rows, r.block, r.pitch, r.row_pitch, x.transpose, self._version[r.id]
    if isinstance(x, (tuple, list)): return type(x), tuple(map(self._key, x))
    if isinstance(x, dict): return tuple((k, self._key(v)) for k, v in x.items())
    if isinstance(x, Val): return Val, id(x), tuple(self._version[r.id] for r in load_refs(x))
    if isinstance(x, float): return float, x.hex()
    if x is None or isinstance(x, (int, str, DType, Shuffle)): return type(x), x
    if isinstance(x, sfpu.LaneExpr) and is_dataclass(x): return type(x), tuple(self._key(getattr(x, f.name)) for f in fields(x))
    return type(x), id(x)

  def _bind(self, x, lanes=True):
    """Bring free math (bh.zeros, ...) into this graph. A shapeless lane expression only enters as an operand of lane math."""
    if isinstance(x, Free): return self._math(x.op, tuple(self._bind(v, x.op == "lane") for v in x.src), x.shape, x.dtype, **dict(x.opts))
    if isinstance(x, Lane):
      if not lanes: raise TypeError(f"{x} takes its shape from the math it meets: combine it with a value first")
      return x.lane
    if isinstance(x, Value) and x.g is not self: raise ValueError("value belongs to another graph")
    return x

  @staticmethod
  def rect(x, y, w, h, *, root=None, noc: int = 0) -> CoreGroup:
    """Create a `w` by `h` rectangular worker group at `(x, y)` for `mcast` or `barrier`."""
    from .trace import rect
    return rect(x, y, w, h, root=root, noc=noc)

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
          a, b = p.src[0].src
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

  def _index(self, x: MemRef, key) -> tuple[MemRef, bool]:
    """Select leading blocks. The last two dimensions are the elements of one matrix and are never indexed."""
    if x.row_pitch: raise ValueError("consume a pitched DRAM view directly with read()")
    keys = key if isinstance(key, tuple) else (key,)
    if len(keys) > len(x.shape) - 2: raise IndexError("index the leading block dimensions, not elements inside a matrix")
    off, shape, strides, guarded = x.offset, [], [], False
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
      kv, used_guard = self._fit(val(k), n - size)
      guarded = guarded or used_guard
      if kv.vmin < 0 or kv.vmax + size > n:
        if self._within(kv, n - size): guarded = guarded or bool(self.bounds_stack)
        else: raise IndexError(f"axis {i}: {kv} [{kv.vmin},{kv.vmax + size - 1}] outside [0,{n - 1}]")
      off += kv * (x.pitch * prod(x.tiles[i + 1:]))
    pitch = 1 if x.space == "DRAM" else next((s for n, s in reversed(list(zip(shape, strides))) if n > 1), 1)
    breaks = [i for i, n in enumerate(shape) if n > 1 and strides[i] != pitch * prod(shape[i + 1:])]
    if x.space == "DRAM" and breaks == [0] and pitch == 1 and not x.valid:
      return replace(x, tiles=tuple(shape), offset=off, row_pitch=strides[0]), guarded
    if breaks: raise ValueError("expected a uniform face stride")
    if pitch != 1 and (x.space != "L1" or x.row_major):
      raise ValueError("non-contiguous slice requires tiled L1")
    if x.valid and tuple(shape) != x.tiles: raise ValueError("cannot slice padded axes")
    return replace(x, tiles=tuple(shape), offset=off, pitch=pitch), guarded

  def _fit(self, x, hi) -> tuple[Val, bool]:
    """Keep a runtime index in [0, hi]. Returns `(fitted_val, relied_on_bounds_stack)`."""
    self._check_guard(x)
    if x.op == "const" or (x.vmin >= 0 and x.vmax <= hi): return x, False
    if load_refs(x) or has_state(x): return x.clamp(0, hi), False
    params = {id(v): v for v in _walk(x) if v.op == "param"}
    lo_, hi_ = self._refined_bounds(x)
    if (lo_ >= 0 and hi_ <= hi) or self._within(x, hi):
      used_guard = bool(self.bounds_stack) and (x.vmin < 0 or x.vmax > hi)
      if self.exact or not params:
        fitted = node(x.op, x.src, x.arg, max(0, lo_), min(hi, hi_))
        if used_guard: self._val_guards.setdefault(id(fitted), set()).add(self._scope_stack)
        return fitted, used_guard
      self.provisional = True
      return x.clamp(0, hi), used_guard
    if len(params) != 1: return x, False
    (p,) = params.values()
    if (r := _solve(self, x, p, 0 if lo_ < 0 else -_BIG, hi if hi_ > hi else _BIG)) is None: return x, False
    name, (plo, phi) = p.arg[1], self.narrow.get(p.arg[1], (-(1 << 31), (1 << 31) - 1))
    self.narrow[name] = max(plo, r[0]), min(phi, r[1])
    return x.clamp(0, hi), False

  @contextmanager
  def _block(self, body, scope, pred=None):
    outer, self.body, (outer_scope, self._scope), outer_stack = self.body, body, (self._scope, scope), self._scope_stack
    self._scope_stack = outer_stack + (scope,)
    self._depth += 1
    if pred is not None: self.bounds_stack.append(self._constraints(pred))
    try: yield
    finally:
      if pred is not None: self.bounds_stack.pop()
      self._depth -= 1
      self.body, self._scope, self._scope_stack = outer, outer_scope, outer_stack

  def while_loop(self, cond: Callable[..., Val | int] | Val | int, *, max_trips: int,
                 carry: dict[str, Any] | None = None, **carried: Any) -> Iterator[Any]:
    """Emit a bounded `while` device loop testing pure scalar predicate `cond` before each trip.

    Pass loop-carried state directly as keyword args (`g.while_loop(cond, max_trips=8, acc=bh.zeros(16, 16))`).
    """
    if type(max_trips) is not int or max_trips < 1: raise ValueError("max_trips must be a positive static integer")
    if not callable(cond) and not isinstance(cond, (int, Val)): raise TypeError("expected a scalar predicate")
    return self.loop(max_trips, carry=carry, _test=cond, **carried)

  def loop(self, n: Val | int, *, carry: dict[str, Any] | None = None,
           hint: tuple[str, tuple[Any, ...]] | str | None = None, _test: Any = None, **carried: Any) -> Iterator[Any]:
    """Emit a counted device loop for `0..n-1` (safely handles `n == 0`).

    Unlike Python `range(n)` (which unrolls at trace time), `g.loop` emits a real device loop across
    all 5 RISCs so DMA/FPU/SFPU/Pack rings pipeline automatically. Pass loop-carried Dst tiles or
    RV32 scalars directly as keyword args (`for k, s in g.loop(K, acc=bh.zeros(16, 16)):`), update
    once per trip via `s.next(...)`, and read final values on `s.<name>` after the loop.
    """
    n = val(n)
    self._check_guard(n)
    state_map = {**(carry or {}), **carried} if (carry is not None or carried) else None
    values = (state_map or {}).values()
    if any(not isinstance(x, (MathOps, int, Val)) for x in values): raise ValueError("carry expects tiles or RV32 scalars")
    initial = tuple(self._bind(x) if isinstance(x, MathOps) else val(x) for x in values)
    self._check_guard(initial)
    def slot(x, kind): return register(kind, (object(), 0)) if isinstance(x, Val) else self._new(Math, x.shape, _dtype(x))
    args = tuple(slot(x, "state") for x in initial)
    norm_hint = (hint, ()) if isinstance(hint, str) else hint
    loop = Loop(Val("iter", (), object(), 0, max(0, n.vmax - 1)), n, [], initial, args, _origin(), next(self._fresh), hint=norm_hint)
    self.body.append(loop)
    state = Carry(dict(zip(state_map or {}, args)), self)
    self._limits[loop.index.arg] = n
    self._iterations.append((loop.index, loop.index))
    with self._block(loop.body, loop.scope):
      try:
        if _test is not None:
          test = _test if not callable(_test) else _test(loop.index) if state_map is None else _test(loop.index, state)
          if loop.body: raise ValueError("while predicate must be a scalar expression without effects")
          loop.test = val(test)
          self._check_guard(loop.test)
        yield loop.index if state_map is None else (loop.index, state)
      finally:
        self._iterations.pop()
        del self._limits[loop.index.arg]
    if state_map is not None:
      if state._next is None: raise ValueError("missing carry.next(...)")
      if any(not isinstance(y, Val if isinstance(x, Val) else MathOps) for x, y in zip(args, state._next)):
        raise ValueError("invalid carry.next value")
      loop.backedge, loop.results = state._next, tuple(slot(x, "result") for x in args)
      state._values = dict(zip(state_map, loop.results))

  def shard(self, *dims: int) -> Iterator[Any]:
    """Partition `prod(dims)` work items contiguously across all active workers and emit a per-worker loop.

    Args:
      *dims: One or more positive static dimensions to flatten and balance across `g.cores`.

    Yields:
      Scalar `Val` index when one dimension is given, or a tuple of coordinate `Val`s matching `dims`.
    """
    if not dims or any(type(n) is not int or n <= 0 for n in dims): raise ValueError("shard expects positive dimensions")
    q, r = divmod(prod(dims), self.cores)
    cid = self.core.id
    start = cid * q + (cid < r).where(cid, r) if r else cid * q
    for i in self.loop(q + (cid < r) if r else q, hint=("shard", tuple(dims))):
      flat = node((f := start + i).op, f.src, f.arg, 0, prod(dims) - 1) if r else start + i
      yield flat if len(dims) == 1 else tuple(flat // prod(dims[j + 1:]) % n for j, n in enumerate(dims))

  def blocks(self, n: int, size: int, *, first: int | None = None, last: int | None = None) -> Iterator[Span]:
    """Partition `0..n` into `size`-wide `Span` slices (with optional peeled `first`/`last` blocks and remainder).

    Pass the yielded `Span` directly to buffer indexing (`x[blk]`).

    Args:
      n: Total static extent to cover.
      size: Main loop block size.
      first: Optional peeled first block length.
      last: Optional peeled last block length.

    Yields:
      `Span` objects with `.index`, `.start`, `.stop`, `.length`, `.first`, and `.last`.
    """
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
    p = val(pred)
    self._check_guard(p)
    branch = Branch(p, [], [next(self._fresh)])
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
    mem_outputs: tuple[Memory, ...] = (tuple(x for x in outputs if isinstance(x, Memory)) if outputs else
                                       tuple(e.dst for e in self.body if isinstance(e, Expr) and e.op == "dram" and isinstance(e.dst, Memory)))
    return BuiltKernel(AuthoredProgram(self.name, self.grid, self.cores, tuple(self.inputs), mem_outputs, tuple(self.body),
                                       dict(self.nodes), dict(self.scopes), tuple(self.params)), self.workers)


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
  def _emit(self, *args: Any, grid: Grid | None = None, **scalars: Any) -> KernelProgram: ...
  def compile(self, *args: Any, **kw: Any) -> Program:
    """Compile and return the worker binary `Program`."""
    return self._emit(*args, **kw).binary  # type: ignore[return-value]  # noqa: A003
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
    from .trace import lower_authored
    self.authored, self.cores, self.__name__ = ap, workers, ap.name
    self.trace = lower_authored(ap)
    self._cache: dict[tuple[str, int], KernelProgram] = {}

  def _inputs(self, args: tuple[Any, ...]) -> list[Any]:
    bufs, p = [b for b in args if b is not None], self.trace
    if len(bufs) != len(p.inputs): raise TypeError(f"{self.__name__}: expected {len(p.inputs)} input buffers, got {len(bufs)}")
    for x, b in zip(p.inputs, bufs):
      if not isinstance(b, Buffer): continue
      if b.replace(core_mask=None, mem=None).key != x.buffer().key: raise TypeError("graph input layout mismatch")
      if b.core_mask is not None and b.core_mask & ((1 << p.cores) - 1) != (1 << p.cores) - 1: raise ValueError("missing L1 workers")
    return bufs

  def _prepare(self, args: tuple[Any, ...], grid: Grid | None, scalars: dict[str, Any]) -> KernelProgram:
    p = self.trace
    if grid is not None and grid != p.grid: raise ValueError("grid differs from the built graph")
    if scalars.keys() - {n for n, _, _ in p.params}: raise TypeError(f"{self.__name__}: unknown launch scalars {sorted(scalars)}")
    if args:
      card = _card(self.cores, self._inputs(args))
      if card is not None and card.grid != p.grid: raise ValueError("grid does not match the selected device")
      p = replace(p, l1_limit=min(card.l1_limits[:p.cores]) if card is not None else L1_END)
    return p

  def _emit(self, *args: Any, grid: Grid | None = None, **scalars: Any) -> KernelProgram:
    p = self._prepare(args, grid, scalars)
    if not TT_KERNEL_CACHE or VIZ or DEBUG: return p.lower("emit", _runtime=True)
    if (hit := self._cache.get(("emit", p.l1_limit))) is not None: return hit
    key = ("binary", p.l1_limit)
    if key not in self._cache: self._cache[key] = cached_emit(p)
    return self._cache[key]

  def lower(self, *args: Any, grid: Grid | None = None, to: str = "emit", **scalars: Any) -> KernelProgram:
    """Lower this built kernel to stage `to` (`'trace'`, `'select'`, `'place'`, `'streams'`, or `'emit'`)."""
    p = self._prepare(args, grid, scalars)
    if not TT_KERNEL_CACHE or VIZ or DEBUG or to == "trace": return p.lower(to)
    key = to, p.l1_limit
    if key not in self._cache:
      full = p.lower(to)
      self._cache[key] = cache_put(p, full) if to == "emit" else full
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
          b = x.buffer().replace(cores=p.cores)
          graph.l1_floor -= round_up(max(64, b.nbytes), 64)
          out.append(b)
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
        b = (max(lo, v.bounds[0]), min(hi, v.bounds[1])) if v.bounds is not None else (lo, hi)
        values.append(replace(v, bounds=b))
      elif (vi := _var_info(v)) is not None:
        vname, vmin, vmax, uval = vi
        if uval is None: values.append(Param(vname, "i", bounds=(max(lo, vmin), min(hi, vmax))))
        elif not lo <= uval <= hi: raise ValueError(f"param {name}={uval!r} outside [{lo}, {hi}]")
        else: values.append(uval)
      elif type(v) is not int or not lo <= v <= hi: raise ValueError(f"param {name}={v!r} outside [{lo}, {hi}]")
      else: values.append(v)
    upd = dict(p.updates)
    for arg_i in upd.values():
      if p.inputs[arg_i].space == "L1":
        m = ins[arg_i].mem
        for j, other in enumerate(ins):
          if j != arg_i and p.inputs[j].space == "L1" and other.mem is not None:
            if m.addr < other.mem.addr + other.nbytes and other.mem.addr < m.addr + ins[arg_i].nbytes:
              raise ValueError("mutated L1 input cannot alias another L1 input")
    out = tuple(ins[upd[i]] if i in upd else (Buffer.l1(x.buffer(), device=card, cores=p.cores)
                if x.space == "L1" else graph._empty(x.buffer(), device=cast(Any, card))) for i, x in enumerate(p.outputs))
    reads, writes = [x.mem for x in ins], [m for x in out if (m := x.mem) is not None]
    assert p.binary is not None
    graph.exec(card, p.binary, reads + writes + values, reads=reads, writes=writes, timed=timed, _kernel=p, buf_reads=ins, buf_writes=out)
    return p.result(out)


_builds: dict[tuple, BuiltKernel] = {}


def _layout(s): return s.replace(core_mask=None, mem=None).key if isinstance(s, Buffer) else s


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
    bound_list: list[tuple[str, tuple[int, int]]] = []
    for k, v in scalars.items():
      if isinstance(v, Param):
        if v.bounds is not None: bound_list.append((k, v.bounds))
      elif (vi := _var_info(v)) is not None:
        bound_list.append((k, (vi[1], vi[2])))
    bounds = tuple(sorted(bound_list))
    if grid is None and (card := _card(self.cores, inputs)) is not None: grid = card.grid
    grid, _ = launch_config(grid, self.cores)
    captured = specialization(self.fn) if getattr(self.fn, "__closure__", None) else ()
    key = (*self._key, grid, tuple(map(_layout, inputs)), bounds, captured)
    cache = TT_KERNEL_CACHE and captured is not None
    if (built := _builds.get(key) if cache else None) is None:
      def trace(need, exact):
        g = Graph(self.fn.__name__, grid=grid, cores=self.cores, bounds=need, exact=exact)
        return g, self.fn(g, *(None if s is None else g._input(s) for s in inputs), **self.options)
      need = dict(bounds)
      for _ in range(8):
        g, result = trace(need, False)
        if not g.narrow: break
        for k, (lo, hi) in g.narrow.items(): need[k] = (max(lo, need[k][0]), min(hi, need[k][1])) if k in need else (lo, hi)
      if g.provisional: g, result = trace(need, True)
      built = g._build(*(() if result is None else result if isinstance(result, tuple) else (result,)))
      if cache: _builds[key] = built
    return built

  def _emit(self, *inputs: Any, grid: Grid | None = None, **scalars: Any) -> KernelProgram:
    built = self.build(*inputs, grid=grid, **scalars)
    live = all(s is None or isinstance(s, Buffer) for s in inputs)
    return built._emit(*(inputs if live else ()), grid=grid, **scalars)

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
  """Decorator binding a kernel builder `fn(g, *inputs, **options)` to worker cores and static options.

  Call the returned `Kernel` with live `Buffer`s (or offline descriptors for `.lower()` / `.precision()` /
  `.cycles()`) plus any runtime keyword scalars declared via `g.param(...)`.

  Args:
    fn: Builder function taking `(g: Graph, *inputs, **options)` and returning output `DRAM`/`L1` handle(s).
    cores: Active worker count (`int`), `card.all` (`Workers`), or `None` for all workers on the grid.
    **options: Hashable compile-time options forwarded to `fn` (rebindable via `.specialize(...)`).

  Returns:
    A reusable `Kernel` (or decorator if `fn` is omitted).

  ```python exec="true" source="above" result="python"
  import tinybh as bh
  from tinybh import dtypes

  @bh.kernel
  def silu_add(g, x, bias, *, fast=False):
    out = g.dram(x)
    b = bias.read()
    for i in g.shard(x.shape[0]):
      out[i] = (x[i].read() + b).silu(fast=fast)
    return out

  x_spec = bh.Buffer((256, 16, 16), dtypes.bf16)
  b_spec = bh.Buffer((16, 16), dtypes.f32)
  print(silu_add.lower(x_spec, b_spec, to="place").summary())
  print(silu_add.precision(x_spec, b_spec))
  ```
  """
  return (lambda f: Kernel(f, cores, **options)) if fn is None else Kernel(fn, cores, **options)
