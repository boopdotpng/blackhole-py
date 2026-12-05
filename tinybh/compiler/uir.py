"""The UIR: what a @bh.kernel traces into. A tinygrad UOp graph in the form tinygrad hands its codegen (after rangeify):
PARAM / RANGE / SPECIAL / INDEX / STORE / END / REDUCE / AFTER / math, under a SINK. Shapes are logical (unpadded) and
indices are logical element indices; there are no movement ops, no tiles, no padding and no cores in it.

Tiling, padding and placement are the codegen's problem, as in XLA (layouts on shapes, masks only in the per-kernel code):
  - each argument's tiled layout is on the Buffer (Arg.layout), outside the graph. A load gives the tensor's values: a
    bf16 or f32 tensor loads as itself, a block format (bfp8 / bfp4) as its unpacked bf16; where that lands (Src as
    bf16, Dst as f32) is the codegen's choice. Kernel arithmetic is f32, so operands widen where they're computed on
  - a block `x[i, j:j + w]` is two UPCAST ranges (the tile's rows and columns) over logical indices; an edge that
    isn't a whole tile gates the INDEX (`idx.valid(row < R)`), which the codegen turns into nothing (loads: the pad is
    zero), an edge mask (stores) or a select (reductions where zeros are wrong)
  - who reads a shared tensor for a group of cores (Kernel.copy / Kernel.stream with a group) doesn't change what the
    kernel computes, so it's an opt in the SINK's KernelInfo (Share), not a node
A loop-carried `acc += v` becomes REDUCE(v, loop range): `acc += x[i, k:k + n] @ w[k:k + n, j]` over k is one
REDUCE(x * w) over the in-tile K range and the loop range, which the codegen matches to MVMULs."""
from __future__ import annotations
import itertools, math
from dataclasses import dataclass
from tinygrad.dtype import AddrSpace, DType as TDType, dtypes as tdt
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp, graph_rewrite
from tinygrad.uop.symbolic import symbolic
from tinygrad.uop.uir import render_uir
from ..dtype import DType, dtypes
from ..layout import Layout

# ---- storage-only block floats (to upstream into tinygrad/dtype.py) ----

@dataclass(frozen=True, eq=False, repr=False)
class BlockDType(TDType):
  """A storage encoding where `block` values share bits (an exponent), so one value has no size in bytes. Nothing computes
  in it: loading one gives `unpacked` (the unpacker expands it into Src / Dst per its format config), storing one encodes
  blocks. Where the shared exponents sit (per face, per tile) is layout, not format."""
  block: int         # values per block
  block_bytes: int   # bytes per block
  unpacked: TDType
  @property
  def itemsize(self) -> int: raise TypeError(f"{self} is a block format: a value has no size in bytes")
  def __repr__(self) -> str: return f"dtypes.{self.name}"

bfp8_b = BlockDType(-1, 0, "bfp8_b", None, 16, 17, tdt.bfloat16)   # 16 values: 16 sign+7-bit mantissas + one 8-bit exponent
bfp4_b = BlockDType(-1, 0, "bfp4_b", None, 16, 9, tdt.bfloat16)    # 16 values: 16 sign+3-bit mantissas + one 8-bit exponent

TG_DTYPE: dict[DType, TDType] = {dtypes.bf16: tdt.bfloat16, dtypes.fp32: tdt.float32, dtypes.fp16: tdt.half, dtypes.i32: tdt.int32,
                                 dtypes.u32: tdt.uint32, dtypes.u8: tdt.uint8, dtypes.bfp8: bfp8_b, dtypes.bfp4: bfp4_b}

# ---- what the graph doesn't say ----

@dataclass(frozen=True)
class Arg:
  """A kernel argument (PARAM slot `slot`) as the codegen needs it: the graph has the logical shape and value dtype; the
  storage dtype and tiled layout come from the Buffer. layout None: a scalar (u32) argument."""
  name: str; slot: int; dtype: DType; shape: tuple[int, ...]; layout: Layout | None; host: bool = False

@dataclass(frozen=True)
class Group:
  """Cores that share reads: every core of the launch, this core's launch column, or its launch row. The group's first
  core reads and multicasts to the others."""
  name: str
  def __repr__(self) -> str: return self.name

@dataclass(frozen=True)
class Share:
  """Opt: the reads of `target` (("param", slot): every load of an argument; ("local", slot): the fill of an L1 copy) are
  made by one core of `group` ("all", "column", "row") and multicast into every member's L1, through a ring of `slots`
  for a stream."""
  target: tuple[str, int]; group: str; slots: int = 1

@dataclass(frozen=True)
class Fidelity:
  """Opt: the matrix unit's fidelity phases per MVMUL. A phase multiplies 5 bits of SrcA's mantissa by 7 of SrcB's;
  1 (LoFi) is the top bits of each, 2 (HiFi2) adds the rest of SrcA (bf16 weights exact), 3 the rest of SrcB, 4 both
  remainders (exact for bf16). Default 2."""
  phases: int

# ---- values ----

def _size(rng: UOp) -> int: return rng.src[0].arg
def _f32(u: UOp) -> UOp:
  """Kernel arithmetic is f32 (Dst): an operand in another dtype (a loaded bf16) widens exactly where it's computed on."""
  return u if u.dtype == tdt.float32 else u.cast(tdt.float32)

class V:
  """A traced block value: a UOp expression in the ranges `r` (rows) and `c` (columns) of the block it came from, or
  broadcast along a dim whose range is None (a row reduction has no columns, a constant has neither). Combining two
  values renames one's ranges to the other's, so `x[i, a:b] + y[i, c:d]` is elementwise over one set of ranges."""
  __slots__ = ("k", "u", "r", "c")
  def __init__(self, k: Kernel, u: UOp, r: UOp | None = None, c: UOp | None = None): self.k, self.u, self.r, self.c = k, u, r, c
  def __repr__(self) -> str: return f"<V {self.u.op} rows={self.r and _size(self.r)} cols={self.c and _size(self.c)}>"
  def __bool__(self): raise TypeError("a tile value has no truth value on the host")
  def __add__(self, o): return self.k._bin(Ops.ADD, self, o)
  def __radd__(self, o): return self.k._bin(Ops.ADD, o, self)
  def __sub__(self, o): return self.k._bin(Ops.SUB, self, o)
  def __rsub__(self, o): return self.k._bin(Ops.SUB, o, self)
  def __mul__(self, o): return self.k._bin(Ops.MUL, self, o)
  def __rmul__(self, o): return self.k._bin(Ops.MUL, o, self)
  def __truediv__(self, o): return self * self.k.rcp(o) if isinstance(o, (V, View)) else self * (1.0 / o)
  def __neg__(self): return V(self.k, -self.u, self.r, self.c)
  def __matmul__(self, o): raise TypeError("`@` takes tensor blocks (t[i, j:j + w]), not computed values")

class Product:
  """a @ b, not reduced yet: a REDUCE over the shared K range, made when it's used."""
  __slots__ = ("a", "b")
  def __init__(self, a: View, b: View): self.a, self.b = a, b

class View:
  """Tiles [i, i + h) x [j, j + w) of a tensor, not loaded yet. Arithmetic loads it (logical elements, two UPCAST ranges);
  `@` makes a Product."""
  __slots__ = ("t", "i", "j", "h", "w")
  def __init__(self, t: Tensor, i, j, h: int, w: int): self.t, self.i, self.j, self.h, self.w = t, i, j, h, w
  def __repr__(self) -> str: return f"{self.t.name}[{self.i}+{self.h}, {self.j}+{self.w}]"
  def value(self) -> V:
    k, t = self.t.k, self.t
    r, c = k._range(t.layout.rows * self.h, AxisType.UPCAST), k._range(16 * self.w, AxisType.UPCAST)
    return V(k, t.load(t.layout.rows * self.i + r, 16 * self.j + c), r, c)
  @property
  def T(self) -> Transposed: return Transposed(self)
  def __matmul__(self, o: View | Transposed) -> Product: return Product(self, o)
  def __add__(self, o): return self.value() + o
  def __radd__(self, o): return o + self.value()
  def __sub__(self, o): return self.value() - o
  def __rsub__(self, o): return o - self.value()
  def __mul__(self, o): return self.value() * o
  def __rmul__(self, o): return o * self.value()
  def __truediv__(self, o): return self.value() / o
  def __neg__(self): return -self.value()

class Transposed:
  """`w[j, k:k + n].T`: a block used as its transpose, only as the right side of `@` (a weight stored [N, K], as
  tinygrad's nn.Linear stores it: the unpacker transposes it into SrcA)."""
  __slots__ = ("v",)
  def __init__(self, v: View): self.v = v
  def __repr__(self) -> str: return f"{self.v}.T"

class Tensor:
  """A tensor a kernel indexes: an argument (PARAM) or a copy of a region of one in L1 (a LOCAL BUFFER, read after its
  fill). `shape` is logical; `tiles` is the tile grid of its layout (row tiles, column tiles), and indices are tile
  coordinates: for T(8) a tile is 8 rows x 16 columns. `t[i, j:j + w]` is a block of one row of tiles, `t[i, j] = v`
  stores one."""
  __slots__ = ("k", "buf", "name", "shape", "layout", "slot")
  def __init__(self, k: Kernel, buf: UOp, name: str, shape: tuple[int, ...], layout: Layout, slot: tuple[str, int]):
    if len(shape) > 2: raise NotImplementedError(f"{name}: kernels index 1-D and 2-D tensors so far, got {shape}")
    self.k, self.buf, self.name, self.shape, self.layout, self.slot = k, buf, name, tuple(shape), layout, slot
  def __repr__(self) -> str: return f"{self.name}{list(self.shape)}{self.layout}"
  @property
  def rows(self) -> int: return 1 if len(self.shape) == 1 else self.shape[0]
  @property
  def cols(self) -> int: return self.shape[-1]
  @property
  def tiles(self) -> tuple[int, int]: return -(-self.rows // self.layout.rows), -(-self.cols // 16)
  @property
  def dtype(self) -> TDType: return self.buf.dtype

  def _gated(self, row, col) -> UOp:
    """The flat logical index of (row, col), gated where a block can reach past the tensor (a partial last tile)."""
    idx = row * self.cols + col
    conds = ([row < self.rows] if self.rows % self.layout.rows else []) + ([col < self.cols] if self.cols % 16 else [])
    if not conds: return idx if isinstance(idx, UOp) else UOp.const(idx, tdt.weakint)
    return idx.valid(conds[0] & conds[1] if len(conds) == 2 else conds[0])
  def load(self, row, col) -> UOp:
    v = self.buf.index(self._gated(row, col))
    return v.cast(v.dtype.unpacked) if isinstance(v.dtype, BlockDType) else v   # a block format loads as its values (bf16)
  def _slice(self, s, extent: int):
    if not isinstance(s, slice): return s, None
    if s.step not in (None, 1): raise IndexError(f"{self}: slices must be contiguous")
    start, stop = 0 if s.start is None else s.start, extent if s.stop is None else s.stop
    w = stop - start
    if isinstance(w, UOp):   # j:j + w with j a device value: the width is the constant w
      if stop.op is Ops.ADD and stop.src[0] is start and stop.src[1].op is Ops.CONST: w = stop.src[1].arg
      else: raise IndexError(f"{self}: a slice needs a compile-time width (j:j + w)")
    return start, w
  def _index(self, idx):
    if not (isinstance(idx, tuple) and len(idx) == 2): raise IndexError(f"{self}: index with [row tile, column tile]")
    (i, h), (j, w) = self._slice(idx[0], self.tiles[0]), self._slice(idx[1], self.tiles[1])
    return i, j, h, w
  def __getitem__(self, idx) -> View:
    i, j, h, w = self._index(idx)
    return View(self, i, j, 1 if h is None else h, 1 if w is None else w)
  def __setitem__(self, idx, value):
    i, j, h, w = self._index(idx)
    if h not in (None, 1): raise IndexError(f"{self}: stores write one row of tiles")
    self.k._store(self, i, j, 1 if w is None else w, value)

# ---- the builder ----

class Kernel:
  """Traces one kernel into the UIR. `@bh.kernel` makes one per (grid, argument dtypes / layouts / shapes, constants) and
  calls the kernel function with it; the function's indexing, arithmetic and stores add UOps here, device loops come
  from frontend.loop. `sink` is the finished graph, `args` / `opts` what the codegen needs besides it."""
  def __init__(self, name: str = "kernel", grid: tuple[int, ...] | None = None, *, worker_count: int | None = None):
    self.name, self.grid, self._worker_count = name, grid, worker_count
    self.args: list[Arg] = []
    self.opts: list[Share | Fidelity] = []
    self._scopes: list[list[UOp]] = [[]]   # effects (STORE / END) of each open device loop, the kernel's outermost
    self._axis, self._local = itertools.count(), itertools.count()
    self._carry = itertools.count()
    self._sink: UOp | None = None

  # ---- launch geometry ----
  @property
  def worker_count(self) -> int:
    """Workers in this launch. An offline trace defaults to the p150a grid."""
    if self._worker_count is not None: return self._worker_count
    if self.grid is None or self.grid == (14, 10): return 138
    return self.grid[0] if len(self.grid) == 1 else self.grid[0] * self.grid[1]
  def _gy(self) -> int: return self.grid[1] if self.grid is not None and len(self.grid) == 2 else 10
  @property
  def core_x(self) -> UOp: return UOp.special(-(-self.worker_count // self._gy()), "core_x")
  @property
  def core_y(self) -> UOp: return UOp.special(self._gy(), "core_y")
  @property
  def core_id(self) -> UOp:
    """This core's index in the launch, 0..num_cores-1 (column-major over the launch grid)."""
    return self.core_x * self._gy() + self.core_y
  @property
  def num_cores(self) -> int: return self.worker_count
  all, column, row = Group("all"), Group("column"), Group("row")

  # ---- arguments ----
  def tensor(self, name: str, dtype: DType, layout: Layout, shape: tuple[int, ...], host: bool = False) -> Tensor:
    """A tiled Buffer argument: a flat PARAM of its logical element count."""
    if layout.cols != 16: raise NotImplementedError(f"{name}: kernels use T(r, 16) layouts, got {layout}")
    slot = len(self.args)
    self.args.append(Arg(name, slot, dtype, tuple(shape), layout, host))
    return Tensor(self, UOp.param(slot, TG_DTYPE[dtype], math.prod(shape)), name, shape, layout, ("param", slot))
  def arg_u32(self, name: str) -> UOp:
    """A 32-bit scalar argument."""
    slot = len(self.args)
    self.args.append(Arg(name, slot, dtypes.u32, (), None))
    return UOp.param(slot, tdt.int32)

  # ---- placement ----
  def copy(self, region: Tensor | View, group: Group | None = None) -> Tensor:
    """A copy of a tensor (or of a block of it, `x[i, :]`) in L1; indexing the result reads the copy. With a group, one
    core of the group reads it and multicasts it to the others (an opt: the graph is the same)."""
    v = region if isinstance(region, View) else View(region, 0, 0, region.tiles[0], region.tiles[1])
    t = v.t
    if t.slot[0] != "param": raise ValueError(f"copy of {t}: already a copy")
    rows = t.layout.rows * v.h
    cols = t.cols if isinstance(v.j, int) and v.j == 0 and v.w == t.tiles[1] else 16 * v.w   # whole bands keep the real width
    slot = next(self._local)
    buf = UOp.placeholder((rows * cols,), t.dtype, slot, AddrSpace.LOCAL, name=f"{t.name}_l1")
    r, c = self._range(rows, AxisType.LOOP), self._range(cols, AxisType.LOOP)
    fill = buf.index(r * cols + c).store(t.buf.index(t._gated(t.layout.rows * v.i + r, 16 * v.j + c))).end(r, c)
    self._effect(fill)
    if group is not None: self.opts.append(Share(("local", slot), group.name))
    return Tensor(self, buf.after(fill), f"{t.name}_l1", (rows, cols), t.layout, ("local", slot))
  def stream(self, t: Tensor, group: Group | None = None, *, slots: int = 4) -> Tensor:
    """t's loads, made once per group and multicast into a ring of `slots` in every member's L1 (an opt). Every member
    must make the same loads in the same order. No group: t itself (each core reads its own)."""
    if group is not None:
      if t.slot[0] != "param": raise ValueError(f"stream of {t}: only arguments stream")
      self.opts.append(Share(t.slot, group.name, slots))
    return t

  # ---- values ----
  def _range(self, n, axis_type: AxisType) -> UOp: return UOp.range(n, next(self._axis), axis_type)
  def _v(self, x) -> V:
    if isinstance(x, V): return x
    if isinstance(x, View): return x.value()
    if isinstance(x, Product): return self._matmul(x)
    if isinstance(x, UOp): return V(self, x.cast(tdt.float32))   # a device scalar, broadcast
    if isinstance(x, (int, float)): return V(self, UOp.const(float(x), tdt.float32))
    raise TypeError(f"not a kernel value: {x!r}")
  def _unify(self, a: V, b: V) -> tuple[UOp, UOp | None, UOp | None]:
    """b's expression in a's ranges; the ranges of the combination."""
    subs, dims = {}, []
    for ra, rb in ((a.r, b.r), (a.c, b.c)):
      if ra is not None and rb is not None and ra is not rb:
        if _size(ra) != _size(rb): raise ValueError(f"combining blocks of {_size(ra)} and {_size(rb)} along one dim")
        subs[rb] = ra
      dims.append(ra if ra is not None else rb)
    return (b.u.substitute(subs) if subs else b.u), dims[0], dims[1]
  _BIN = {Ops.ADD: lambda a, b: a + b, Ops.SUB: lambda a, b: a - b, Ops.MUL: lambda a, b: a * b, Ops.MAX: lambda a, b: a.maximum(b),
          "min": lambda a, b: a.minimum(b)}
  def _bin(self, op, a, b) -> V:
    a, b = self._v(a), self._v(b)
    bu, r, c = self._unify(a, b)
    return V(self, Kernel._BIN[op](_f32(a.u), _f32(bu)), r, c)
  def _matmul(self, p: Product) -> V:
    """a @ b = REDUCE(a * b) over K: a = x[i, k:k + n] (rows x K), b = w[k:k + n, j] (K x columns) or w[j, k:k + n].T
    (columns x K in memory)."""
    a, b, tr = p.a, p.b.v if isinstance(p.b, Transposed) else p.b, isinstance(p.b, Transposed)
    bk, bn = (b.w, b.h) if tr else (b.h, b.w)
    if a.h != 1 or bn != 1 or a.w != bk: raise ValueError(f"{a} @ {p.b}: need x[i, k:k + n] @ w[k:k + n, j] or w[j, k:k + n].T")
    va, vb = a.value(), b.value()
    rk, rn = (vb.c, vb.r) if tr else (vb.r, vb.c)
    if _size(va.c) != _size(rk): raise ValueError(f"{a} @ {p.b}: {_size(va.c)} vs {_size(rk)} values of K")
    bu = vb.u.substitute({rk: va.c})
    return V(self, (_f32(va.u) * _f32(bu)).reduce(va.c, arg=Ops.ADD), va.r, rn)
  def _unary(self, f, x) -> V:
    x = self._v(x)
    return V(self, f(_f32(x.u)), x.r, x.c)

  def fidelity(self, phases: int):
    """This kernel's matmuls in `phases` fidelity phases (Fidelity): 1 LoFi .. 4 HiFi4."""
    if phases not in (1, 2, 3, 4): raise ValueError(f"fidelity phases are 1..4, got {phases}")
    self.opts.append(Fidelity(phases))
  def zeros(self, tiles: int = 1) -> V:
    """A zero value (an accumulator); it takes the shape of whatever it's combined with."""
    return self._v(0.0)
  def full(self, value, tiles: int = 1) -> V: return self._v(value)
  def row_sum(self, x) -> V:
    """Per-row sum over a block's columns: a value with rows only (broadcast along columns when combined)."""
    x = self._v(x)
    if x.c is None: raise ValueError("row_sum of a value without columns")
    return V(self, _f32(x.u).reduce(x.c, arg=Ops.ADD), x.r, None)
  def row_max(self, x) -> V:
    x = self._v(x)
    if x.c is None: raise ValueError("row_max of a value without columns")
    return V(self, _f32(x.u).reduce(x.c, arg=Ops.MAX), x.r, None)
  def exp(self, x) -> V: return self._unary(lambda u: u.exp(), x)
  def rcp(self, x) -> V: return self._unary(lambda u: u.reciprocal(), x)
  def sqrt(self, x) -> V: return self._unary(lambda u: u.sqrt(), x)
  def rsqrt(self, x) -> V: return self._unary(lambda u: u.sqrt().reciprocal(), x)
  def sigmoid(self, x) -> V: return self._unary(lambda u: u.sigmoid(), x)
  def tanh(self, x) -> V: return self._unary(lambda u: u.tanh(), x)
  def maximum(self, a, b) -> V: return self._bin(Ops.MAX, a, b)
  def minimum(self, a, b) -> V: return self._bin("min", a, b)
  def where(self, cond: V, t, f) -> V:
    cond, t, f = self._v(cond), self._v(t), self._v(f)
    tu, r, c = self._unify(cond, t)
    fu, r, c = self._unify(V(self, cond.u, r, c), f)
    return V(self, cond.u.where(_f32(tu), _f32(fu)), r, c)

  # ---- effects ----
  def _effect(self, u: UOp): self._scopes[-1].append(u)
  def _store(self, t: Tensor, i, j, w: int, value):
    v = self._v(value)
    r, c = self._range(t.layout.rows, AxisType.UPCAST), self._range(16 * w, AxisType.UPCAST)
    for have, want in ((v.r, r), (v.c, c)):
      if have is not None and _size(have) != _size(want):
        raise ValueError(f"storing a {_size(have)}-wide dim into a {_size(want)}-wide block of {t}")
    u = v.u.substitute({k: x for k, x in ((v.r, r), (v.c, c)) if k is not None})
    if u.dtype != t.dtype: u = u.cast(t.dtype)
    self._effect(t.buf.index(t._gated(t.layout.rows * i + r, 16 * j + c)).store(u).end(r, c))

  # ---- device loops (frontend.loop) ----
  def loop(self, body, carried: tuple, start, end, step: int) -> tuple:
    """One device loop: trace `body(iv, *carried)` once over a RANGE. Each carried value must come back as
    `carried + v` (or `maximum(carried, v)`) with v free of it, and becomes carried + REDUCE(v, range)."""
    n = len(range(start, end, step)) if all(isinstance(x, int) for x in (start, end)) else ((end - start + (step - 1)) // step).maximum(0)
    rng = self._range(n, AxisType.LOOP)
    ins = [self._v(c) for c in carried]
    marks = [UOp.param(-1 - next(self._carry), tdt.float32, name="carried") for _ in ins]   # placeholders, gone from the result
    self._scopes.append([])
    outs = body(start + rng * step, *(V(self, m, c.r, c.c) for m, c in zip(marks, ins)))
    effects = self._scopes.pop()
    if effects:
      e = effects[0] if len(effects) == 1 else UOp.group(*effects)
      if any(x in marks for x in e.toposort()): raise NotImplementedError("a carried value is stored inside its loop")
      self._effect(e.end(rng))
    res = []
    for m, c0, c1 in zip(marks, ins, map(self._v, outs)):
      if c1.u is m: res.append(c0); continue
      op = c1.u.op if c1.u.op in (Ops.ADD, Ops.MAX) else None
      x = c1.u.src[1] if op and c1.u.src[0] is m else c1.u.src[0] if op and c1.u.src[1] is m else None
      if x is None or m in x.toposort(): raise NotImplementedError("a carried value other than `acc += v` / `acc = maximum(acc, v)`")
      red = x.src[0].reduce(*x.src[1:], rng, arg=op) if x.op is Ops.REDUCE and x.arg[0] is op else x.reduce(rng, arg=op)
      r = V(self, red, c1.r, c1.c)
      ident = 0.0 if op is Ops.ADD else -math.inf
      res.append(r if c0.u.op is Ops.CONST and c0.u.arg == ident else self._bin(op, c0, r))
    return tuple(res)

  # ---- the result ----
  @property
  def sink(self) -> UOp:
    if self._sink is None:
      if len(self._scopes) != 1: raise RuntimeError("kernel traced with a device loop still open")
      sink = UOp.sink(*self._scopes[0], arg=KernelInfo(name=self.name, opts_to_apply=tuple(self.opts)))
      self._sink = graph_rewrite(sink, symbolic, name="uir simplify")   # tinygrad's own folding: x*1, weak-const casts, ...
    return self._sink
  def uir(self) -> str: return format_uir(self.sink, self.args)
  def __repr__(self) -> str: return f"<Kernel {self.name} grid={self.grid} · {len(self.args)} args · {len(self.sink.toposort())} uops>"

# ---- tinygrad's kernels ----

def from_tinygrad(ast: UOp) -> UOp:
  """A kernel tinygrad scheduled (a SINK from rangeify), cut where the TT backend takes it: tinygrad's passes up to its
  optimizations (movement ops gone, a one-hot gather collapsed into an indexed load, ranges split and simplified,
  symbolic), stopping where apply_opts would run, so TT's own optimizations go there, and before the expander (which
  would turn tile ranges into vectors and REDUCEs into accumulators). Ranges are still whole logical dims."""
  import tinygrad.codegen as cg
  s = graph_rewrite(ast, cg.multi_pm, name="multi_pm")
  s = graph_rewrite(s, cg.pm_mops + cg.pm_expand_value_bitcast, name="early movement ops", bottom_up=True)
  s = graph_rewrite(s, cg.pm_load_collapse, name="load collapse")
  s = graph_rewrite(s, cg.pm_split_ranges + cg.pm_flatten_range, init_ctx=dict, name="split ranges")
  s = graph_rewrite(s, cg.sym + cg.pm_flatten_range, name="initial symbolic")
  s = graph_rewrite(s, cg.pm_flatten_range + cg.pm_simplify_ranges, init_ctx=dict, name="simplify ranges")
  return graph_rewrite(s, cg.sym + cg.pm_move_where_on_load + cg.pm_flatten_range + cg.pm_reduce_unparented, name="tt cut symbolic")

def tinygrad_calls(*outs) -> list[tuple[UOp, tuple[UOp, ...]]]:
  """The kernels tinygrad schedules to compute these Tensors, each cut with from_tinygrad, with the buffers it's called
  on (one per PARAM slot, EXTERNs resolved to what they bind; `.buf_uop` is the buffer's identity). Scheduled without
  tinygrad's memory planner (it packs intermediates into one arena and reuses space) and without split reductions (a
  big reduction becomes two kernels, which turned the embedding gather into a [2048, 256] partial sum), and with every
  computed matmul input realized to its own buffer (FUSE_MATMUL_INPUTS=0: the matrix unit unpacks its operands from L1,
  so math on an operand can't be folded into the load)."""
  from tinygrad.helpers import Context
  with Context(NO_MEMORY_PLANNER=1, SPLIT_REDUCEOP=0, FUSE_MATMUL_INPUTS=0): sched, externs = outs[0].linear_with_externs(*outs[1:])
  def bind(a: UOp) -> UOp: return externs[a.arg.slot] if a.op is Ops.EXTERN else a   # an argument from outside: its buffer
  return [(from_tinygrad(c.src[0]), tuple(bind(a) for a in c.src[1:]))
          for c in sched.src if c.op is Ops.CALL and c.src[0].op is Ops.SINK]

def tinygrad_kernels(*outs) -> list[UOp]:
  """The kernels tinygrad schedules to compute these Tensors, each cut with from_tinygrad."""
  return [k for k, _ in tinygrad_calls(*outs)]

# ---- printing ----

def format_uir(sink: UOp, args: list[Arg] | None = None, color: bool = False) -> str:
  """tinygrad's UIR text for the graph (parse_uir reads it back), after a comment per argument with what the graph
  doesn't carry: its tiled layout and storage dtype."""
  head = [f"# arg {a.slot} {a.name}: {list(a.shape)} {a.layout} stored {a.dtype}" + (" host" if a.host else "") if a.layout else
          f"# arg {a.slot} {a.name}: u32" for a in args or ()]
  return "\n".join(head + [render_uir(sink, color=color)])
