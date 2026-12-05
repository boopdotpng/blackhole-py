"""Layout assignment for a schedule: one physical layout per buffer, chosen once for every kernel that touches it.

At the cut a buffer is flat: tinygrad has folded every movement op (reshape, permute, expand, slices, cat) into each
kernel's index math, so two kernels that "see a buffer differently" are just two index functions on the same memory.
A layout is a row pitch P and a tile height: the buffer is a row-major [ceil(size / P), P] matrix cut into T(r) tiles
(r rows x 16 columns). Each kernel then addresses its tiles against that layout (the writer stores into the layout its
readers want); nothing copies a buffer into another layout. Where a kernel can't address the layout (a transposed
operand the hardware can't take, a store of part of a tile's rows), the lowering refuses it, naming why.

Weights (and anything else given, e.g. tensors uploaded from the host) come with their layout. The others get:
  P  proposed by each access, from the kernel's tile frame (tile.column_range / tile.row_range: the ranges its tiles run
     along). Contraction operands decide first (the matrix unit has the fewest options), then the kernel that writes the
     buffer, then its first reader:
       a contraction's B operand (indexed by the output's columns N)   [K x N]: P = K's stride; stored [N x K] (K
                                                                        contiguous: transposed), P = N's stride
       a contraction's A operand                                        [M x K]: P = M's stride (no M: one row)
       anything else, with the kernel's column range at stride 1        P = the row range's stride (none: one row)
                      with the column range at another stride          P = that stride (seen transposed)
                      with only the row range                           P = its stride (a column vector: 1)
  r  8. The matrix unit takes SrcB in 8 x 16 blocks, and a 16 x 16 SrcA face (transposed or not: the unpacker's
     transpose swaps a datum's row within the face with its column) fills from two 8-row unpacks, so 16-row tiles only
     save an unpack per face; 8 pads less."""
from __future__ import annotations
from dataclasses import dataclass
from tinygrad.uop.ops import Ops, UOp
from ..layout import Layout, T
from . import tile
from .uir import Arg

@dataclass(frozen=True)
class Place:
  pitch: int
  size: int
  layout: Layout
  @property
  def shape(self) -> tuple[int, int]: return (-(-self.size // self.pitch), self.pitch)
  def __repr__(self) -> str: return f"[{self.shape[0]}x{self.shape[1]}] {self.layout}"

def place_of(shape: tuple[int, ...], layout: Layout) -> Place:
  """A given buffer's layout from its logical shape (leading dims fold into the rows)."""
  n = 1
  for s in shape: n *= s
  return Place(shape[-1] if shape else 1, n, layout)

def _size(p: UOp) -> int: return p.src[0].arg if p.src and p.src[0].op is Ops.CONST else 1
def _extent(v: UOp) -> int: return tile.size(v) if v.op is Ops.RANGE else int(v.vmax) + 1
def _out(k: UOp) -> UOp | None: return next((u.src[0] for u in k.toposort() if u.op is Ops.STORE), None)

@dataclass(frozen=True)
class Access:
  """One INDEX of a buffer in a kernel: its strides, and what the kernel does with it."""
  slot: int
  strides: dict | None     # tile.affine of the index (None: not affine, e.g. an index read from a tensor)
  store: bool
  role: str                # "A" / "B": a contraction operand; "" otherwise
  pitch: int | None        # the P this access asks for
  why: str

def frame(k: UOp, pitch: int | None = None) -> tuple[UOp | None, UOp | None]:
  """(column range, row range) of a kernel's tiles; `pitch`: its output's P, when already placed. A contraction's rows
  are its M: the output's range that its B operands (the ones indexed by N) don't depend on, else a batch range (one
  they do depend on, e.g. through a grouped-query `h // 4`); the innermost of them."""
  col = tile.column_range(k)
  red = next((r for r in k.toposort() if r.op is Ops.REDUCE and tile.is_contraction(r)), None)
  if red is None or col is None: return col, tile.row_range(k, col, pitch)
  o = _out(k)
  oa = tile.affine(o.src[1]) if o is not None else None
  if oa is None: return col, None
  bvars = {x for ld in tile.loads(red.src[0]) if (a := tile.affine(ld.src[1])) is not None and col in a
           for v in a if v is not None for x in v.toposort() if x.op is Ops.RANGE}
  cands = sorted((r for r, s in oa.items() if r is not None and r.op is Ops.RANGE and r is not col and s != 0),
                 key=lambda r: (r in bvars, oa[r]))
  return col, cands[0] if cands else None

def accesses(k: UOp, out_pitch: int | None = None) -> list[Access]:
  col, row = frame(k, out_pitch)
  contractions = [r for r in k.toposort() if r.op is Ops.REDUCE and tile.is_contraction(r)]
  stores = {st.src[0] for st in k.toposort() if st.op is Ops.STORE}
  out = []
  for ix in tile.loads(k):
    p = tile.buffer_param(ix)
    n = _size(p)
    a = tile.affine(ix.src[1]) if len(ix.src) > 1 else {None: 0}
    role, pitch, why = "", None, "not affine"
    if a is not None:
      a = {v: s for v, s in a.items() if v is None or s != 0}
      has = lambda v: v is not None and v in a   # noqa: E731  (None is the constant term)
      red = next((r for r in contractions if ix in r.src[0].toposort() and any(x in a for x in r.src[1:])), None)
      ks = [x for x in red.src[1:] if x in a] if red is not None else []
      if red is not None and has(col):
        role = "B"
        if a[col] == 1: pitch, why = min(a[x] for x in ks), "B operand [K x N]"
        else: pitch, why = a[col], "B operand stored [N x K]"
      elif red is not None:
        role = "A"
        pitch, why = (a[row], "A operand [M x K]") if has(row) else (n, "A operand, one row")
      elif has(col) and a[col] == 1 and has(row): pitch, why = a[row], "tile rows"
      elif has(col) and a[col] == 1:
        # no tile rows, but a loop stepping the index by whole rows (e.g. a gather's token): one row of tiles per step
        steps = [s for v, s in a.items() if v is not None and v is not col and s >= _extent(col)]
        pitch, why = (min(steps), "one row per step") if steps else (n, "one row")
      elif has(col): pitch, why = a[col], "seen transposed"
      elif has(row): pitch, why = a[row], "column vector"
      elif all(v is None for v in a): pitch, why = max(n, 1), "scalar"
      else: why = "indexed by neither tile range"
    out.append(Access(p.arg.slot, a, ix in stores, role, pitch, why))
  return out

def fits(a: dict | None, pitch: int) -> bool:
  """Every variable of the index stays inside a row (stride x extent <= P) or steps whole rows (stride % P == 0)."""
  return a is not None and all(v is None or s % pitch == 0 or s * _extent(v) <= pitch for v, s in a.items())

@dataclass
class Placement:
  places: dict[UOp, Place]
  given: set[UOp]
  notes: list[str]          # proposals the chosen layout overrode

def assign(calls: list[tuple[UOp, tuple[UOp, ...]]], given: dict[UOp, Place] | None = None) -> Placement:
  """A layout for every buffer of a schedule (`calls`: uir.tinygrad_calls, a kernel and the buffer bound to each slot).
  `given`: buffers whose layout is fixed (weights, in the layout they were uploaded in)."""
  places: dict[UOp, Place] = dict(given or {})
  proposals: dict[UOp, list[tuple[int, int, Access]]] = {}   # buffer -> (priority, kernel, access)
  sizes: dict[UOp, int] = {}

  def propose(i: int, k: UOp, out_pitch: int | None):
    for acc in accesses(k, out_pitch):
      b = calls[i][1][acc.slot].buf_uop
      sizes[b] = _size(next(u for u in k.toposort() if u.op is Ops.PARAM and u.arg.slot == acc.slot))
      if acc.pitch is not None: proposals.setdefault(b, []).append((0 if acc.role else 1 if acc.store else 2, i, acc))

  # contraction operands first: their kernels' frames don't depend on their output's layout
  for i, (k, _) in enumerate(calls):
    if any(r.op is Ops.REDUCE and tile.is_contraction(r) for r in k.toposort()): propose(i, k, None)
  decide = lambda b: min(proposals[b], key=lambda x: (x[0], x[1]))[2].pitch   # noqa: E731
  for b in list(proposals):
    if b not in places and any(p == 0 for p, _, _ in proposals[b]): places[b] = Place(decide(b), sizes[b], T(8))
  # then every kernel in schedule order, its frame following its output's layout where that's already decided
  for i, (k, args) in enumerate(calls):
    o = _out(k)
    ob = args[tile.buffer_param(o).arg.slot].buf_uop if o is not None and tile.buffer_param(o) is not None else None
    propose(i, k, places[ob].pitch if ob in places else None)
    for b in dict.fromkeys(a.buf_uop for a in args):
      if b not in places and b in proposals: places[b] = Place(decide(b), sizes[b], T(8))
  for b, s in sizes.items():
    if b not in places: places[b] = Place(max(s, 1), s, T(8))
  notes = [f"{b}: {acc.why} wants P={pitch}, placed {places[b]}" for b, ps in proposals.items() for _, _, acc in ps
           if (pitch := acc.pitch) != places[b].pitch and not fits(acc.strides, places[b].pitch)]
  return Placement(places, set(given or ()), notes)

def kernel_args(k: UOp, args: tuple[UOp, ...], pl: Placement) -> list[Arg]:
  """The kernel's arguments (lower.lower's Arg per PARAM slot) in the schedule's layouts."""
  from .lower import storage
  out = []
  for p in sorted({u.arg.slot: u for u in k.toposort() if u.op is Ops.PARAM}.values(), key=lambda p: p.arg.slot):
    pc = pl.places[args[p.arg.slot].buf_uop]
    out.append(Arg(f"b{p.arg.slot}", p.arg.slot, storage(p.dtype), pc.shape, pc.layout))
  return out

def out_pitch(k: UOp, args: tuple[UOp, ...], pl: Placement) -> int | None:
  """The row pitch of the buffer the kernel stores to: what tile.tile steps the kernel's tile rows by."""
  o = _out(k)
  return pl.places[args[tile.buffer_param(o).arg.slot].buf_uop].pitch if o is not None and tile.buffer_param(o) is not None else None
