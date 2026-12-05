"""Tiling a kernel at the cut (uir.from_tinygrad) for the TT backend: which dim runs along a tile's columns, and how each
buffer is seen in 2-D tiles.

A Tensix tile is rows x 16 columns. A row reduction (SFPU) runs along the columns and leaves each row's result in all 16
columns of that row; the matrix unit computes Dst[rows x 16 of N] += SrcB[rows x 16 of K] @ SrcA[16 of K x 16 of N]. So
a kernel's column dim is its row reduction's dim, else (contractions, elementwise) the dim its output is contiguous
along; a contraction's A operand has K as its columns. Each buffer the kernel touches is then seen as one of:

  matrix     indexed along the column dim with stride 1 (and maybe rows): [rows, cols] in tiles
  col        indexed by row dims only: one value per row, broadcast along columns (a reduction's result, an rms scale)
  row        indexed by the column dim only: one value per column, broadcast along rows (gamma)
  scalar     indexed by neither: one value
  transposed the column dim at a stride other than 1 (needs an in-tile transpose)
  indirect   the index isn't affine in the ranges (an index read from a tensor, div / mod)

A buffer's view must agree between the kernel that writes it and every kernel that reads it, or something has to
change its layout in between (XLA inserts a copy kernel)."""
from __future__ import annotations
from dataclasses import dataclass
from tinygrad.uop.ops import Ops, UOp

def affine(idx: UOp) -> dict[UOp | None, int] | None:
  """idx as {variable: stride} plus {None: constant}, or None if it isn't a sum of variables times constants (gates
  dropped). Variables are ranges, and `x // c` / `x % c` of an affine x."""
  idx = idx.get_idx()
  if idx.op is Ops.CONST: return {None: idx.arg} if isinstance(idx.arg, int) else None
  if idx.op is Ops.RANGE: return {idx: 1}
  if idx.op is Ops.ADD:
    a, b = affine(idx.src[0]), affine(idx.src[1])
    if a is None or b is None: return None
    out = dict(a)
    for k, v in b.items(): out[k] = out.get(k, 0) + v
    return out
  if idx.op is Ops.MUL:
    for x, c in ((idx.src[0], idx.src[1]), (idx.src[1], idx.src[0])):
      if c.op is Ops.CONST and isinstance(c.arg, int) and (a := affine(x)) is not None: return {k: v * c.arg for k, v in a.items()}
  if idx.op in (Ops.DIV, Ops.MOD) and idx.src[1].op is Ops.CONST and affine(idx.src[0]) is not None:
    return {idx: 1}   # range // c, range % c (a grouped-query head): its own variable, never a tile's column
  return None

def size(r: UOp) -> int | None: return r.src[0].arg if r.src[0].op is Ops.CONST else None

@dataclass(frozen=True)
class View:
  kind: str             # matrix / col / row / scalar / transposed / indirect
  rows: int = 1         # logical rows and columns of the buffer as this kernel sees it
  cols: int = 1
  def __repr__(self) -> str: return f"{self.kind}[{self.rows}x{self.cols}]" if self.kind in ("matrix", "transposed") else self.kind

def buffer_param(u: UOp) -> UOp | None:
  b = u.src[0]
  while b.op in (Ops.AFTER, Ops.BITCAST): b = b.src[0]
  return b if b.op is Ops.PARAM else None

def loads(u: UOp) -> list[UOp]: return [x for x in u.toposort() if x.op is Ops.INDEX and buffer_param(x) is not None]

def is_contraction(red: UOp) -> bool:
  """An ADD reduction whose ranges index two different buffers it multiplies (a matmul / matvec)."""
  if red.arg[0] is not Ops.ADD: return False
  ins = {buffer_param(ld) for ld in loads(red.src[0]) if (a := affine(ld.src[1])) is not None and any(r in a for r in red.src[1:])}
  return len(ins) >= 2

def _stride1(idx: UOp, among) -> UOp | None:
  a = affine(idx)
  return None if a is None else next((r for r in among if a.get(r) == 1), None)

def column_range(k: UOp) -> UOp | None:
  """The range a kernel's output tiles run along their columns. A row reduction (SFPU) reduces along the columns, so
  there it's the reduction's stride-1 range; a contraction (matrix unit) keeps its output's N along the columns, and K
  runs along A's columns and B's rows, so there and for elementwise kernels it's the output's stride-1 range."""
  topo = k.toposort()
  reds = [u for u in topo if u.op is Ops.REDUCE]
  if not any(is_contraction(r) for r in reds):
    for red in reds:
      for ld in loads(red.src[0]):
        if (r := _stride1(ld.src[1], red.src[1:])) is not None: return r
  for st in (u for u in topo if u.op is Ops.STORE):
    a = affine(st.src[0].src[1])
    if a is not None and (r := next((r for r, s in a.items() if r is not None and s == 1), None)) is not None: return r
  return None

def _classify(a: dict | None, col: UOp | None, n: int) -> View:
  if a is None: return View("indirect")
  rngs = {r: s for r, s in a.items() if r is not None and s != 0}
  if col is None or col not in rngs: return View("col", n, 1) if rngs else View("scalar")
  c = size(col) or 1
  if rngs[col] != 1: return View("transposed", n // c, c)
  return View("matrix", n // c, c) if len(rngs) > 1 else View("row", 1, c)

def views(k: UOp) -> dict[int, View]:
  """How the kernel sees each PARAM slot (a slot indexed two ways is reported as the first). An operand of a
  contraction that isn't indexed by the output's column range is its A side: seen with K as its columns."""
  col = column_range(k)
  contractions = [r for r in k.toposort() if r.op is Ops.REDUCE and is_contraction(r)]
  out: dict[int, View] = {}
  for ix in loads(k):
    p = buffer_param(ix)
    n = p.src[0].arg if p.src and p.src[0].op is Ops.CONST else 1
    a = affine(ix.src[1]) if len(ix.src) > 1 else {None: 0}
    c = col
    if a is not None and col not in a:
      for red in contractions:
        if ix in red.src[0].toposort() and (kr := _stride1(ix.src[1], red.src[1:])) is not None: c = kr
    out.setdefault(p.arg.slot, _classify(a, c, n))
  return out

# ---- A -> B: tile a kernel and spread its tiles over the cores ----

_IDENTITY = {Ops.ADD: 0.0, Ops.MAX: -float("inf")}

def row_range(k: UOp, col: UOp | None) -> UOp | None:
  """The range that steps a kernel's tile rows: the one indexing a reduction's input (or else the output) with stride
  equal to the column range's extent."""
  if col is None: return None
  c = size(col)
  idxs = [ld.src[1] for red in (u for u in k.toposort() if u.op is Ops.REDUCE) if col in red.src[1:] for ld in loads(red.src[0])]
  idxs += [st.src[0].src[1] for st in k.toposort() if st.op is Ops.STORE]
  for ix in idxs:
    if (a := affine(ix)) is not None and col in a and (r := next((r for r, s in a.items() if r is not None and r.op is Ops.RANGE
                                                                  and r is not col and s == c), None)) is not None: return r
  return None

def tile(k: UOp, num_cores: int, tile_rows: int | None = None) -> UOp:
  """An elementwise or row-reduction kernel at the cut, tiled for the TT backend (the B form): the column range split
  into 16-wide UPCAST tile columns, the row range into tile_rows-high UPCAST tile rows (default: up to 8, the fewest
  that hold the rows), and every other tile-level range spread over `num_cores` cores as core_id + num_cores * l with
  one trip count on every core. Indices that can reach past a partial last tile, or past the last core's tiles, are
  gated; a reduction's input past the edge is selected to the reduction's identity."""
  from tinygrad.uop.ops import AxisType
  from tinygrad.uop.symbolic import symbolic
  from tinygrad.uop.ops import graph_rewrite
  topo = k.toposort()
  if any(r.op is Ops.REDUCE and is_contraction(r) for r in topo): raise NotImplementedError("contractions (matmul) aren't tiled yet")
  col = column_range(k)
  row = row_range(k, col)
  ids = iter(range(1000, 2000))
  new: dict[UOp, tuple[UOp, tuple[UOp, ...], UOp | None]] = {}   # range -> (its value, ranges replacing it, its edge condition)
  factor: dict[UOp, int] = {}
  def rng(n: int, t) -> UOp: return UOp.range(n, next(ids), t) if n > 1 else UOp.const(0, r0.dtype)   # one trip: no range
  r0 = next(u for u in topo if u.op is Ops.RANGE)
  def split(r: UOp, n: int):
    e = size(r)
    if e is None: raise NotImplementedError(f"a {r} of symbolic size")
    t, u = rng(-(-e // n), AxisType.LOOP), rng(n, AxisType.UPCAST)
    v = t * n + u
    new[r] = (v, (t, u), (v < e) if e % n else None)
    factor[r] = n
  if col is not None: split(col, 16)
  if row is not None:
    th = tile_rows or min(8, 1 << max(0, (size(row) - 1).bit_length()))
    split(row, th)
  reduced = {r for u in topo if u.op is Ops.REDUCE for r in u.src[1:]}
  # tile-level ranges: the tile loops of the row / column splits (unless reduced) and every other unreduced range
  outer = [new[r][1][0] if r in new else r for r in sorted((r for r in topo if r.op is Ops.RANGE and r not in reduced),
                                                            key=lambda r: r.arg[1])]
  n_tiles = 1
  for r in outer: n_tiles *= size(r) if r.op is Ops.RANGE else 1
  core = UOp.special(num_cores, "core_id")
  loop = rng(-(-n_tiles // num_cores), AxisType.LOOP)
  flat = core + loop * num_cores
  spread: dict[UOp, UOp] = {}
  rest = flat
  for r in reversed(outer):   # the last tile-level range varies fastest across cores
    if r.op is not Ops.RANGE: continue
    spread[r] = rest % size(r)
    rest = rest // size(r)
  in_range = (flat < n_tiles) if n_tiles % num_cores else None
  memo: dict[UOp, UOp] = {}
  def value(r: UOp) -> UOp:
    if r in new:
      t, u = new[r][1]
      return spread.get(t, t) * factor[r] + u
    return spread.get(r, r)
  def ranges(rs) -> list[UOp]:
    return [x for r in rs for x in (new[r][1] if r in new else (r,)) if x.op is Ops.RANGE and x not in spread]
  def edge(u: UOp) -> list[UOp]:
    deps = set(u.toposort())
    conds = [cnd for r, (_, _, cnd) in new.items() if cnd is not None and any(x.op is Ops.RANGE and x in deps for x in new[r][1])]
    return conds + ([in_range] if in_range is not None and (core in deps or (loop.op is Ops.RANGE and loop in deps)) else [])
  def go(u: UOp) -> UOp:
    if u in memo: return memo[u]
    if u.op is Ops.RANGE: out = value(u)
    elif u.op is Ops.REDUCE:
      x = go(u.src[0])
      if any(new[r][2] is not None for r in u.src[1:] if r in new):
        cnd = [new[r][2] for r in u.src[1:] if r in new and new[r][2] is not None]
        c = cnd[0]
        for x2 in cnd[1:]: c = c & x2
        x = c.where(x, _IDENTITY[u.arg[0]])
      out = x.reduce(*ranges(u.src[1:]), arg=u.arg[0])
    elif u.op is Ops.END:
      body = go(u.src[0])
      rs = ranges(u.src[1:]) + ([loop] if loop.op is Ops.RANGE and any(r in spread or (r in new and new[r][1][0] in spread)
                                                                         for r in u.src[1:]) else [])
      out = body.end(*dict.fromkeys(rs))
    elif u.op is Ops.INDEX and buffer_param(u) is not None:
      idx = go(u.src[1])
      conds = edge(idx)
      if conds:
        c = conds[0]
        for x in conds[1:]: c = c & x
        idx = idx.valid(c)
      out = u.src[0].index(idx) if u.src[0].op is Ops.PARAM else go(u.src[0]).index(idx)
    else: out = u.replace(src=tuple(go(s) for s in u.src)) if u.src else u
    memo[u] = out
    return out
  return graph_rewrite(go(k), symbolic, name="tt tile symbolic")
