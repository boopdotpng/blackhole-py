"""Tiling a kernel at the cut (uir.from_tinygrad) for the TT backend: which dims run along a tile's columns and rows.

A Tensix tile is rows x 16 columns. A row reduction (SFPU) runs along the columns and leaves each row's result in all 16
columns of that row; the matrix unit computes Dst[rows x 16 of N] += SrcB[rows x 16 of K] @ SrcA[16 of K x 16 of N]. So
a kernel's column range is its row reduction's range, else (contractions, elementwise) the range its output is
contiguous along; its row range is the one stepping its output's rows (place.py chooses each buffer's row pitch for the
whole schedule)."""
from __future__ import annotations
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

def _weights(contractions: list[UOp], col: UOp | None) -> list[UOp]:
  """A matmul's weight loads (SrcA): the ones indexed by the output's columns N."""
  return [ld for red in contractions for ld in loads(red.src[0]) if col is not None and col in ld.src[1].toposort()]

def matmul_k(red: UOp, col: UOp | None) -> UOp | None:
  """The K range a matmul's tiles run along: the reduce range its activation (the load not indexed by N) is contiguous
  along. SrcB takes the activation as rows of 16 K values; the weight takes K along its rows or, transposed, its columns."""
  acts = [ld for ld in loads(red.src[0]) if col is None or col not in ld.src[1].toposort()]
  return next((r for ld in acts if (a := affine(ld.src[1])) is not None for r in red.src[1:] if a.get(r) == 1), None)

# ---- A -> B: tile a kernel and spread its tiles over the cores ----

_IDENTITY = {Ops.ADD: 0.0, Ops.MAX: -float("inf")}

def row_range(k: UOp, col: UOp | None, pitch: int | None = None) -> UOp | None:
  """The range that steps a kernel's tile rows. With the output's row pitch: the output's range at that stride.
  Without (the output not placed yet): in a row reduction, the one indexing its input at a stride equal to the column
  range's extent; otherwise the output range that fills tiles best (the largest) among those whose stride can be the
  output's row pitch (every other range of the output inside one row or stepping whole rows)."""
  if col is None: return None
  stores = [st.src[0].src[1] for st in k.toposort() if st.op is Ops.STORE]
  # a range indexing a value an address is made from (a gather's tokens[t]): each of its rows comes from elsewhere, so it
  # can't run down a tile
  through = {r for ld in loads(k) for inner in ld.src[1].toposort() if inner.op is Ops.INDEX for r in inner.toposort() if r.op is Ops.RANGE}
  def at(ixs, stride: int) -> UOp | None:
    for ix in ixs:
      if (a := affine(ix)) is not None and (r := next((r for r, s in a.items() if r is not None and r.op is Ops.RANGE
                                                       and r is not col and r not in through and s == stride), None)) is not None: return r
    return None
  if pitch is not None: return at(stores, pitch)
  reds = [u for u in k.toposort() if u.op is Ops.REDUCE and col in u.src[1:]]
  if reds: return at([ld.src[1] for red in reds for ld in loads(red.src[0])] + stores, size(col))
  a = affine(stores[0]) if stores else None
  if a is None or col not in a: return None
  def ext(v: UOp) -> int: return size(v) if v.op is Ops.RANGE and size(v) is not None else int(v.vmax) + 1
  def fits(p: int) -> bool: return all(v is None or s % p == 0 or s * ext(v) <= p for v, s in a.items() if s != 0)
  cands = [r for r, s in a.items() if r is not None and r.op is Ops.RANGE and r is not col and r not in through and s > 0
           and size(r) and fits(s)]
  return max(cands, key=lambda r: (size(r), -a[r])) if cands else None

def tile(k: UOp, num_cores: int, pitch: int | None = None, tile_rows: int = 8) -> UOp:
  """An elementwise, row-reduction or matmul kernel at the cut, tiled for the TT backend (the B form): the column range split
  into 16-wide UPCAST tile columns, the row range (the output's range at row pitch `pitch`, see row_range) into
  tile_rows-high UPCAST tile rows (8: the matrix and vector units' block; rows past the tensor's last are its tile's
  padding), and every other tile-level range spread over `num_cores` cores as core_id + num_cores * l with
  one trip count on every core. Indices that can reach past a partial last tile, or past the last core's tiles, are
  gated; a reduction's input past the edge is selected to the reduction's identity.
  A matmul (contraction): its columns are N, its rows M (none when the weight depends on every candidate: one output
  row per tile, a matvec or a grouped-query head), and its K is split along the activation's contiguous K range into a
  loop of 16-wide in-tile slices (matmul_k); a ragged K leaves the product unselected, its loads gated instead."""
  from tinygrad.uop.ops import AxisType
  from tinygrad.uop.symbolic import symbolic
  from tinygrad.uop.ops import graph_rewrite
  topo = k.toposort()
  contractions = [r for r in topo if r.op is Ops.REDUCE and is_contraction(r)]
  col = column_range(k)
  row = row_range(k, col, pitch)
  if contractions and row is not None and any(row in ld.src[1].toposort() for ld in _weights(contractions, col)):
    row = None   # a batch range the weight depends on too (grouped-query attention's h // G): one output row per tile
  ids = iter(range(1000, 2000))
  new: dict[UOp, tuple[UOp, tuple[UOp, ...], int | None]] = {}   # range -> (its value, ranges replacing it, its extent if ragged)
  factor: dict[UOp, int] = {}
  def rng(n: int, t) -> UOp: return UOp.range(n, next(ids), t) if n > 1 else UOp.const(0, r0.dtype)   # one trip: no range
  r0 = next(u for u in topo if u.op is Ops.RANGE)
  def split(r: UOp, n: int):
    e = size(r)
    if e is None: raise NotImplementedError(f"a {r} of symbolic size")
    t, u = rng(-(-e // n), AxisType.LOOP), rng(n, AxisType.UPCAST)
    v = t * n + u
    new[r] = (v, (t, u), e if e % n else None)
    factor[r] = n
  if col is not None: split(col, 16)
  if row is not None:
    split(row, tile_rows)
  for red in contractions:   # K: 16 at a time along the activation's contiguous range (the matrix unit's K), the rest loops
    kr = matmul_k(red, col)
    if kr is None: raise NotImplementedError("a matmul whose activation isn't contiguous along any of its K ranges")
    if kr not in new: split(kr, 16)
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
  def edge_of(r: UOp) -> UOp: return value(r) < new[r][2]   # in the core's own tile (its tile loop spread), not the loop's
  def ranges(rs) -> list[UOp]:
    return [x for r in rs for x in (new[r][1] if r in new else (r,)) if x.op is Ops.RANGE and x not in spread]
  def edge(u: UOp) -> list[UOp]:
    deps = set(u.toposort())
    conds = [edge_of(r) for r, (_, _, e) in new.items() if e is not None and any(x.op is Ops.RANGE and x in deps for x in new[r][1])]
    return conds + ([in_range] if in_range is not None and (core in deps or (loop.op is Ops.RANGE and loop in deps)) else [])
  def go(u: UOp) -> UOp:
    if u in memo: return memo[u]
    if u.op is Ops.RANGE: out = value(u)
    elif u.op is Ops.REDUCE:
      x = go(u.src[0])
      # a matmul's ragged K: its loads are gated (zero past the edge), so x * w stays a plain product the matrix unit takes
      if u not in contractions and any(new[r][2] is not None for r in u.src[1:] if r in new):
        cnd = [edge_of(r) for r in u.src[1:] if r in new and new[r][2] is not None]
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
  return split_tile_selects(graph_rewrite(go(k), symbolic, name="tt tile symbolic"))

MAX_SELECT_SPLITS = 3   # per store: up to 2**3 copies of its pipeline

def _per_tile(c: UOp) -> bool:
  """A condition with one value per tile: no in-tile (UPCAST) range and nothing loaded or reduced in it."""
  from tinygrad.uop.ops import AxisType
  return not any(x.op in (Ops.INDEX, Ops.REDUCE) or (x.op is Ops.RANGE and x.arg[0] is AxisType.UPCAST) for x in c.toposort())

def _tile_select(v: UOp) -> UOp | None:
  """A WHERE in a stored value, outside any reduction, whose condition is the same for the whole tile."""
  seen: set[UOp] = set()
  def find(u: UOp) -> UOp | None:   # not into an INDEX (its address and gates) or a REDUCE
    if u in seen or u.op in (Ops.INDEX, Ops.REDUCE): return None
    seen.add(u)
    if u.op is Ops.WHERE and _per_tile(u.src[0]): return u
    return next((w for s in u.src if (w := find(s)) is not None), None)
  return find(v)

def split_tile_selects(k: UOp) -> UOp:
  """A select whose condition is the same for the whole tile (it uses only ranges outside the tile, the core id or
  loop counters, e.g. rope's `cat`: which half of the head this core's tile is in) is control flow, not lane math: the
  store becomes one store per branch, each gated on its condition, and the lowering puts an IF around each one's
  pipeline. A tile runs only its own branch. Selects that differ within a tile stay SFPU_WHERE."""
  from tinygrad.uop.ops import graph_rewrite
  from tinygrad.uop.symbolic import symbolic
  def split(st: UOp, depth: int) -> UOp:
    if (w := _tile_select(st.src[1])) is None: return st
    if depth == MAX_SELECT_SPLITS: raise NotImplementedError(f"more than {MAX_SELECT_SPLITS} per-tile selects in one store")
    ix = st.src[0]
    idx, valid = ix.src[1].get_idx(), ix.src[1].get_valid()
    def gated(c: UOp, val: UOp) -> UOp:
      g = c if valid.op is Ops.CONST and valid.arg is True else valid & c
      return split(st.replace(src=(ix.replace(src=(ix.src[0], idx.valid(g))), st.src[1].substitute({w: val}), *st.src[2:])), depth + 1)
    return UOp.group(gated(w.src[0], w.src[1]), gated(w.src[0].logical_not(), w.src[2]))
  subst = {st: split(st, 0) for st in k.toposort() if st.op is Ops.STORE}
  subst = {a: b for a, b in subst.items() if a is not b}
  return graph_rewrite(k.substitute(subst), symbolic, name="tt split tile selects") if subst else k
