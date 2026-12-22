"""Zero-UOp physical Dst row tracking and l1_floor-aware L1/Dst ring placement for TileIR."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable
from tinybh.dtype import DType, dtypes
from tinybh.helpers import prod, round_up
from tinybh.hw.program import DATA_BASE, L1_END, L1Overflow
from tinybh.kernel.ir import (Kernel, Loop, Mvmul, Node, Pack, Sfpu, Stmt, UnpackToDst, When, ZeroDst, iter_stmts, DstBcast)
from tinybh.kernel.sym import Const, Sym, Var, sided
from tinybh.kernel.view import Buf, View

class CompileError(NotImplementedError): pass
def check(cond, msg:str):
  if not cond: raise CompileError(f"TT: {msg}")

# **** Physical Dst rows (1024 x 16 x 16-bit swizzled memory, 2 halves of 512 rows) ****

HALF = 512
FORMATS = (dtypes.float32, dtypes.bfloat16, dtypes.float16, dtypes.int32)

def adj16(r:int) -> int: return (r & 0x3c7) ^ ((r & 0x30) >> 1) ^ ((r & 8) << 2)
def adj32(r:int) -> int:
  r = adj16(r)
  r = (r & 0x3f3) ^ ((r & 0x18) >> 1) ^ ((r & 4) << 1)
  return ((r & 0x1f8) << 1) | (r & 0x207)

def wide(dtype:DType) -> bool: return dtype.itemsize == 4
def tiles_per_half(dtype:DType) -> int: return 16 if wide(dtype) else 32
def half_rows(dtype:DType) -> int: return 16 * tiles_per_half(dtype)

def physical(at:int, tiles:int, rows:int, dtype:DType) -> frozenset[int]:
  logical = [16*(at+t) + r for t in range(tiles) for r in range(rows)]
  return frozenset(p for r in logical for p in ((adj32(r), adj32(r)+8) if wide(dtype) else (adj16(r),)))

Held = frozenset[tuple[tuple[Any, Buf|None], frozenset[tuple[Sym, bool]]]]
UNWRITTEN: Held = frozenset({((None, None), frozenset())})

class DstState:
  """Tracks what each physical Dst row holds across Loop/When control flow."""
  def __init__(self, fail:Callable[[str], None]):
    self.rows: dict[int, Held] = {}
    self.fail = fail
  def held(self, r:int) -> Held: return self.rows.get(r, UNWRITTEN)
  def write(self, rows:frozenset[int], what:Any, by:Buf):
    for r in rows: self.rows[r] = frozenset({((what, by), frozenset())})
  def assume(self, cond:Sym):
    cond, side = sided(cond)
    self.rows = {r: frozenset(x for x in hs if (cond, not side) not in x[1]) or UNWRITTEN for r, hs in self.rows.items()}
  def either(self, cond:Sym, before:dict[int, Held]):
    def tag(hs:Held, taken:bool) -> Held: return frozenset((h, c | {(cond, taken)}) for h, c in hs if (cond, not taken) not in c)
    cond, side = sided(cond)
    self.rows = {**before, **{r: tag(hs, side) | tag(before.get(r, UNWRITTEN), not side) for r, hs in self.rows.items()
                              if {h for h, _ in hs} != {h for h, _ in before.get(r, UNWRITTEN)}}}
  def join(self, o:dict[int, Held]): self.rows = {r: self.held(r) | o.get(r, UNWRITTEN) for r in {**self.rows, **o}}
  def forget(self, var:Var):
    self.rows = {r: frozenset((h, frozenset(x for x in c if var not in x[0].vars())) for h, c in hs) for r, hs in self.rows.items()}
  def read(self, rows:frozenset[int], dtype:DType, what:str, bitcast:bool=False) -> tuple[set[Any], set[Buf]]:
    all_held = {h for r in rows for h, _ in self.held(r)}
    held = {h for h, _ in all_held}
    maybe = ", if the loop or when() that writes them doesn't run" if len(held) > 1 else ""
    for h in (h for h in held if isinstance(h, DType)):
      if wide(h) != wide(dtype): self.fail(f"{what} reads {dtype} from Dst rows that hold {h}: widths have different layouts")
      if h is not dtype and not bitcast: self.fail(f"{what} reads {dtype} from Dst rows that hold {h}")
    if None in held: self.fail(f"{what} reads Dst rows nothing wrote{maybe}")
    return {h for h in held if h is not None and not isinstance(h, DType)}, {by for _, by in all_held if by is not None}

# **** Placement info & tree helpers ****

@dataclass(eq=False)
class PlacedBuf:
  buf: Buf
  path: tuple[Loop|When, ...]    # enclosing Loop/When chain (root sentinel first)
  depth: int = 1
  at: int = -1                   # L1 byte address or Dst logical row (16 * tile_slot)
  phys: frozenset[int] = frozenset()
  @property
  def l1(self) -> bool: return self.buf.l1
  @property
  def is_param(self) -> bool: return self.buf.is_param
  @property
  def slot_bytes(self) -> int: return self.buf.slot_bytes
  @property
  def size(self) -> int: return self.depth * self.slot_bytes
  @property
  def all_phys(self) -> frozenset[int]: return self.phys if self.depth == 1 else self.phys | {p + HALF for p in self.phys}
  def overlaps(self, o:PlacedBuf) -> bool:
    if self.l1 != o.l1 or self.is_param or o.is_param: return False
    return self.at < o.at + o.size and o.at < self.at + self.size if self.l1 else bool(self.all_phys & o.all_phys)

def max_trips(n:int|Sym) -> int: return n if isinstance(n, int) else max(0, int(n.vmax))
def node_trips(x:Loop|When) -> int: return max_trips(x.n) if isinstance(x, Loop) else 1
def may_skip(x:Node) -> bool:
  if isinstance(x, When): return not (isinstance(x.cond, Const) and bool(x.cond.val))
  if isinstance(x, Loop): return (x.n if isinstance(x.n, int) else x.n.vmin) < 1
  return False

def stmt_bufs(s:Stmt) -> tuple[Buf, ...]:
  out: list[Buf] = []
  for b in (*s.reads, *s.writes):
    if b not in out and not b.dram: out.append(b)
  return tuple(out)

def around(root:Loop, *bufs:Buf) -> tuple[Loop|When, ...]:
  path: list[Loop|When] = [root]
  want = set(bufs)
  while len(c:=[x for x in path[-1].body if any(b in want for s in (iter_stmts(x.body) if isinstance(x, (Loop, When)) else [x]) for b in stmt_bufs(s))]) == 1 and isinstance(c[0], (Loop, When)):
    path.append(c[0])
  return tuple(path)

def items_in(scope:Loop|When, b:Buf) -> list[int]:
  return [i for i, x in enumerate(scope.body) if any(b in stmt_bufs(s) for s in (iter_stmts(x.body) if isinstance(x, (Loop, When)) else [x]))]

def interleaved(root:Loop, x:Buf, y:Buf) -> bool:
  scope = around(root, x, y)[-1]
  ix, iy = items_in(scope, x), items_in(scope, y)
  return not (max(ix) < min(iy) or max(iy) < min(ix))

# **** Auto-placement for Dst & l1_floor-aware L1 ****

def collect_bufs(root:Loop) -> dict[Buf, PlacedBuf]:
  bufs: dict[Buf, PlacedBuf] = {}
  for s in iter_stmts(root.body):
    for b in stmt_bufs(s):
      if b not in bufs:
        bufs[b] = PlacedBuf(b, around(root, b), depth=b.depth if not b.is_param else 1)
  return bufs

def place_dst(root:Loop, bufs:dict[Buf, PlacedBuf]):
  bs = [p for p in bufs.values() if not p.l1]
  if not bs: return
  prog = iter_stmts(root.body)
  idx_of = {s: i for i, s in enumerate(prog)}
  for p in bs:
    check(p.buf.dtype in FORMATS, f"Dst doesn't hold {p.buf.dtype}: {p.buf.label}")
    check(p.depth in (0, 1, 2), f"Dst has two halves (depth 1 or 2): {p.buf.label}")
    check(p.buf.shape[-2] <= 16, f"{p.buf.label}: tiles have at most 16 rows")

  # Resolve auto depth (depth == 0) per SFPU/DstBcast connected component
  parent = {p: p for p in bs}
  def find(x:PlacedBuf) -> PlacedBuf:
    while parent[x] is not x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
  for s in prog:
    if isinstance(s, (Sfpu, DstBcast)):
      ds = [bufs[b] for b in stmt_bufs(s) if b in bufs and not bufs[b].l1]
      for x in ds[1:]: parent[find(x)] = find(ds[0])
  comps: dict[PlacedBuf, list[PlacedBuf]] = {}
  for p in bs: comps.setdefault(find(p), []).append(p)
  auto_comps: list[list[PlacedBuf]] = []
  for comp in comps.values():
    exp = {p.depth for p in comp if p.depth > 0}
    if exp:
      d = next(iter(exp)) if len(exp) == 1 else 1
      for p in comp:
        if p.depth == 0: p.depth = d
      continue
    loops = len({p.path for p in comp}) == 1 and prod(node_trips(l) for l in comp[0].path) > 1
    not_acc = all(p.buf not in next(s for s in prog if p.buf in stmt_bufs(s)).reads for p in comp)
    handoff = any(len({s.risc for s in prog if p.buf in stmt_bufs(s)}) > 1 for p in comp)
    slots32 = sum(int(prod(p.buf.shape[:-2])) * (2 if wide(p.buf.dtype) else 1) for p in comp)
    d = 2 if loops and not_acc and handoff and slots32 <= 32 else 1
    for p in comp: p.depth = d
    if d == 2: auto_comps.append(comp)

  # Live intervals extended across loops
  loop_spans: list[tuple[Loop, int, int]] = []
  def walk_spans(l:Loop|When):
    lo_ops = iter_stmts(l.body)
    if isinstance(l, Loop) and lo_ops: loop_spans.append((l, idx_of[lo_ops[0]], idx_of[lo_ops[-1]]))
    for x in l.body:
      if isinstance(x, (Loop, When)): walk_spans(x)
  walk_spans(root)
  lives: dict[PlacedBuf, tuple[int, int]] = {}
  for p in bs:
    idxs = [i for i, s in enumerate(prog) if p.buf in stmt_bufs(s)]
    lo, hi = min(idxs), max(idxs)
    for l, llo, lhi in loop_spans:
      if max_trips(l.n) > 1 and any(llo <= i <= lhi for i in idxs) and (lo < llo or hi > lhi):
        lo, hi = min(lo, llo), max(hi, lhi)
    lives[p] = (lo, hi)

  fixed = [p for p in bs if p.buf.at is not None]
  todo = [p for p in bs if p.buf.at is None]
  def place_fixed():
    for p in fixed:
      at, dt = int(p.buf.at), p.buf.dtype
      n, rows, limit = int(prod(p.buf.shape[:-2])), p.buf.shape[-2], 2 * tiles_per_half(dt) // p.depth
      check(at + n <= limit, f"{p.buf.label} in slots {at}..{at+n-1}, {limit} fit at depth {p.depth}")
      p.at, p.phys = 16 * at, physical(at, n, rows, dt)
  place_fixed()
  if not todo: return

  order = sorted(todo, key=lambda p: (-int(prod(p.buf.shape[:-2])) * (2 if wide(p.buf.dtype) else 1), lives[p][0]))
  def interferes(a:PlacedBuf, b:PlacedBuf) -> bool:
    return (lives[a][0] <= lives[b][1] and lives[b][0] <= lives[a][1]) or interleaved(root, a.buf, b.buf)
  def try_place(sharing:bool) -> bool:
    placed = list(fixed)
    for p in order:
      dt, n, rows = p.buf.dtype, int(prod(p.buf.shape[:-2])), p.buf.shape[-2]
      limit = 2 * tiles_per_half(dt) // p.depth
      avoid: set[int] = set()
      for o in placed:
        if not sharing or interferes(o, p): avoid |= o.all_phys
      cands = list(range(0, limit - n + 1))
      if rows == 1 and n <= 4: cands = [a for a in cands if a % 4 == 0] + [a for a in cands if a % 4 != 0]
      for at in cands:
        phys = physical(at, n, rows, dt)
        all_p = phys if p.depth == 1 else phys | {r + HALF for r in phys}
        if not (all_p & avoid):
          p.at, p.phys = 16 * at, phys
          placed.append(p)
          break
      else: return False
    return True

  for demote in (False, True):
    if demote:
      if not auto_comps: break
      for comp in auto_comps:
        for p in comp: p.depth = 1
      place_fixed()
    if try_place(False) or try_place(True): return
  raise CompileError("TT Dst: buffers don't fit in 32 f32 / 64 bf16 tiles")

def check_dst(root:Loop, bufs:dict[Buf, PlacedBuf]) -> set[ZeroDst]:
  """Verify physical Dst rows are written before read with matching format; returns ZeroDsts read by SFPU."""
  def fail(msg): raise CompileError(f"TT: {msg}")
  st, unseen = DstState(fail), set[ZeroDst]()
  def visit(s:Stmt):
    for b in s.reads:
      if b in bufs and not bufs[b].l1:
        marked, by = st.read(bufs[b].phys, b.dtype, f"{type(s).__name__} of {b.label}")
        for w in by - {b}: check(not interleaved(root, b, w), f"{type(s).__name__} reads overwritten {w.label}")
        if isinstance(s, Sfpu): unseen.update(m for m in marked if isinstance(m, ZeroDst))
    for b in s.writes:
      if b in bufs and not bufs[b].l1:
        st.write(bufs[b].phys, s if isinstance(s, ZeroDst) else b.dtype, b)
  def walk(l:Loop|When):
    for x in l.body:
      if isinstance(x, When):
        if isinstance(x.cond, Const):
          if x.cond.val: walk(x)
          continue
        before = dict(st.rows)
        st.assume(x.cond)
        walk(x)
        st.either(x.cond, before)
      elif isinstance(x, Loop):
        mt = max_trips(x.n)
        if mt <= 0: continue
        before = dict(st.rows)
        while True:
          top = dict(st.rows)
          walk(x)
          end = dict(st.rows)
          if mt < 2: break
          st.forget(x.var)
          st.join(top)
          if st.rows == top: break
        st.rows = end
        if not isinstance(x.n, int) and x.n.vmin < 1: st.join(before)
      else: visit(x)
  walk(root)
  return unseen

def place_l1(root:Loop, bufs:dict[Buf, PlacedBuf], *, l1_limit:int=L1_END) -> int:
  """Place scratch L1 rings bottom-up from DATA_BASE up to `l1_limit` (respecting persistent l1_floor)."""
  bs = [p for p in bufs.values() if p.l1 and not p.is_param]
  for p in bs:
    if p.depth == 0:
      loops = prod(node_trips(l) for l in p.path) > 1
      p.depth = 2 if loops else 1
    if p.buf.at is not None:
      at = p.buf.at
      check(at % 64 == 0 and DATA_BASE <= at and at + p.size <= l1_limit,
            f"{p.buf.label} at {at:#x}: L1 scratch range is {DATA_BASE:#x}..{l1_limit:#x} (64B aligned)")
      p.at = at
  todo = sorted((p for p in bs if p.at < 0), key=lambda p: (p.size > 1 << 18, -p.size))
  if not todo: return max((p.at + p.size for p in bs), default=DATA_BASE)
  prog = iter_stmts(root.body)
  carries = {p: (p.buf in next(s for s in prog if p.buf in stmt_bufs(s)).reads) for p in bs}
  riscs = {p: {s.risc for s in prog if p.buf in stmt_bufs(s)} for p in bs}
  writers = {p: {s.risc for s in prog if p.buf in s.writes} for p in bs}
  hb, last_risc, last_writes = [0] * len(prog), {}, {}
  for i, s in enumerate(prog):
    m = 0
    if (prev := last_risc.get(s.risc)) is not None: m |= hb[prev] | (1 << prev)
    for b in s.reads: m |= last_writes.get(b, 0)
    hb[i] = m; last_risc[s.risc] = i
    for b in s.writes: last_writes[b] = last_writes.get(b, 0) | m | (1 << i)
  use_idxs = {p: [i for i, s in enumerate(prog) if p.buf in stmt_bufs(s)] for p in bs}
  write_idxs = {p: [i for i, s in enumerate(prog) if p.buf in s.writes] for p in bs}

  def interferes(o:PlacedBuf, b:PlacedBuf, no_cross_risc:bool, in_loop_all:bool) -> bool:
    if o.buf.at is not None or b.buf.at is not None or interleaved(root, o.buf, b.buf): return True
    scope = around(root, o.buf, b.buf)[-1]
    io, ib = items_in(scope, o.buf), items_in(scope, b.buf)
    if io[0] <= ib[-1] and ib[0] <= io[-1]: return True
    if no_cross_risc:
      earlier, later = (o, b) if io[-1] < ib[0] else (b, o)
      if not all((hb[w] >> u) & 1 for u in use_idxs[earlier] for w in write_idxs[later]): return True
      if scope is not root and node_trips(scope) > 1 and not (riscs[later] <= writers[earlier]): return True
    if scope is root: return False
    if carries[o] or carries[b]: return True
    if (o.depth > 1 and o.path[-1] is scope) or (b.depth > 1 and b.path[-1] is scope): return True
    return not in_loop_all and min(o.size, b.size) < 4096

  tiers = [(True, False, min(l1_limit, DATA_BASE + (1 << 18))), (True, False, l1_limit),
           (False, False, l1_limit), (False, True, l1_limit)]
  for demote in (False, True):
    if demote:
      auto_l1 = [p for p in todo if p.buf.depth == 0 and p.depth > 1]
      if not auto_l1: break
      for p in auto_l1: p.depth = 1
    for no_cross_risc, in_loop_all, limit in tiers:
      placed = [p for p in bs if p not in todo]
      for p in todo:
        others = sorted((o for o in placed if interferes(o, p, no_cross_risc, in_loop_all)), key=lambda o: o.at)
        at = DATA_BASE
        for o in others:
          if at + p.size <= o.at: break
          at = max(at, round_up(o.at + o.size, 64))
        p.at = at
        placed.append(p)
      l1_end = max(p.at + p.size for p in bs)
      if l1_end <= limit: return l1_end
  raise L1Overflow(f"TT L1: scratch exceeds budget {DATA_BASE:#x}..{l1_limit:#x} ({(l1_limit - DATA_BASE)//1024} KiB)")
