"""Physical Dst row geometry/tracking and L1/Dst ring placement by lifetime."""
from __future__ import annotations
from typing import Any, Callable, cast
from tinybh.dtype import DType, dtypes
from tinybh.helpers import prod, round_up
from tinybh.hw.program import DATA_BASE, L1_END, L1Overflow
from tinybh.ir.ops import Ops, Ring, UOp
from tinybh.compiler.tile import Unsupported, check, written, base, refs, const, max_trips, Op, Loop, ops, Buf, around, items, interleaved, VIEWS

# **** Physical Dst rows (1024 x 16 x 16-bit swizzled memory, 2 halves of 512 rows) ****

HALF = 512  # physical rows per half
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
  """The physical rows, in the first slot of the ring, of `tiles` tiles of `rows` rows 16 apart from slot `at`."""
  logical = [16*(at+t) + r for t in range(tiles) for r in range(rows)]
  return frozenset(p for r in logical for p in ((adj32(r), adj32(r)+8) if wide(dtype) else (adj16(r),)))

Held = frozenset[tuple[tuple[Any, UOp|None], frozenset[tuple[UOp, bool]]]]
UNWRITTEN:Held = frozenset({((None, None), frozenset())})

class State:
  """What each physical Dst row may hold and of which buffer, tagged with when() branch conditions."""
  def __init__(self, fail:Callable[[str], None]):
    self.rows:dict[int, Held] = {}
    self.fail = fail
  def held(self, r:int) -> Held: return self.rows.get(r, UNWRITTEN)
  def write(self, rows:frozenset[int], what:Any, by:UOp):
    for r in rows: self.rows[r] = frozenset({((what, by), frozenset())})
  @staticmethod
  def sided(cond:UOp) -> tuple[UOp, bool]:
    side = True
    while cond.op in (Ops.CMPNE, Ops.CMPEQ) and cond.src[0].dtype is dtypes.bool and cond.src[1].op is Ops.CONST:
      cond, side = cond.src[0], side is (bool(cond.src[1].arg) is (cond.op is Ops.CMPEQ))
    return cond, side
  def assume(self, cond:UOp):
    cond, side = self.sided(cond)
    self.rows = {r:frozenset(x for x in hs if (cond, not side) not in x[1]) or UNWRITTEN for r,hs in self.rows.items()}
  def either(self, cond:UOp, before:dict[int, Held]):
    def tag(hs:Held, taken:bool) -> Held: return frozenset((h, c | {(cond, taken)}) for h,c in hs if (cond, not taken) not in c)
    cond, side = self.sided(cond)
    self.rows = {**before, **{r:tag(hs, side) | tag(before.get(r, UNWRITTEN), not side) for r,hs in self.rows.items()
                              if {h for h,_ in hs} != {h for h,_ in before.get(r, UNWRITTEN)}}}
  def join(self, o:dict[int, Held]): self.rows = {r:self.held(r) | o.get(r, UNWRITTEN) for r in {**self.rows, **o}}
  def forget(self, changes:Callable[[UOp], bool]):
    self.rows = {r:frozenset((h, frozenset(x for x in c if not changes(x[0]))) for h,c in hs) for r,hs in self.rows.items()}
  def read(self, rows:frozenset[int], dtype:DType, what:str, bitcast:bool=False) -> tuple[set[Any], set[UOp]]:
    all_held = {h for r in rows for h,_ in self.held(r)}
    held = {h for h,_ in all_held}
    maybe = ", if the loop or when() that writes them doesn't run" if len(held) > 1 else ""
    for h in (h for h in held if isinstance(h, DType)):
      if wide(h) != wide(dtype): self.fail(f"{what} reads {dtype} from Dst rows that hold {h}: the widths have different layouts")
      if h is not dtype and not bitcast: self.fail(f"{what} reads {dtype} from Dst rows that hold {h}, use dst_bitcast if you mean it")
    if None in held: self.fail(f"{what} reads Dst rows nothing wrote{maybe}")
    return {h for h in held if h is not None and not isinstance(h, DType)}, {by for _,by in all_held if by is not None}

def place_dst(root:Loop, bufs:dict[UOp,Buf]):
  bs = [b for b in bufs.values() if not b.l1]
  if not bs: return
  prog = ops(root)
  idx_of = {o:i for i,o in enumerate(prog)}
  for b in bs:
    check(b.u.dtype in FORMATS, f"Dst doesn't hold {b.u.dtype}: {b.name}")
    check(b.depth in (0, 1, 2), f"Dst has two halves: a depth of 1 or 2, not {b.name}")
    check(b.shape[-2] <= 16, f"{b.name}: tiles have at most 16 rows")
  # Resolve auto depth (depth == 0) per SFPU/BCAST connected component (operands of one op must share depth and half).
  parent = {b:b for b in bs}
  def find(b:Buf) -> Buf:
    while parent[b] is not b: parent[b] = parent[parent[b]]; b = parent[b]
    return b
  for o in prog:
    if o.kind in ("sfpu", "bcast"):
      ds = [bufs[u] for u in (*o.reads, *o.writes) if u in bufs and not bufs[u].l1]
      for x in ds[1:]: parent[find(x)] = find(ds[0])
  comps:dict[Buf, list[Buf]] = {}
  for b in bs: comps.setdefault(find(b), []).append(b)
  auto_comps:list[list[Buf]] = []
  for comp in comps.values():
    exp = {b.depth for b in comp if b.depth > 0}
    if exp:
      d = next(iter(exp)) if len(exp) == 1 else 1
      for b in comp:
        if b.depth == 0: b.depth = d
      continue
    # Pipeline at depth=2 when every buffer loops in the same epoch, starts with a write (not an accumulator), and crosses RISCs.
    loops = len({b.path for b in comp}) == 1 and prod(max_trips(l.n) for l in comp[0].path) > 1
    not_acc = all(b.u not in next(o for o in prog if b.u in o.uses).reads for b in comp)
    handoff = any(len({o.risc for o in prog if b.u in o.uses}) > 1 for b in comp)
    slots32 = sum(int(prod(b.shape[:-2])) * (2 if wide(b.u.dtype) else 1) for b in comp)
    d = 2 if loops and not_acc and handoff and slots32 <= 32 else 1
    for b in comp: b.depth = d
    if d == 2: auto_comps.append(comp)
  # Live intervals in program order, extended across any multi-trip loop a buffer crosses.
  loop_spans:list[tuple[Loop, int, int]] = []
  def walk_spans(l:Loop):
    lo_ops = ops(l)
    if l.r is not None and lo_ops: loop_spans.append((l, idx_of[lo_ops[0]], idx_of[lo_ops[-1]]))
    for x in l.body:
      if isinstance(x, Loop): walk_spans(x)
  walk_spans(root)
  lives:dict[Buf, tuple[int, int]] = {}
  for b in bs:
    idxs = [i for i,o in enumerate(prog) if b.u in o.bufs]
    lo, hi = min(idxs), max(idxs)
    for l,llo,lhi in loop_spans:
      if max_trips(l.n) > 1 and any(llo <= i <= lhi for i in idxs) and (lo < llo or hi > lhi):
        lo, hi = min(lo, llo), max(hi, lhi)
    lives[b] = (lo, hi)
  fixed = [b for b in bs if b.ring.at is not None]
  todo = [b for b in bs if b.ring.at is None]
  def place_fixed():
    for b in fixed:
      at, dt = cast(int, b.ring.at), b.u.dtype
      n, rows, limit = int(prod(b.shape[:-2])), b.shape[-2], 2*tiles_per_half(dt)//b.depth
      check(at + n <= limit, f"{b.name} in slots {at} to {at+n-1}, {limit} fit at depth {b.depth}")
      b.at, b.phys = 16*at, physical(at, n, rows, dt)
  place_fixed()
  if not todo: return
  # Place largest / earliest auto buffers first; try disjoint slots, then live-interval reuse; if depth=2 auto buffers don't fit, demote to 1.
  order = sorted(todo, key=lambda b: (-int(prod(b.shape[:-2])) * (2 if wide(b.u.dtype) else 1), lives[b][0]))
  def interferes(a:Buf, b:Buf) -> bool:
    return (lives[a][0] <= lives[b][1] and lives[b][0] <= lives[a][1]) or interleaved(root, a.u, b.u)
  def try_place(sharing:bool) -> bool:
    placed = list(fixed)
    for b in order:
      dt, n, rows = b.u.dtype, int(prod(b.shape[:-2])), b.shape[-2]
      limit = 2*tiles_per_half(dt)//b.depth
      avoid:set[int] = set()
      for o in placed:
        if not sharing or interferes(o, b): avoid |= o.all_phys
      # Prefer 4-tile alignment for 1-row buffers (up to 4 tiles) so strided PACR triggers.
      cands = list(range(0, limit - n + 1))
      if rows == 1 and n <= 4: cands = [a for a in cands if a % 4 == 0] + [a for a in cands if a % 4 != 0]
      for at in cands:
        phys = physical(at, n, rows, dt)
        all_p = phys if b.depth == 1 else phys | {p + HALF for p in phys}
        if not (all_p & avoid):
          b.at, b.phys = 16*at, phys
          placed.append(b)
          break
      else: return False
    return True
  for demote in (False, True):
    if demote:
      if not auto_comps: break
      for comp in auto_comps:
        for b in comp: b.depth = 1
      place_fixed()
    if try_place(False) or try_place(True): return
  table = "\n".join(f"  {int(prod(b.shape[:-2])):>3} tiles (depth {b.depth}), ops {lives[b][0]}..{lives[b][1]}: {b.name}"
                    for b in sorted(bs, key=lambda b: lives[b]))
  raise Unsupported(f"TT Dst: buffers don't fit in 32 f32 / 64 bf16 tiles:\n{table}")
def check_dst(root:Loop, bufs:dict[UOp,Buf], lines:dict[Op,str|None]) -> set[Op]:
  """What each op reads was written, in that format, by the op before it. Returns the stores of 0 whose rows an SFPU op reads: ZEROACC only marks
  them, which that doesn't see"""
  def fail(msg): raise Unsupported(f"TT: {msg}")
  st, unseen = State(fail), set[Op]()
  def visit(o:Op):
    for u,view in [(u, next((a for a in (o.out, *o.args) if isinstance(a, UOp) and a.op in VIEWS and base(a) is u),
                            u)) for u in o.reads if u in bufs]:
      if (b:=bufs[u]).l1: continue
      marked, by = st.read(b.phys, view.dtype, f"{o.kind} of {b.name}", bitcast=view.dtype is not u.dtype)
      # what lies there may be read as another buffer, but not where the two take turns: then it's one that was overwritten
      for w in by - {u}: check(not interleaved(root, u, w), f"{o.kind} of {b.name} reads what {bufs[w].name} has overwritten")
      if o.kind == "sfpu": unseen.update(marked)
    for u in o.writes:
      if not bufs[u].l1: st.write(bufs[u].phys, o if o.kind == "zero" else u.dtype, u)
  def walk(l:Loop):
    for x in l.body:
      if isinstance(x, Op):
        with written(lines[x]): visit(x)
      elif (cond:=x.cond) is not None and const(cond) is None:
        before = dict(st.rows)
        st.assume(cond)
        walk(x)
        st.either(cond, before)
      elif max_trips(x.n) > 0:
        # once around after another until nothing new gets to the top, then on from there or, if it may not run, from before it
        before = dict(st.rows)
        while True:
          top = dict(st.rows)
          walk(x)
          end = dict(st.rows)
          if max_trips(x.n) < 2: break
          st.forget(lambda c: cast(UOp, x.r) in c.ranges or bool(refs(c)))
          st.join(top)
          if st.rows == top: break
        st.rows = end
        if not isinstance(x.n, int) and x.n.vmin < 1: st.join(before)
  walk(root)
  return unseen


def place_l1(root:Loop, bufs:dict[UOp,Buf]) -> int:
  bs = [b for b in bufs.values() if b.l1 and not b.is_param]
  for b in bs:
    if (at:=cast(Ring, b.ring).at) is not None:
      check(at % 64 == 0 and DATA_BASE <= at and at + b.size <= L1_END,
            f"{b.name} at {at:#x}: L1 for buffers is {DATA_BASE:#x} to {L1_END:#x}, by 64")
      b.at = at
  todo = sorted((b for b in bs if b.at < 0), key=lambda b: (b.size > 1 << 18, -b.size))
  if not todo:
    return max((b.at + b.size for b in bs), default=DATA_BASE)
  prog = ops(root)
  carries = {b: (b.u in (first:=next(o for o in prog if b.u in o.bufs)).reads or b.u in first.loads) for b in bs}
  riscs = {b: {o.risc for o in prog if b.u in o.bufs} for b in bs}
  writers = {b: {o.risc for o in prog if b.u in o.writes} for b in bs}
  # Forward happens-before bitmask per op (same-RISC program order + RAW buffer deps): reusing an earlier buffer
  # whose every use already happens-before every write of the later buffer adds zero WAR sync stalls.
  hb, last_risc, last_writes = [0]*len(prog), dict[int, int](), dict[UOp, int]()
  for i, o in enumerate(prog):
    m = 0
    if (prev:=last_risc.get(o.risc)) is not None: m |= hb[prev] | (1 << prev)
    for u in (*o.reads, *o.loads): m |= last_writes.get(u, 0)
    hb[i] = m
    last_risc[o.risc] = i
    for u in o.writes: last_writes[u] = last_writes.get(u, 0) | m | (1 << i)
  use_idxs = {b: [i for i, o in enumerate(prog) if b.u in o.bufs] for b in bs}
  write_idxs = {b: [i for i, o in enumerate(prog) if b.u in o.writes] for b in bs}
  has_l1_param = any(b.l1 and b.is_param for b in bufs.values())
  def interferes(o:Buf, b:Buf, no_cross_risc:bool, in_loop_all:bool) -> bool:
    if o.ring.at is not None or b.ring.at is not None or interleaved(root, o.u, b.u): return True
    scope = around(root, o.u, b.u)[-1]
    io, ib = items(scope, o.u), items(scope, b.u)
    if io[0] <= ib[-1] and ib[0] <= io[-1]: return True
    if no_cross_risc:
      earlier, later = (o, b) if io[-1] < ib[0] else (b, o)
      if not all((hb[w] >> u) & 1 for u in use_idxs[earlier] for w in write_idxs[later]): return True
      if scope is not root and max_trips(scope.n) > 1 and not (riscs[later] <= writers[earlier]): return True
    if scope is root: return False
    # Never share across a pipelined ring at this loop, or a buffer carrying state across iterations.
    if carries[o] or carries[b]: return True
    if (o.depth > 1 and o.path[-1] is scope) or (b.depth > 1 and b.path[-1] is scope): return True
    return not in_loop_all and min(o.size, b.size) < 4096
  # Place scratch bottom-up from DATA_BASE (rings <= 256 KiB first, then larger buffers) so persistent L1 tensors can grow down from L1_END.
  # Avoid aliasing buffers across different RISCs (which creates false WAR stalls like TRISC0 -> BRISC) whenever they fit.
  tiers = [(True, False, min(L1_END, DATA_BASE + (1 << 18)))]
  if not has_l1_param: tiers.append((True, False, L1_END))
  tiers += [(False, False, L1_END), (False, True, L1_END)]
  for no_cross_risc, in_loop_all, limit in tiers:
    placed = [b for b in bs if b not in todo]
    for b in todo:
      others = sorted((o for o in placed if interferes(o, b, no_cross_risc, in_loop_all)), key=lambda o: o.at)
      at = DATA_BASE
      for o in others:
        if at + b.size <= o.at: break
        at = max(at, round_up(o.at + o.size, 64))
      b.at = at
      placed.append(b)
    l1_end = max(b.at + b.size for b in bs)
    if l1_end <= limit: return l1_end
  lives = {b: (items(root, b.u)[0], items(root, b.u)[-1]) for b in bs}
  table = "\n".join(f"  {b.size:>9} bytes, steps {lives[b][0]} to {lives[b][1]}: {b.name}" for b in sorted(bs, key=lambda b: lives[b]))
  raise L1Overflow(f"TT L1: {L1_END - DATA_BASE} bytes of buffers fit at once, these need more:\n{table}")
