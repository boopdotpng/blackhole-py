"""Physical Dst row tracking and l1_floor-aware L1/Dst ring placement for TileIR."""
from __future__ import annotations
from dataclasses import dataclass, replace
import functools, math
from typing import Any, Callable
from tinybh.dtype import DType, dtypes
from tinybh.helpers import prod, round_up
from tinybh.hw.program import DATA_BASE, GRID_ROWS, L1_END, L1Overflow
from tinybh.kernel.ir import (Copy, Elw, Fill, Gather, Group, LConst, MATH, Mov, Mvmul, SfpMacro, Loop, Node, PACK, Pack, Sfpu, Stmt,
                              UNPACK, Unpack, When, ZeroDst, bind_lane, effect, iter_stmts, scalar_views)
from tinybh.kernel.sym import Const, Sym, Var, core_mask_upper, eval_core_mask, fmt_core_mask, is_core_only, sided
from tinybh.kernel.view import Buf, View

class CompileError(NotImplementedError): pass
def check(cond, msg:str):
  if not cond: raise CompileError(f"TT: {msg}")

# **** Physical Dst rows (1024 x 16 x 16-bit swizzled memory, 2 halves of 512 rows) ****

HALF = 512
FORMATS = (dtypes.float32, dtypes.bfloat16, dtypes.float16, dtypes.int32, dtypes.i16, dtypes.u16)

def adj16(r:int) -> int: return (r & 0x3c7) ^ ((r & 0x30) >> 1) ^ ((r & 8) << 2)
def adj32_noswizzle(r:int) -> int:
  r = adj16(r)
  return ((r & 0x1f8) << 1) | (r & 0x207)
def adj32(r:int) -> int:
  r = adj16(r)
  r = (r & 0x3f3) ^ ((r & 0x18) >> 1) ^ ((r & 4) << 1)
  return ((r & 0x1f8) << 1) | (r & 0x207)

def wide(dtype:DType) -> bool: return dtype.itemsize == 4
def tiles_per_half(dtype:DType) -> int: return 16 if wide(dtype) else 32
def half_rows(dtype:DType) -> int: return 16 * tiles_per_half(dtype)

@functools.lru_cache(maxsize=1024)
def physical(at:int, tiles:int, rows:int, dtype:DType) -> frozenset[int]:
  """0..1023 name data rows. 1024..2047 name independently addressed DstRowValid bits."""
  logical = (16*t + r for t in range(at, at+tiles) for r in range(rows))
  if wide(dtype):
    return frozenset(p for r in logical for p in (adj32(r), adj32(r)+8, 1024+adj32_noswizzle(r)))
  return frozenset(p for r in logical for p in (adj16(r), 1024+adj16(r)))

# Two writers can only update separate groups of 256 rows or separate lanes
# modulo eight. ZEROACC excludes every other writer, even on the other half.
PORT_SHIFT = 2 * 1024  # one bit per Dst data row and per validity bit
ALL_PORTS = (1<<32)-1

@functools.lru_cache(maxsize=1024)
def write_ports(rows):
  return sum(1 << i for i in {(r-1024)//256*8 + r%8 for r in rows if r >= 1024})

Held = frozenset[tuple[tuple[Any, Buf|None], frozenset[tuple[Sym, bool]]]]
UNWRITTEN: Held = frozenset({((None, None), frozenset())})

class DstState:
  """Tracks what each physical Dst row holds across Loop/When control flow."""
  def __init__(self, fail:Callable[[str], None]):
    self.rows: dict[int, Held] = {}
    self.fail = fail
  def held(self, r:int) -> Held: return self.rows.get(r, UNWRITTEN)
  def write(self, rows:frozenset[int], what:Any, by:Buf):
    value = frozenset({((what, by), frozenset())})
    self.rows.update(dict.fromkeys(rows, value))
  def assume(self, cond:Sym):
    cond, side = sided(cond)
    @functools.cache
    def select(hs): return frozenset(x for x in hs if (cond, not side) not in x[1]) or UNWRITTEN
    self.rows = {r:select(hs) for r,hs in self.rows.items()}
  def either(self, cond:Sym, before:dict[int, Held]):
    @functools.cache
    def tag(hs:Held, taken:bool) -> Held: return frozenset((h, c | {(cond, taken)}) for h, c in hs if (cond, not taken) not in c)
    cond, side = sided(cond)
    self.rows = {**before, **{r: tag(hs, side) | tag(before.get(r, UNWRITTEN), not side) for r, hs in self.rows.items()
                              if {h for h, _ in hs} != {h for h, _ in before.get(r, UNWRITTEN)}}}
  def join(self, o:dict[int, Held]):
    @functools.cache
    def merge(a,b): return a if a == b else a | b
    self.rows = {r:merge(self.held(r), o.get(r, UNWRITTEN)) for r in self.rows.keys() | o.keys()}
  def forget(self, var:Var):
    @functools.cache
    def strip(hs): return frozenset((h, frozenset(x for x in c if var not in x[0].vars())) for h,c in hs)
    self.rows = {r:strip(hs) for r,hs in self.rows.items()}
  def read(self, rows:frozenset[int], dtype:DType, what:str, bitcast:bool=False) -> tuple[set[Any], set[Buf]]:
    all_held = {h for hs in set(map(self.held, rows)) for h,_ in hs}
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
  core_mask: int = 1             # bitmask of active cores (0..cores-1) that ever touch this buffer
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
    if (self.core_mask & o.core_mask) == 0: return False
    return self.at < o.at + o.size and o.at < self.at + self.size if self.l1 else bool(self.all_phys & o.all_phys)

def max_trips(n:int|Sym) -> int: return n if isinstance(n, int) else max(0, int(n.vmax))
def node_trips(x:Loop|When) -> int: return max_trips(x.n) if isinstance(x, Loop) else 1
def may_skip(x:Node) -> bool:
  if isinstance(x, When): return not (isinstance(x.cond, Const) and bool(x.cond.val))
  if isinstance(x, Loop): return (x.n if isinstance(x.n, int) else x.n.vmin) < 1
  return False

@functools.lru_cache(maxsize=4096)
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

# **** Core-guard normalization & auto-placement for Dst & L1 ****

def normalize_core_whens(nodes:list[Node], cores:int, mask:int|None=None) -> list[Node]:
  """Eliminate dead/tautological core-only Whens and hoist disjoint core-only Whens out of Loops."""
  if mask is None: mask = (1 << max(1, cores)) - 1
  out: list[Node] = []
  for x in nodes:
    if isinstance(x, When):
      sub = mask & core_mask_upper(x.cond, cores, GRID_ROWS)
      if sub == 0: continue
      nb = normalize_core_whens(x.body, cores, sub)
      if not nb: continue
      exact = eval_core_mask(x.cond, cores, GRID_ROWS)
      if exact is not None and (mask & exact) == mask:
        out.extend(nb)
      else:
        out.append(When(x.cond, nb))
    elif isinstance(x, Loop):
      nb = normalize_core_whens(x.body, cores, mask) if max_trips(x.n) else []
      if not nb: continue
      if all(isinstance(z, When) and is_core_only(z.cond) for z in nb):
        ws = [z for z in nb if isinstance(z, When)]
        ms = [mask & core_mask_upper(z.cond, cores, GRID_ROWS) for z in ws]
        seen = 0
        disjoint = True
        for m in ms:
          if seen & m: disjoint = False; break
          seen |= m
        if disjoint:
          for z in ws: out.append(When(z.cond, [replace(x, body=z.body)]))
          continue
      out.append(replace(x, body=nb))
    else:
      out.append(x)
  return out

def reuse_dst(body:list[Node]) -> list[Node]:
  """A pointwise operation can overwrite a dying, equally shaped operand.
  Only merge whole allocations defined in the same block. In particular, the
  last textual use of an outer value in a loop is not its last dynamic use.
  """
  first, last, aliases = {}, {}, {}
  for s in iter_stmts(body):
    for b in stmt_bufs(s):
      first.setdefault(b, s)
      last[b] = s
  def remap(x):
    return replace(x, buf=aliases.get(x.buf, x.buf), stamp=0) if isinstance(x, View) and x.buf.dst else x
  def walk(nodes):
    local = set()
    for s in nodes:
      if isinstance(s, (Loop, When)):
        yield replace(s, body=list(walk(s.body)))
        continue
      if isinstance(s, Sfpu):
        dst = s.dst.buf
        expr, args = bind_lane(s.expr, s.args)
        if first[dst] is s and not s.reduce and not s.args and dst.shape == s.dst.shape:
          for v in s.read_views:
            b = aliases.get(v.buf, v.buf)
            # A broadcast from a slice may still need the first face after
            # this operation has written it. Only reuse a pointwise operand.
            if (v.buf in local and last[v.buf] is s and v.shape == b.shape == dst.shape and v.dtype is b.dtype is dst.dtype
                and all(u.buf is not v.buf or u == v for u in s.read_views)
                and dst.depth in (None, b.depth) and dst.at in (None, b.at)):
              aliases[dst] = b
              break
        yield replace(s, dst=remap(s.dst), expr=expr, args=tuple(map(remap, args)))
      elif isinstance(s, SfpMacro): yield replace(s, dst=remap(s.dst), args=tuple(map(remap, s.args)))
      else:
        updates = {k:remap(v) for k in ('src','dst') if isinstance(v:=getattr(s,k,None), View) and v.buf.dst}
        yield replace(s, **updates) if updates else s
      local.update(b for b in s.writes if b.dst and first[b] is s)
  return list(walk(body))

def collect_bufs(root:Loop, cores:int=1) -> dict[Buf, PlacedBuf]:
  bufs: dict[Buf, PlacedBuf] = {}
  all_mask = (1 << max(1, cores)) - 1
  def walk(l:Loop|When, mask:int):
    for x in l.body:
      if isinstance(x, When): walk(x, mask & core_mask_upper(x.cond, cores, GRID_ROWS))
      elif isinstance(x, Loop):
        if isinstance(x.n, Sym):
          for v in scalar_views(x.n):
            b = v.buf
            check(b.core_mask is None or not mask & ~b.core_mask, "loop count unavailable on some workers")
            bufs.setdefault(b, PlacedBuf(b, (root,), depth=1, core_mask=mask)).core_mask |= mask
        walk(x, mask)
      else:
        for b in stmt_bufs(x):
          if b not in bufs:
            bufs[b] = PlacedBuf(b, around(root, b), depth=1 if b.is_param else (b.depth or 0), core_mask=mask)
          else:
            bufs[b].core_mask |= mask
  walk(root, all_mask)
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

  # A short logical face can still consume four, eight or sixteen rows.
  heights = {p.buf:p.buf.shape[-2] for p in bs}
  for s in prog:
    for v in (*s.write_views, *s.read_views):
      if v.buf.dst and v.dtype is v.buf.dtype:
        heights[v.buf] = max(heights[v.buf], round_up(v.shape[-2], effect(s).rows))

  # A change of width preserves a full swizzle group at aligned boundaries.
  mixed = {v.buf for s in prog for v in s.read_views if v.buf.dst and wide(v.dtype) != wide(v.buf.dtype)}

  def footprint(p, at, n):
    dt = p.buf.dtype
    rows = physical(at, n, heights[p.buf], dt)
    if p.buf in mixed:
      if at % (4 if wide(dt) else 8): raise CompileError("unaligned mixed-width Dst")
      if wide(dt): rows |= physical(at*2, n*2, 16, dtypes.bfloat16)
    return rows

  # Resolve auto depth (depth == 0) per SFPU/broadcast connected component
  parent = {p: p for p in bs}
  def find(x:PlacedBuf) -> PlacedBuf:
    while parent[x] is not x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
  for s in prog:
    if isinstance(s, (Sfpu, SfpMacro)):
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
      n, limit = int(prod(p.buf.shape[:-2])), 2 * tiles_per_half(dt) // p.depth
      check(0 <= at and at + n <= limit, f"{p.buf.label} in slots {at}..{at+n-1}, {limit} fit at depth {p.depth}")
      p.at, p.phys = 16 * at, footprint(p, at, n)
  place_fixed()
  order = sorted(todo, key=lambda p: (-int(prod(p.buf.shape[:-2])) * (2 if wide(p.buf.dtype) else 1), lives[p][0]))
  def interferes(a:PlacedBuf, b:PlacedBuf) -> bool:
    if (a.core_mask & b.core_mask) == 0: return False
    return (lives[a][0] <= lives[b][1] and lives[b][0] <= lives[a][1]) or interleaved(root, a.buf, b.buf)
  for i, a in enumerate(fixed):
    for b in fixed[:i]:
      check(not (a.overlaps(b) and interferes(a, b)), f"overlapping live Dst allocations: {a.buf.label} and {b.buf.label}")
  if not todo: return

  def try_place(sharing:bool) -> bool:
    placed = list(fixed)
    for p in order:
      dt, n, rows = p.buf.dtype, int(prod(p.buf.shape[:-2])), p.buf.shape[-2]
      limit = 2 * tiles_per_half(dt) // p.depth
      avoid: set[int] = set()
      for o in placed:
        if (o.core_mask & p.core_mask) == 0: continue
        if not sharing or interferes(o, p): avoid |= o.all_phys
      cands = list(range(0, limit - n + 1))
      if p.buf in mixed: cands = [a for a in cands if a % (4 if wide(dt) else 8) == 0]
      if rows == 1 and n <= 4: cands = [a for a in cands if a % 4 == 0] + [a for a in cands if a % 4 != 0]
      for at in cands:
        phys = footprint(p, at, n)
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

def dst_row(p:PlacedBuf, v:View) -> int:
  check(isinstance(v.offset, Const), f"Dst offset must be constant: {v.render()}")
  face = int(p.buf.shape[-2]) * 16
  check(len(v.shape) >= 2 and v.shape[-1] == 16 and 0 < v.shape[-2] <= p.buf.shape[-2] and not v.checks,
        f"invalid Dst face: {v.render()}")
  stride = face
  for n, st in zip(reversed(v.shape[:-2]), reversed(v.strides[:-2])):
    check(n == 1 or st == stride, f"non-contiguous Dst tiles: {v.render()}")
    stride *= n
  check(v.strides[-1] == 1 and (v.shape[-2] == 1 or v.strides[-2] == 16), f"non-contiguous Dst rows: {v.render()}")
  off, rem = divmod(int(v.offset.val), face)
  base, misaligned = divmod(p.at * p.buf.dtype.itemsize, v.dtype.itemsize)
  check(not rem and not misaligned and base % 16 == 0, f"unaligned Dst tile: {v.render()}")
  return base + 16 * off

def view_phys(p:PlacedBuf, v:View, granularity:int=1) -> frozenset[int]:
  rows = physical(dst_row(p, v) // 16, int(prod(v.shape[:-2])), round_up(v.shape[-2], granularity), v.dtype)
  check(rows <= p.phys, f"Dst view escapes physical allocation: {v.render()}")
  return rows

def touched(p:PlacedBuf, v:View, granularity:int):
  rows = view_phys(p,v,granularity)
  return rows if p.depth == 1 else rows | {r+HALF for r in rows}

class _ValiditySeed(Sfpu):
  """A compiler-generated padding write, never a definition of the user's value."""
  __slots__ = ()

def seed_dst_validity(root:Loop) -> frozenset[Buf]:
  """Wide writers set only one valid bit per row pair. Seed both before first use.

  Do this before placement and synchronization so the write gets a real lifetime
  and handoffs. It cannot satisfy a source-level read of uninitialized storage.
  """
  seeds = set()
  # SFPLOAD reads four rows even when only one or two will be packed.
  # A direct short unpack or MOVB2D does not initialize the inactive lanes.
  prog = iter_stmts(root.body)
  short = {v.buf for s in prog if effect(s).live for v in s.read_views if v.buf.dst and v.buf.shape[-2] < 4}
  def pad(body):
    for i in reversed(range(len(body))):
      s = body[i]
      if isinstance(s, (Loop,When)): pad(s.body)
      elif isinstance(s, (Unpack,Mov)) and effect(s).rows < 4 and any(b in short for b in s.writes):
        seed = _ValiditySeed(s.dst, LConst(0.,s.dst.dtype))
        body.insert(i, seed)
        seeds.add(seed.dst.buf)
  if short: pad(root.body)
  for b in dict.fromkeys(v.buf for s in prog for v in s.read_views
                         if v.buf.dst and wide(v.buf.dtype) and not wide(v.dtype)):
    check(b.numel % 1024 == 0, "narrow Dst read escapes backing storage. Allocate a multiple of four wide faces")
    view = View(b, (b.numel // 128, 16, 16), Const(0), (256, 16, 1), dtypes.bfloat16)
    seed = _ValiditySeed(view, LConst(0., dtypes.bfloat16))
    scope = around(root, b)[-1]
    scope.body.insert(items_in(scope, b)[0], seed)
    seeds.add(seed.dst.buf)
  return frozenset(seeds)

def _walk_dst(root:Loop, st:DstState, visit):
  """Join skipped branches and loop backedges in both logical and physical row analyses."""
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

def lower_fills(root:Loop):
  """A fill stays virtual until a read observes it. ZEROACC means zero for
  arithmetic and packing, minus infinity for GMPOOL, and is invalid for SFPU.
  Decide this on logical rows before allocating space for the chosen writer.
  """
  fills = {s.dst.buf for s in iter_stmts(root.body) if isinstance(s,Fill)}
  if not fills: return
  st, used, materialize = DstState(None), set(), set()
  def rows(v):
    check(isinstance(v.offset, Const), f"Dst offset must be constant: {v.render()}")
    if v.dtype is not v.buf.dtype: return ((v.buf,i) for i in range(v.buf.numel//16))
    start = int(v.offset)//16
    return ((v.buf,i) for i in range(start,start+v.numel//16))
  def visit(s):
    for v in s.read_views:
      if v.buf not in fills: continue
      for held in set(map(st.held,rows(v))):
        for (f,_),_ in held:
          if not isinstance(f,Fill): continue
          used.add(f)
          pool = isinstance(s,Mvmul) and s.pool
          identity = f.value == -math.inf if pool else f.value == 0 and math.copysign(1,f.value) > 0
          if (not identity or f.thread != MATH or v.dtype is not v.buf.dtype or
              not isinstance(s,(Mvmul,Elw,Pack)) or f.dst.shape[-2] != v.buf.shape[-2]):
            materialize.add(f)
    for v in s.write_views:
      if v.buf in fills: st.write(rows(v), s if isinstance(s,Fill) else v.dtype, v.buf)
  _walk_dst(root,st,visit)
  def lower(body):
    for s in body:
      if isinstance(s,(Loop,When)):
        inner = list(lower(s.body))
        if inner: yield replace(s,body=inner)
      elif not isinstance(s,Fill): yield s
      elif s in materialize: yield Sfpu(s.dst,LConst(s.value,s.dst.dtype),thread=s.thread)
      elif s in used: yield ZeroDst(s.dst)
  root.body[:] = lower(root.body)

def check_dst(root:Loop, bufs:dict[Buf, PlacedBuf]) -> set[ZeroDst]:
  """Verify physical Dst rows are written before read with matching format; returns ZeroDsts read by SFPU."""
  def fail(msg): raise CompileError(f"TT: {msg}")
  st, unseen = DstState(fail), set[ZeroDst]()
  def visit(s:Stmt):
    if isinstance(s, _ValiditySeed):
      v, b = s.dst, s.dst.buf
      # The seed may establish spare valid bits and vector padding only.
      rows = view_phys(bufs[b], v, 4)
      if v.dtype is not b.dtype: rows = frozenset(r for r in rows if r >= 1024)
      else: rows -= view_phys(bufs[b], v)
      st.write(rows, b.dtype, b)
      return
    for v in s.read_views:
      b = v.buf
      if b in bufs and not bufs[b].l1:
        marked, by = st.read(view_phys(bufs[b], v, 4 if effect(s).live else 1), b.dtype, f"{type(s).__name__} of {v.render()}")
        check(by == {b}, f"{type(s).__name__} reads overwritten {b.label}")
        if v.dtype is not b.dtype:
          check(not marked, f"reinterpreting undefined or overwritten Dst: {v.render()}")
        if effect(s).live: unseen.update(m for m in marked if isinstance(m, ZeroDst))
    for v in s.write_views:
      b = v.buf
      if b in bufs and not bufs[b].l1:
        check(v.dtype is b.dtype, "a reinterpreted Dst view is read-only")
        check(v.shape[-2] == b.shape[-2] or v.shape[-2] % effect(s).rows == 0, "Dst write would overwrite adjacent rows")
        st.write(view_phys(bufs[b], v, effect(s).rows), s if isinstance(s, ZeroDst) else v.dtype, b)
  _walk_dst(root,st,visit)
  return unseen

def _buf_tag(p:PlacedBuf) -> str:
  nm = p.buf.name or f"b{p.buf.id}"
  return f"{nm} ({p.buf.origin})" if p.buf.origin else nm

def _scope_tag(p:PlacedBuf) -> str:
  parts = [f"loop {n.var.name}" if isinstance(n, Loop) else f"if {n.cond.render()}" for n in p.path[1:]]
  return " / ".join(parts) if parts else "kernel"

def _fmt_l1_table(items:list[PlacedBuf], cores:int) -> str:
  lines = []
  for p in sorted(items, key=lambda x: -x.size):
    shp = "x".join(map(str, p.buf.shape))
    at_s = f" @{p.at:#x}" if p.at >= 0 else ""
    lines.append(f"  {_buf_tag(p):<28s} {p.buf.dtype.name}[{shp}] d={p.depth:<2d} {p.size / 1024:6.1f} KiB  "
                 f"[{fmt_core_mask(p.core_mask, cores, GRID_ROWS)}; {_scope_tag(p)}]{at_s}")
  return "\n".join(lines)

def _happens_before(root:Loop) -> list[int]:
  """Guaranteed predecessors in iter_stmts order, for L1 lifetime reuse.

  A conditional producer may order operations inside its own block. It
  cannot establish ordering after a skipped branch or zero-trip loop.
  """
  hb = []
  def walk(body, risc, writes):
    for s in body:
      if isinstance(s, (Loop,When)):
        if may_skip(s): walk(s.body, risc.copy(), writes.copy())
        else: walk(s.body, risc, writes)
        continue
      before = risc.get(s.risc, 0)
      for b in s.reads: before |= writes.get(b, 0)
      risc[s.risc] = before | (1 << len(hb))
      hb.append(before)
      for b in s.writes: writes[b] = writes.get(b, 0) | risc[s.risc]
  walk(root.body, {}, {})
  return hb

def place_l1(root:Loop, bufs:dict[Buf, PlacedBuf], *, data_base:int=DATA_BASE, l1_limit:int=L1_END, cores:int=1) -> int:
  """Core-mask-aware, deterministic L1 allocator from `data_base` up to `l1_limit` with `d=auto` (depth==0) cranking."""
  bs = [p for p in bufs.values() if p.l1 and not p.is_param]
  limits = (l1_limit,)*cores if isinstance(l1_limit, int) else tuple(l1_limit)
  if len(limits) < cores or not all(DATA_BASE <= x <= L1_END for x in limits): raise ValueError("invalid per-core L1 limits")
  if data_base > min(limits[:cores]): raise L1Overflow("code overlaps persistent L1")
  if not bs: return data_base
  ends = {p:min(limits[c] for c in range(cores) if p.core_mask >> c & 1) for p in bs}
  prog = iter_stmts(root.body)
  # A Gather can arrive before the receiving worker reaches this statement.
  incoming = {s.dst.buf for s in prog if isinstance(s, Copy) and isinstance(s.route, Gather)}
  carries = {p: (p.buf in next(s for s in prog if p.buf in stmt_bufs(s)).reads) for p in bs}
  riscs = {p: {s.risc for s in prog if p.buf in stmt_bufs(s)} for p in bs}
  writers = {p: {s.risc for s in prog if p.buf in s.writes} for p in bs}
  has_tensix = {p: any(r in (UNPACK, PACK) for r in riscs[p]) for p in bs}
  hb = _happens_before(root)
  use_idxs = {p: [i for i, s in enumerate(prog) if p.buf in stmt_bufs(s)] for p in bs}
  write_idxs = {p: [i for i, s in enumerate(prog) if p.buf in s.writes] for p in bs}

  # Successive multicast waves can be ordered by an UNPACK -> DMA
  # handoff on each worker, followed by a one-time group rendezvous.
  waves = {p for p in bs if not carries[p] and len(write_idxs[p]) == 1
           and isinstance((op := prog[write_idxs[p][0]]), Copy) and op.src.buf.dram and isinstance(op.route, Group)
           and all(z.risc == UNPACK for z in prog if p.buf in z.reads)}

  # Packed slabs are local to a wave. An add on later K slices is a
  # dependence inside the wave. The final store releases the entire slab
  # before the next wave's first write, including the outer loop backedge.
  slabs = {p for p in bs if any(isinstance(prog[i], Pack) for i in write_idxs[p])
           and all(isinstance(prog[i], Pack) or isinstance(prog[i], Copy) and prog[i].route is None for i in use_idxs[p])
           and isinstance(prog[use_idxs[p][-1]], Copy) and prog[use_idxs[p][-1]].dst.buf.dram}

  # Initialize flexible `depth=None` (buf.depth is None) rings up to depth=8, capped to fit budget & <256 KiB Tensix zone
  auto_bufs: set[PlacedBuf] = set()
  for p in bs:
    limit = ends[p]
    budget = limit - data_base
    if p.buf.depth is None:
      trips = prod(node_trips(l) for l in p.path)
      if trips > 1 and len(riscs[p]) > 1 and not carries[p] and p.buf not in incoming:
        cap = (1 << 18) if has_tensix[p] else budget
        max_d = max(1, min(trips, 8, budget // max(1, p.slot_bytes), max(2, cap // max(1, p.slot_bytes))))
        p.depth = max_d
        if max_d > 1: auto_bufs.add(p)
      else:
        p.depth = 1
    if p.size > budget:
      raise L1Overflow(f"TT L1: single buffer exceeds {budget / 1024:.0f} KiB budget ({data_base:#x}..{limit:#x}):\n"
                       + _fmt_l1_table([p], cores))
    if p.buf.at is not None:
      at = p.buf.at
      check(at % 64 == 0 and data_base <= at and at + p.size <= limit,
            f"{_buf_tag(p)} at {at:#x}: L1 scratch range is {data_base:#x}..{limit:#x} (64B aligned)")
      p.at = at

  fixed = [p for p in bs if p.at >= 0]
  for i,p in enumerate(fixed):
    check(not any(p.overlaps(o) for o in fixed[:i]), f"overlapping fixed L1 allocation {p.buf.label}")

  def interferes(o:PlacedBuf, b:PlacedBuf) -> bool:
    if (o.core_mask & b.core_mask) == 0: return False
    if o.buf.at is not None or b.buf.at is not None: return True
    path = around(root, o.buf, b.buf)
    scope = path[-1]
    io, ib = items_in(scope, o.buf), items_in(scope, b.buf)
    if io[0] <= ib[-1] and ib[0] <= io[-1]: return True
    earlier, later = (o, b) if io[-1] < ib[0] else (b, o)
    if later.buf in incoming: return True
    if earlier in slabs and later in slabs and earlier.depth == later.depth == 1: return False
    if earlier in waves and later in waves and prod(node_trips(l) for l in path) == 1: return False
    if not all((hb[w] >> u) & 1 for u in use_idxs[earlier] for w in write_idxs[later]): return True
    if scope is not root and node_trips(scope) > 1 and not (riscs[later] <= writers[earlier]): return True
    if scope is root: return False
    if carries[o] or carries[b]: return True
    if (o.depth > 1 and o.path[-1] is scope) or (b.depth > 1 and b.path[-1] is scope): return True
    return False

  def shrink_one(cands:list[PlacedBuf]) -> bool:
    flex = [x for x in cands if x in auto_bufs and x.depth > 1]
    if not flex: return False
    # Shrink above-2 first so double-buffering stays intact as long as possible, preferring largest total size
    above2 = [x for x in flex if x.depth > 2]
    pick = max(above2 or flex, key=lambda x: (x.size, x.depth))
    pick.depth -= 1
    return True

  while True:
    for p in bs:
      if p.buf.at is None: p.at = -1
    todo = [p for p in bs if p.at < 0]
    if not todo: return max((p.at + p.size for p in bs), default=data_base)

    # Early fail-fast per-core peak-liveness check (shrinks flexible d=auto rings before raising L1Overflow)
    seen_sets: set[frozenset[int]] = set()
    retried = False
    for cid in range(max(1, cores)):
      active = [p for p in bs if (p.core_mask >> cid) & 1]
      if not active: continue
      limit = limits[cid]
      budget = limit - data_base
      key = frozenset([limit, *(p.buf.id for p in active)])
      if key in seen_sets: continue
      seen_sets.add(key)
      spans = {p: (min(use_idxs[p]), max(use_idxs[p])) for p in active}
      for i in range(len(prog)):
        live = [p for p in active if spans[p][0] <= i <= spans[p][1] or carries[p] or p.buf.at is not None or p.buf in incoming]
        live_sz = sum(p.size for p in live)
        if live_sz > budget:
          if shrink_one(live): retried = True; break
          cx, cy = divmod(cid, GRID_ROWS)
          raise L1Overflow(
            f"TT L1: core({cx},{cy}) needs {live_sz / 1024:.1f} KiB > {budget / 1024:.0f} KiB budget "
            f"({data_base:#x}..{limit:#x}):\n" + _fmt_l1_table(live, cores))
      if retried: break
    if retried: continue

    # Deterministic single-pass first-fit: prioritize <=256 KiB Tensix-accessed buffers into the fast static-config zone
    ordered = sorted(todo, key=lambda p: (p.size > (1 << 18), not has_tensix[p], -p.size))
    placed = [p for p in bs if p.at >= 0]
    for p in ordered:
      limit = ends[p]
      budget = limit - data_base
      others = sorted((o for o in placed if interferes(o, p)), key=lambda o: o.at)
      at = data_base
      for o in others:
        if at + p.size <= o.at: break
        at = max(at, round_up(o.at + o.size, 64))
      p.at = at
      placed.append(p)
      if p.at + p.size > limit:
        clash = [o for o in placed if o is p or interferes(o, p)]
        if shrink_one(clash): retried = True; break
        raise L1Overflow(
          f"TT L1: placement of {_buf_tag(p)} reaches {p.at + p.size:#x} > {limit:#x} "
          f"(budget {budget / 1024:.0f} KiB; interfering set = {sum(x.size for x in clash) / 1024:.1f} KiB):\n"
          + _fmt_l1_table(clash, cores))
    if not retried:
      return max(p.at + p.size for p in bs)
