"""Physical Dst row tracking and l1_floor-aware L1/Dst ring placement."""
from __future__ import annotations
from collections.abc import Iterable
from collections import defaultdict
from dataclasses import dataclass, replace
import functools, math
from typing import Any, Callable
from tinybh.arch import DST_BF16_FACES, DST_F32_FACES, FACE_COLS
from tinybh.dtype import DType, dtypes
from tinybh.helpers import prod, round_up
from tinybh.hw.program import DATA_BASE, GRID_ROWS, L1_END, L1Overflow
from tinybh.kernel.ir import (Copy, Elw, Fill, Gather, LConst, MATH, Mov, Mvmul, SfpMacro, Node, PACK, Pack,
                              Scope, Sfpu, Stmt, UNPACK, Unpack, ZeroDst, bind_lane, effect, iter_stmts,
                              rewrite, scalar_views, walk_nodes)
from tinybh.kernel.sym import Const, Sym, Var, core_mask_upper, fmt_core_mask, is_core_only, sided
from tinybh.kernel.view import Buf, View

class CompileError(NotImplementedError): pass
def check(cond, msg:str):
  if not cond: raise CompileError(f"TT: {msg}")

# **** Physical Dst rows (1024 x 16 x 16-bit swizzled memory, 2 halves of 512 rows) ****

HALF = DST_BF16_FACES * FACE_COLS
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
def tiles_per_half(dtype:DType) -> int: return DST_F32_FACES if wide(dtype) else DST_BF16_FACES
def half_rows(dtype:DType) -> int: return 16 * tiles_per_half(dtype)

@functools.lru_cache(maxsize=1024)
def physical(at:int, tiles:int, rows:int, dtype:DType, start:int=0) -> frozenset[int]:
  """0..1023 name data rows. 1024..2047 name independently addressed DstRowValid bits."""
  logical = (16*t + start + r for t in range(at, at+tiles) for r in range(rows))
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
  """Tracks what each physical Dst row holds across Scope control flow."""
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
    maybe = ", if the loop or on() that writes them doesn't run" if len(held) > 1 else ""
    for h in (h for h in held if isinstance(h, DType)):
      if wide(h) != wide(dtype): self.fail(f"{what} reads {dtype} from Dst rows that hold {h}: widths have different layouts")
      if h is not dtype and not bitcast: self.fail(f"{what} reads {dtype} from Dst rows that hold {h}")
    if None in held: self.fail(f"{what} reads Dst rows nothing wrote{maybe}")
    return {h for h in held if h is not None and not isinstance(h, DType)}, {by for _, by in all_held if by is not None}

# **** Placement info & tree helpers ****

@dataclass(eq=False)
class PlacedBuf:
  buf: Buf
  path: tuple[Scope, ...]        # enclosing Scope chain (root sentinel first)
  depth: int = 1
  at: int = -1                   # L1 byte address or Dst logical row (16 * tile_slot)
  phys: frozenset[int] = frozenset()
  live: tuple[int, int] = (0,0)  # first / last lowered Dst use, including loop carries
  core_mask: int = 1             # bitmask of active cores (0..cores-1) that ever touch this buffer
  trips = property(lambda self: prod(l.trips for l in self.path))
  faces = property(lambda self: prod(self.buf.shape[:-2]))
  slots = property(lambda self: self.faces * (2 if wide(self.buf.dtype) else 1))
  l1 = property(lambda self: self.buf.l1)
  is_param = property(lambda self: self.buf.is_param)
  slot_bytes = property(lambda self: self.buf.slot_bytes)
  size = property(lambda self: self.depth * self.slot_bytes)
  all_phys = property(lambda self: self.phys if self.depth == 1 else self.phys | {p + HALF for p in self.phys})
  def overlaps(self, o:PlacedBuf) -> bool:
    if self.l1 != o.l1 or self.is_param or o.is_param: return False
    if (self.core_mask & o.core_mask) == 0: return False
    return self.at < o.at + o.size and o.at < self.at + self.size if self.l1 else bool(self.all_phys & o.all_phys)

@functools.lru_cache(maxsize=4096)
def stmt_bufs(s:Stmt) -> tuple[Buf, ...]:
  return tuple(dict.fromkeys((*s.reads, *s.writes)))

@functools.lru_cache(maxsize=128)
def _positions(scope:Scope):
  """First and last immediate child touching each buffer, including nested uses."""
  spans = {}
  for i,x in enumerate(scope.body):
    for b in _positions(x) if isinstance(x,Scope) else stmt_bufs(x):
      spans[b] = (spans[b][0] if b in spans else i, i)
  return spans

def around(root:Scope, *bufs:Buf) -> tuple[Scope, ...]:
  path = [root]
  while True:
    positions = _positions(path[-1])
    i = positions[bufs[0]][0]
    child = path[-1].body[i]
    if not isinstance(child,Scope) or any(positions[b] != (i,i) for b in bufs): return tuple(path)
    path.append(child)

def ordered_buffers(scope:Scope, a:PlacedBuf, b:PlacedBuf):
  """Return the lifetime order of two buffers, or None if they interleave."""
  pos = _positions(scope)
  x,y = pos[a.buf],pos[b.buf]
  if x[1] < y[0]: return a,b
  if y[1] < x[0]: return b,a

def _uses(prog, bufs):
  # One ordered index for both allocators. Keep statement positions for happens-before.
  uses = defaultdict(dict)
  for i,s in enumerate(prog):
    for b in stmt_bufs(s):
      if b in bufs: uses[bufs[b]][i] = s
  return uses

# **** Core-guard normalization & auto-placement for Dst & L1 ****

def normalize_core_scopes(nodes:Iterable[Node], cores:int, mask:int|None=None) -> tuple[Node, ...]:
  """Eliminate dead/tautological core-only guards and hoist disjoint core-only guards out of loops."""
  if mask is None: mask = (1 << max(1, cores)) - 1
  out = []
  for x in nodes:
    if not isinstance(x,Scope):
      out.append(x)
      continue
    sub = mask & core_mask_upper(x.cond, cores, GRID_ROWS) if x.is_guard else mask
    if not sub or not x.trips or not (body := normalize_core_scopes(x.body, cores, sub)): continue
    if x.is_guard and sub == mask and is_core_only(x.cond):
      out.extend(body)
    elif x.is_loop and all(isinstance(g,Scope) and g.is_guard and is_core_only(g.cond) for g in body):
      masks = [mask & core_mask_upper(g.cond, cores, GRID_ROWS) for g in body]
      if sum(m.bit_count() for m in masks) == functools.reduce(int.__or__, masks).bit_count():
        out.extend(g.with_body((x.with_body(g.body),)) for g in body)
      else: out.append(x.with_body(body))
    else: out.append(x.with_body(body))
  return tuple(out)

def reuse_dst(body:Iterable[Node]) -> tuple[Node, ...]:
  """A pointwise operation can overwrite a dying, equally shaped operand.
  Only merge whole allocations defined in the same block. In particular, the
  last textual use of an outer value in a loop is not its last dynamic use.
  """
  seq = tuple(body)
  first, last, aliases = {}, {}, {}
  for s in iter_stmts(seq):
    for b in stmt_bufs(s):
      first.setdefault(b, s)
      last[b] = s
  def remap(x):
    return replace(x, buf=aliases.get(x.buf, x.buf), stamp=0) if isinstance(x, View) and x.buf.dst else x
  def walk(nodes):
    local = set()
    for s in nodes:
      if isinstance(s, Scope):
        yield s.with_body(walk(s.body))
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
  return tuple(walk(seq))

def collect_bufs(root:Scope, cores:int=1) -> dict[Buf, PlacedBuf]:
  bufs: dict[Buf, PlacedBuf] = {}
  masks = {root:(1 << max(1,cores))-1}
  for x,path in walk_nodes(root.body,(root,)):
    mask = masks[path[-1]]
    if isinstance(x, Scope):
      masks[x] = mask & core_mask_upper(x.cond, cores, GRID_ROWS) if x.is_guard else mask
      if x.is_loop and isinstance(x.n, Sym):
        for v in scalar_views(x.n):
          b = v.buf
          check(b.core_mask is None or not mask & ~b.core_mask, "loop count unavailable on some workers")
          bufs.setdefault(b, PlacedBuf(b, (root,), core_mask=mask)).core_mask |= mask
    else:
      for b in stmt_bufs(x):
        if b not in bufs: bufs[b] = PlacedBuf(b, around(root,b), depth=1 if b.is_param else b.depth or 0, core_mask=mask)
        else: bufs[b].core_mask |= mask
  return bufs

def peak_dst(places, focus=None):
  """Maximum simultaneously live FP32 equivalents on one worker, optionally during one lifetime."""
  bs = [p for p in places if not p.l1]
  mask = focus.core_mask if focus else (1 << max((p.core_mask.bit_length() for p in bs),default=0))-1
  groups = {tuple(p for p in bs if p.core_mask >> i & 1) for i in range(mask.bit_length()) if mask >> i & 1}
  peak, at, live = 0,0,()
  for group in groups:
    events = defaultdict(int)
    for p in group:
      start,end = p.live
      if focus: start,end = max(start,focus.live[0]),min(end,focus.live[1])
      if start > end: continue
      events[start] += p.slots*p.depth
      events[end+1] -= p.slots*p.depth
    demand = 0
    for i in sorted(events):
      demand += events[i]
      if demand > peak: peak,at,live = demand,i,group
  return peak/2, at, [p for p in live if p.live[0] <= at <= p.live[1]]

def place_dst(root:Scope, bufs:dict[Buf, PlacedBuf]):
  bs = [p for p in bufs.values() if not p.l1]
  if not bs: return
  prog = iter_stmts(root.body)
  uses = _uses(prog, bufs)
  idx_of = {s:i for i,s in enumerate(prog)}
  for p in bs:
    check(p.buf.dtype in FORMATS, f"Dst doesn't hold {p.buf.dtype}: {p.buf.label}")
    check(p.depth in (0, 1, 2), f"Dst has two halves (depth 1 or 2): {p.buf.label}")
    check(p.buf.shape[-2] <= 16, f"{p.buf.label}: tiles have at most 16 rows")

  # A short logical face can still consume four, eight or sixteen rows.
  heights = {p.buf:p.buf.shape[-2] for p in bs}
  for s in prog:
    for v in (*s.write_views, *s.read_views):
      if v.buf.dst and v.dtype is v.buf.dtype and not v.regrouped:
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
  auto = []
  for comp in comps.values():
    explicit = {p.depth for p in comp if p.depth}
    if explicit: depth = min(explicit)
    else:
      loop = len({p.path for p in comp}) == 1 and comp[0].trips > 1
      carried = any(p.buf in prog[min(uses[p])].reads for p in comp)
      handoff = any(len({s.risc for s in uses[p].values()}) > 1 for p in comp)
      depth = 2 if loop and not carried and handoff and sum(p.slots for p in comp) <= 32 else 1
      if depth == 2: auto.extend(comp)
    for p in comp: p.depth = p.depth or depth

  # Live intervals extended across loops
  loop_spans = [(idx_of[ops[0]],idx_of[ops[-1]]) for l,_ in walk_nodes((root,))
                if isinstance(l,Scope) and l.is_loop and l.trips > 1 and (ops := iter_stmts(l.body))]
  lives: dict[PlacedBuf, tuple[int, int]] = {}
  for p in bs:
    idxs = uses[p]
    lo, hi = min(idxs), max(idxs)
    for llo, lhi in loop_spans:
      if any(llo <= i <= lhi for i in idxs) and (lo < llo or hi > lhi):
        lo, hi = min(lo, llo), max(hi, lhi)
    lives[p] = p.live = (lo, hi)

  fixed = [p for p in bs if p.buf.at is not None]
  todo = [p for p in bs if p.buf.at is None]
  for p in fixed:
    at, limit = p.buf.at, 2 * tiles_per_half(p.buf.dtype) // p.depth
    check(0 <= at and at+p.faces <= limit, f"{p.buf.label} in slots {at}..{at+p.faces-1}, {limit} fit at depth {p.depth}")
    p.at, p.phys = 16*at, footprint(p, at, p.faces)
  order = sorted(todo, key=lambda p: (-p.slots, lives[p][0]))
  def interferes(a:PlacedBuf, b:PlacedBuf) -> bool:
    if (a.core_mask & b.core_mask) == 0: return False
    return (lives[a][0] <= lives[b][1] and lives[b][0] <= lives[a][1]) or not ordered_buffers(around(root,a.buf,b.buf)[-1],a,b)
  for i, a in enumerate(fixed):
    for b in fixed[:i]:
      check(not (a.overlaps(b) and interferes(a, b)), f"overlapping live Dst allocations: {a.buf.label} and {b.buf.label}")
  if not todo: return

  failed = None
  def try_place(sharing:bool) -> bool:
    nonlocal failed
    placed = list(fixed)
    for p in order:
      dt, n = p.buf.dtype, p.faces
      avoid = set().union(*(o.all_phys for o in placed if o.core_mask & p.core_mask and (not sharing or interferes(o,p))))
      align = (4 if wide(dt) else 8) if p.buf in mixed else 1
      cands = range(0, 2 * tiles_per_half(dt) // p.depth - n + 1, align)
      if p.buf.shape[-2] == 1 and n <= 4: cands = sorted(cands,key=lambda a: a%4 != 0)
      for at in cands:
        p.at, p.phys = 16*at, footprint(p,at,n)
        if p.all_phys.isdisjoint(avoid):
          placed.append(p)
          break
      else:
        failed = p
        return False
    return True

  for demote in (False, True):
    if demote:
      if not auto: break
      for p in auto: p.depth = 1
    if try_place(False) or try_place(True): return
  peak,at,active = peak_dst(bs,failed)
  sizes = ", ".join(f"{_buf_tag(p)} [{p.faces} {p.buf.dtype.name} tile{'s' if p.faces != 1 else ''}, depth {p.depth}]" for p in active)
  raise CompileError(f"TT Dst: buffers don't fit in {2*DST_F32_FACES} f32 / {2*DST_BF16_FACES} bf16 tiles at {_buf_tag(failed)}. "
                     f"Peak pressure {peak:g} FP32-equivalent tiles at {prog[at].origin or f'statement {at}'}. Live values: {sizes}")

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

def dst_rows(p:PlacedBuf, v:View):
  check(v.dtype is p.buf.dtype, "cannot regroup a reinterpreted Dst view")
  height = p.buf.shape[-2]
  return [p.at + 16*(i//height) + i%height for i in v.dst_rows()]

def view_phys(p:PlacedBuf, v:View, granularity:int=1) -> frozenset[int]:
  if v.regrouped:
    check(granularity == 1, "regrouped Dst rows require a row move")
    rows = frozenset().union(*(physical(r//16,1,1,v.dtype,r%16) for r in dst_rows(p,v)))
  else: rows = physical(dst_row(p, v) // 16, int(prod(v.shape[:-2])), round_up(v.shape[-2], granularity), v.dtype)
  check(rows <= p.phys, f"Dst view escapes physical allocation: {v.render()}")
  return rows

def touched(p:PlacedBuf, v:View, granularity:int):
  rows = view_phys(p,v,granularity)
  return rows if p.depth == 1 else rows | {r+HALF for r in rows}

class _ValiditySeed(Sfpu):
  """A compiler-generated padding write, never a definition of the user's value."""
  __slots__ = ()

def seed_dst_validity(root:Scope) -> tuple[Scope, frozenset[Buf]]:
  """Wide writers set only one valid bit per row pair. Seed both before first use.

  Do this before placement and synchronization so the write gets a real lifetime
  and handoffs. It cannot satisfy a source-level read of uninitialized storage.
  """
  seeds = set()
  # SFPLOAD reads four rows even when only one or two will be packed.
  # A direct short unpack or MOVB2D does not initialize the inactive lanes.
  prog = iter_stmts(root.body)
  short = {v.buf for s in prog if effect(s).live for v in s.read_views if v.buf.dst and v.buf.shape[-2] < 4}
  # A seed on each strided row update would clobber neighboring user data.
  # For these allocations initialize spare lanes once before the first writer.
  partial = dict.fromkeys(s.dst.buf for s in prog if isinstance(s,Mov) and s.regroup and s.dst.regrouped and s.dst.buf in short)
  def pad(s):
    if isinstance(s,(Unpack,Mov)) and effect(s).rows < 4 and short.intersection(s.writes) and s.dst.buf not in partial:
      seeds.add(s.dst.buf)
      yield _ValiditySeed(s.dst, LConst(0.,s.dst.dtype),origin=s.origin)
    yield s
  if short: root = root.with_body(rewrite(root.body,pad))
  narrow = dict.fromkeys(v.buf for s in prog for v in s.read_views if v.buf.dst and wide(v.buf.dtype) and not wide(v.dtype))
  for b in partial | narrow:
    view = b.view()
    if b in narrow:
      check(b.numel % 1024 == 0, "narrow Dst read escapes backing storage. Allocate a multiple of four wide faces")
      view = View(b, (b.numel // 128, 16, 16), Const(0), (256, 16, 1), dtypes.bfloat16)
    seed = _ValiditySeed(view, LConst(0.,view.dtype),origin=b.origin)
    target = around(root, b)[-1]
    pos = _positions(target)[b][0]
    def insert_in(sc:Scope) -> Scope:
      if sc is target: return sc.with_body((*sc.body[:pos], seed, *sc.body[pos:]))
      return sc.with_body(insert_in(x) if isinstance(x, Scope) else x for x in sc.body)
    root = insert_in(root)
    seeds.add(seed.dst.buf)
  return root, frozenset(seeds)

def _walk_dst(root:Scope, st:DstState, visit):
  """Join skipped branches and loop backedges in both logical and physical row analyses."""
  def walk(l:Scope):
    for x in l.body:
      if isinstance(x, Scope) and x.is_guard:
        if isinstance(x.cond, Const):
          if x.cond.val: walk(x)
          continue
        before = dict(st.rows)
        st.assume(x.cond)
        walk(x)
        st.either(x.cond, before)
      elif isinstance(x, Scope):
        mt = x.trips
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
        if x.may_skip: st.join(before)
      else: visit(x)
  walk(root)

def lower_fills(root:Scope) -> Scope:
  """A fill stays virtual until a read observes it. ZEROACC means zero for
  arithmetic and packing, minus infinity for GMPOOL, and is invalid for SFPU.
  Decide this on logical rows before allocating space for the chosen writer.
  """
  fills = {s.dst.buf for s in iter_stmts(root.body) if isinstance(s,Fill)}
  if not fills: return root
  st, used, materialize = DstState(None), set(), set()
  def rows(v):
    check(isinstance(v.offset, Const), f"Dst offset must be constant: {v.render()}")
    if v.dtype is not v.buf.dtype: return ((v.buf,i) for i in range(v.buf.numel//16))
    return ((v.buf,i) for i in v.dst_rows())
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
  def lower(s):
    if not isinstance(s,Fill): yield s
    elif s in materialize: yield Sfpu(s.dst,LConst(s.value,s.dst.dtype),thread=s.thread,origin=s.origin)
    elif s in used: yield ZeroDst(s.dst,origin=s.origin)
  return root.with_body(rewrite(root.body,lower))

def check_dst(root:Scope, bufs:dict[Buf, PlacedBuf]) -> set[ZeroDst]:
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
  return p.buf.diagnostic

def _scope_tag(p:PlacedBuf) -> str:
  parts = [f"loop {n.var.name}" if n.is_loop else f"if {n.cond.render()}" for n in p.path[1:]]
  return " / ".join(parts) if parts else "kernel"

def _fmt_l1_table(items:list[PlacedBuf], cores:int) -> str:
  lines = []
  for p in sorted(items, key=lambda x: -x.size):
    shp = "x".join(map(str, p.buf.shape))
    at_s = f" @{p.at:#x}" if p.at >= 0 else ""
    lines.append(f"  {_buf_tag(p):<28s} {p.buf.dtype.name}[{shp}] d={p.depth:<2d} {p.size / 1024:6.1f} KiB  "
                 f"[{fmt_core_mask(p.core_mask, cores, GRID_ROWS)}; {_scope_tag(p)}]{at_s}")
  return "\n".join(lines)

def _happens_before(root:Scope) -> list[int]:
  """Guaranteed predecessors in iter_stmts order, for L1 lifetime reuse.

  A conditional producer may order operations inside its own block. It
  cannot establish ordering after a skipped branch or zero-trip loop.
  """
  hb = []
  def walk(body, risc, writes):
    for s in body:
      if isinstance(s, Scope):
        if s.may_skip: walk(s.body, risc.copy(), writes.copy())
        else: walk(s.body, risc, writes)
        continue
      before = risc.get(s.risc, 0)
      for b in s.reads: before |= writes.get(b, 0)
      risc[s.risc] = before | (1 << len(hb))
      hb.append(before)
      for b in s.writes: writes[b] = writes.get(b, 0) | risc[s.risc]
  walk(root.body, {}, {})
  return hb

def place_l1(root:Scope, bufs:dict[Buf, PlacedBuf], *, data_base:int=DATA_BASE, l1_limit:int=L1_END, cores:int=1) -> int:
  """Place scratch rings per core, shrinking auto depth under L1 pressure."""
  bs = [p for p in bufs.values() if p.l1 and not p.is_param]
  limits = (l1_limit,)*cores if isinstance(l1_limit, int) else tuple(l1_limit)
  if len(limits) < cores or not all(DATA_BASE <= x <= L1_END for x in limits): raise ValueError("invalid per-core L1 limits")
  if data_base > min(limits[:cores]): raise L1Overflow("code overlaps persistent L1")
  if not bs: return data_base
  ends = {p:min(limits[c] for c in range(cores) if p.core_mask >> c & 1) for p in bs}
  prog = iter_stmts(root.body)
  # A Gather can arrive before the receiving worker reaches this statement.
  incoming = {s.dst.buf for s in prog if isinstance(s, Copy) and isinstance(s.route, Gather)}
  uses = _uses(prog,bufs)
  writes = {p:[i for i,s in uses[p].items() if p.buf in s.writes] for p in bs}
  carries = {p for p in bs if p.buf in prog[min(uses[p])].reads}
  riscs = {p:{s.risc for s in uses[p].values()} for p in bs}
  tensix = {p for p in bs if riscs[p] & {UNPACK,PACK}}
  hb = _happens_before(root)

  # A scratch value declared inside a loop cannot survive its backedge.
  # verify_memory checks initialization afresh on every such visit.
  local_to = {l:set(l.locals) for l,_ in walk_nodes((root,)) if isinstance(l,Scope) and l.is_loop and l.trips > 1}
  paths = {s:path for s,path in walk_nodes(root.body,(root,)) if not isinstance(s,Scope)}
  def private(p, path):
    return all(p.buf in local_to[l] for l in path if l in local_to)
  def ordered_after(p,q):
    return all((hb[w] >> u) & 1 for u in uses[p] for w in writes[q])

  # Start with the deepest useful pipeline. Prefer the 256 KiB Tensix window.
  for p in bs:
    limit, budget = ends[p], ends[p]-data_base
    if p.buf.depth is None:
      cap = (1 << 18) if p in tensix else budget
      pipeline = len(riscs[p]) > 1 and p not in carries and p.buf not in incoming
      p.depth = max(1,min(p.trips,8,budget//p.slot_bytes,max(2,cap//p.slot_bytes))) if pipeline else 1
    if p.size > budget:
      raise L1Overflow(f"TT L1: single buffer exceeds {budget / 1024:.0f} KiB budget ({data_base:#x}..{limit:#x}):\n"
                       + _fmt_l1_table([p], cores))
    if p.buf.at is not None:
      at = p.buf.at
      check(at % 64 == 0 and data_base <= at and at + p.size <= limit,
            f"{_buf_tag(p)} at {at:#x}: L1 scratch range is {data_base:#x}..{limit:#x} (64B aligned)")
      p.at = at

  fixed = [p for p in bs if p.buf.at is not None]
  for i,p in enumerate(fixed):
    check(not any(p.overlaps(o) for o in fixed[:i]), f"overlapping fixed L1 allocation {p.buf.label}")

  def interferes(o:PlacedBuf, b:PlacedBuf) -> bool:
    if (o.core_mask & b.core_mask) == 0: return False
    if o.buf.at is not None or b.buf.at is not None: return True
    path = around(root,o.buf,b.buf)
    scope = path[-1]
    if not (order := ordered_buffers(scope,o,b)): return True
    earlier,later = order
    if later.buf in incoming: return True
    # A loop-carried allocation remains live even if its textual uses
    # fit into one side of the loop. Separate half-open nested lifetimes
    # can be serialized by the alias handoff, including their backedge.
    if not (private(earlier,path) and private(later,path)): return True
    # A rotating slot is still in flight past the end of its iteration.
    # Only reuse complete rings outside their owning loop.
    if any(p.depth > 1 and p.path == path for p in order): return True
    if ordered_after(earlier,later): return False
    end,start = paths[prog[max(uses[earlier])]],paths[prog[min(uses[later])]]
    # Preserve independent pipelines inside a block. Distinct sequential
    # child scopes can share storage, with an explicit wait at the boundary.
    return len(end) <= len(path) or len(start) <= len(path)

  def shrink(cands):
    # Preserve double buffering as long as possible, then shrink the largest ring.
    flex = (p for p in cands if p.buf.depth is None and p.depth > 1)
    if not (pick := max(flex,key=lambda p:(p.depth>2,p.size,p.depth),default=None)): return False
    pick.depth -= 1
    return True

  # Workers with identical budgets and buffers have identical live sets.
  seen = set()
  for cid,limit in enumerate(limits[:cores]):
    active = tuple(p for p in bs if p.core_mask >> cid & 1)
    if (limit,active) in seen: continue
    seen.add((limit,active))
    budget = limit-data_base
    spans = {p:(0,len(prog)) if p in carries or p.buf.at is not None or p.buf in incoming else (min(uses[p]),max(uses[p])) for p in active}
    for i in sorted({lo for lo,_ in spans.values()}):
      live = [p for p,(lo,hi) in spans.items() if lo <= i <= hi]
      while (size := sum(p.size for p in live)) > budget:
        if shrink(live): continue
        cx,cy = divmod(cid,GRID_ROWS)
        raise L1Overflow(f"TT L1: core({cx},{cy}) needs {size/1024:.1f} KiB > {budget/1024:.0f} KiB budget "
                         f"({data_base:#x}..{limit:#x}):\n" + _fmt_l1_table(live,cores))

  todo = [p for p in bs if p.buf.at is None]
  while True:
    placed = fixed.copy()
    for p in sorted(todo, key=lambda p: (p.size > (1 << 18), p not in tensix, -p.size)):
      others = [o for o in placed if interferes(o,p)]
      p.at = data_base
      for o in sorted(others,key=lambda o:o.at):
        if p.at+p.size <= o.at: break
        p.at = max(p.at, round_up(o.at+o.size,64))
      if p.at+p.size > ends[p]:
        clash = [*others,p]
        if shrink(clash): break
        raise L1Overflow(f"TT L1: placement of {_buf_tag(p)} reaches {p.at+p.size:#x} > {ends[p]:#x} "
                         f"(budget {(ends[p]-data_base)/1024:.0f} KiB; interfering set = {sum(x.size for x in clash)/1024:.1f} KiB):\n"
                         + _fmt_l1_table(clash,cores))
      placed.append(p)
    else: return max(p.at+p.size for p in placed)
