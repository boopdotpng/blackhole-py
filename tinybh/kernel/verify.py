"""Prove view bounds, scratch initialization and exact output coverage before placement."""
from __future__ import annotations
from collections import defaultdict
from itertools import product
from functools import cache
from tinybh.hw.program import GRID_ROWS, worker_x
from tinybh.kernel.ir import Barrier, Copy, Gather, Group, LINK, Loop, Pack, Send, When, iter_stmts
from tinybh.kernel.place import check
from tinybh.kernel.sym import Const, Sym, sym

def _coord(cid):
  x, y = divmod(cid, GRID_ROWS)
  return (y + 2)*64 + worker_x(x)

def _spans(v, start):
  """Coalesce contiguous dimensions before expanding strided rows, in bytes."""
  runs, size = v.runs(), v.dtype.itemsize
  if runs and runs[-1][1] == 1: size *= runs.pop()[0]
  for offsets in product(*(range(0, n*s, s) for n, s in runs)):
    lo = start + sum(offsets)*v.dtype.itemsize
    yield lo, lo + size

def _cover(spans, lo, hi, unique):
  i = 0
  while i < len(spans) and spans[i][1] < lo: i += 1
  j = i
  while j < len(spans) and spans[j][0] <= hi:
    a, b = spans[j]
    check(not unique or a == hi or b == lo, "overlapping output stores")
    lo, hi, j = min(lo, a), max(hi, b), j+1
  spans[i:j] = [(lo, hi)]

def verify_memory(kernel, nodes, local=()):
  # Only memory effects matter. Execute the finite grid in lockstep at each
  # collective, keeping separate definite-write intervals for each worker.
  cores = range(kernel.cores)
  workers = {_coord(c):c for c in cores}
  initialized = defaultdict(list)
  env = [dict(core_id=c, core_x=c//GRID_ROWS, core_y=c%GRID_ROWS) for c in cores]
  @cache
  def variables(x): return x.vars()
  @cache
  def fixed(v):
    return not v.checks and v.offset.vmin >= 0 and v.offset.vmax * v.dtype.itemsize + v.extent_bytes() <= min(v.buf.slot_bytes, 2**32)
  @cache
  def extent(v): return v.extent_bytes()
  @cache
  def body_info(loop):
    # One symbolic iteration suffices if writes, branch choices and collective
    # membership don't vary. Reads must be initialized over the entire interval.
    def depends(body):
      for s in body:
        if isinstance(s, (Loop, When)):
          if loop.var in sym(s.n if isinstance(s, Loop) else s.cond).vars() or depends(s.body): return True
        elif isinstance(s, Copy) and s.route is not None:
          if isinstance(s.route, Send) and loop.var in (s.route.to.vars() | s.route.frm.vars()): return True
        elif isinstance(s, Pack) and isinstance(s.l1_acc, Sym) and loop.var in s.l1_acc.vars(): return True
      return False
    ops = iter_stmts(loop.body)
    writes = [v for op in ops for v in op.write_views if not v.buf.dst]
    views = writes + [v for op in ops for v in op.read_views if not v.buf.dst]
    expand = any(v.buf.output or (v.buf.l1 and loop.var in v.offset.vars()) for v in writes)
    expand |= any(loop.var in cond.vars() for v in views for cond in v.checks) or depends(loop.body)
    peer = any(isinstance(x, (Barrier, Copy)) and x.route is not None for x in ops)
    return bool(views) or peer, expand, peer

  def value(x, c):
    if isinstance(x, int): return Const(x)
    if isinstance(x, Const): return x
    local = env[c]
    static = True
    for v in variables(x):
      if v.kind == "special": local[v] = local[v.name]
      if v.kind == "loop": check(v in local, f"loop index {v} escaped its block")
      static &= isinstance(local.get(v), int)
    return Const(x.eval(local)) if static else x.substitute(local)

  def access(v, c, write=False, owner=None, definite=True):
    if v.buf.dst: return
    b = v.buf
    if owner is None: owner = c
    check(b.core_mask is None or b.core_mask >> owner & 1, f"core {owner} does not own {b.label}")
    if not fixed(v):
      if not all(value(cond, c).vmin for cond in v.checks):
        check(False, f"index out of bounds or unproven in {v.render()} on core {c}. Use value_range or clamp")
      lo, hi = value(v.offset, c).bounds
      if lo < 0 or hi*v.dtype.itemsize + extent(v) > min(b.slot_bytes, 2**32): check(False, f"out of bounds: {v.render()}")
    if b.is_param and not b.output:
      check(not write or b.value_range is None, "cannot write a range-contracted input")
      return
    offset = value(v.offset, c) * v.dtype.itemsize
    if b.output and b.dram:
      check(write and definite, "output requires unconditional write coverage")
      owner = -1
    spans = initialized[b, owner]
    if write:
      if definite:
        check(offset.vmin == offset.vmax, f"cannot prove write coverage of {v.render()}")
        for lo, hi in _spans(v, offset.vmin): _cover(spans, lo, hi, b.output)
    else:
      for lo, hi in _spans(v, offset.vmin):
        if not any(a <= lo and hi + offset.vmax-offset.vmin <= z for a,z in spans):
          check(False, f"uninitialized L1 read of {v.render()} on core {owner}")

  def route(s, active):
    g = s.route
    def static(x, c):
      expr = value(x, c)
      check(expr.vmin == expr.vmax, "peer route must be statically known")
      return expr.vmin
    if isinstance(g, Group):
      from tinybh.kernel.sym import is_core_only
      check(all(is_core_only(x) for x in (g.n,g.me,g.lead,g.coord,g.rect)), "multicast membership must be fixed per core")
      groups = defaultdict(dict)
      for c in active:
        key = tuple(static(x, c) for x in (g.n, g.coord, g.rect, s.dst.offset if isinstance(s, Copy) else Const(0)))
        groups[key][c] = static(g.me, c), static(g.lead, c)
      for (n, lead, rect, _), ranks in groups.items():
        check(lead in workers and workers[lead] in ranks, "multicast leader outside group")
        if g.kind == "all": members = set(cores)
        else:
          lo, hi = rect & 4095, (rect >> 12) & 4095
          check(lo in workers and hi in workers, "multicast rectangle outside live worker grid")
          a, b = workers[lo], workers[hi]
          members = {i*GRID_ROWS+j for i in range(a//GRID_ROWS,b//GRID_ROWS+1) for j in range(a%GRID_ROWS,b%GRID_ROWS+1)}
        check(members == ranks.keys() and n == len(members), "nonuniform multicast group or loop count")
        check({i for i,_ in ranks.values()} == set(range(n)) and all(j == ranks[workers[lead]][0] for _,j in ranks.values()),
              "invalid multicast ranks")
        if isinstance(s, Copy) and s.src.buf.l1: check(s.src == s.dst, "L1 broadcast requires the same source and destination")
        for c in ranks: yield workers[lead], c
    elif isinstance(g, Send):
      for c in active:
        for x, reverse in ((g.to, g.frm), (g.frm, g.to)):
          if not (dest := static(x, c)): continue
          peer = workers.get(dest)
          check(peer in active and static(reverse, peer) == _coord(c), "unmatched Send or inactive peer")
        if dest := static(g.to, c): yield c, workers[dest]
    elif isinstance(g, Gather):
      for c in active:
        if dest := static(g.to, c):
          check(workers.get(dest) in active, "Gather targets inactive worker")
          yield c, workers[dest]
    else:
      if g is LINK: check(len(active) == len(cores), "LINK requires uniform rounds")
      for c in active: yield c, c

  def walk(body, active, definite=True):
    if not active: return
    for s in body:
      if isinstance(s, When):
        cond = {c:value(s.cond, c) for c in active}
        certain = {c for c,x in cond.items() if x.vmin}
        maybe = {c for c,x in cond.items() if not x.vmin and x.vmax}
        walk(s.body, certain, definite)
        if maybe:
          check(not any(isinstance(x, (Barrier, Copy)) and x.route is not None for x in iter_stmts(s.body)), "unproven peer predicate")
          walk(s.body, maybe, False)
      elif isinstance(s, Loop):
        memory, expand, peer = body_info(s)
        if not memory: continue
        counts = {c:value(s.n, c) for c in active}
        if any(n.vmin != n.vmax for n in counts.values()):
          check(not peer, "unproven peer loop count")
          for c in active: env[c][s.var] = s.var
          before = {k:list(v) for k,v in initialized.items()}
          walk(s.body, active)
          for b in kernel.outputs: check(initialized.get((b,-1)) == before.get((b,-1)), "dynamic output coverage")
          initialized.clear()
          initialized.update(before)
        else:
          trips = max(n.vmax for n in counts.values())
          expand |= peer and any(n.vmax != trips for n in counts.values())
          for i in range(trips if expand else min(1, trips)):
            here = {c for c,n in counts.items() if i < n.vmax}
            for c in here:
              env[c][s.var] = i if expand else s.var
              for b in s.locals: initialized.pop((b,c), None)
            walk(s.body, here, definite)
        for c in active: env[c].pop(s.var, None)
      elif isinstance(s, Barrier): list(route(s, active))
      elif isinstance(s, Copy):
        pairs = list(route(s, active))
        for c, _ in pairs:
          for v in s.read_views: access(v, c)
        for c, peer in pairs: access(s.dst, c, True, peer, definite)
      else:
        for c in active:
          for v in s.read_views:
            if isinstance(s, Pack) and v is s.dst and not value(s.l1_acc, c).vmax: continue
            access(v, c)
          for v in s.write_views: access(v, c, True, definite=definite)
  walk(nodes, set(cores))
  masks = {}
  for b in kernel.outputs:
    if b.dram: check(initialized[b,-1] == [(0,b.slot_bytes)], f"incomplete output coverage for {b.label}")
    else:
      mask = sum(1 << c for c in cores if initialized[b,c] == [(0,b.slot_bytes)])
      check(mask and (b in local or b.core_mask in (None, mask)), "incomplete L1 output coverage")
      check(all(not initialized[b,c] or mask >> c & 1 for c in cores), "partially initialized L1 output")
      masks[b] = mask
  return masks
