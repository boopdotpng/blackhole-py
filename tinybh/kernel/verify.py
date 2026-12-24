"""Prove view bounds, scratch initialization and exact output coverage before placement."""
from __future__ import annotations
from collections import defaultdict
from itertools import groupby, product
from functools import cache
from dataclasses import replace
from math import inf
import numpy as np
from tinybh.dtype import dtypes
from tinybh.helpers import prod
from tinybh.hw.cfg import RECT_ALL
from tinybh.hw.program import GRID_ROWS, worker_x
from tinybh.kernel.ir import (Barrier, Copy, Elw, Fill, Gather, Group, LBinary, LCast, LConst, LINK, LRef, LSf, LUnary, LWhere,
                              Mov, Mvmul, Pack, SRCA, SRCB, Scope, Send, SfpMacro, Sfpu, Transpose, Unpack, ZeroDst,
                              effect, iter_stmts, rewrite, scalar_views, walk_nodes)
from tinybh.kernel.view import ROW_MAJOR, View
from tinybh.kernel.place import check
from tinybh.kernel.sym import OPS, Bin, Const, Sym, Var, Where, _linear_coeff, _split_add, is_core_only, sym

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

def _bounded(v):
  return not v.checks and v.offset.vmin >= 0 and v.offset.vmax * v.dtype.itemsize + v.extent_bytes() <= min(v.buf.slot_bytes, 2**32)

# Batch only static integer address expressions. Unsupported operations, indirect
# addresses and large domains stay on the ordered interval checker below.
_OPS = {**OPS, "min":np.minimum, "max":np.maximum}

class _OrderedOnly(Exception): pass

def _indices(x, env):
  if not -2**63 < x.vmin <= x.vmax < 2**63: raise _OrderedOnly
  match x:
    case Const(val): return np.int64(val)
    case Var(name, kind=kind): return env[name if kind == "special" else x]
    case Where(c,t,f): return np.where(_indices(c,env), _indices(t,env), _indices(f,env))
    case Bin(op,a,b):
      if op in ("<<",">>") or op in ("//","%") and b.vmin <= 0: raise _OrderedOnly
      return _OPS[op](_indices(a,env), _indices(b,env)).astype(np.int64)
  raise _OrderedOnly

def _dram(kernel, nodes) -> bool:
  """Prove independent DRAM accesses over exact active (worker, iteration) tuples.

  No transfer ordering is assumed. Output intervals must partition the entire
  allocation exactly once. Scratch, scalar dependencies and routes stay ordered.
  """
  stores = defaultdict(list)
  @cache
  def domain(path):
    if not path:
      c = np.arange(kernel.cores, dtype=np.int64)
      return dict(core_id=c, core_x=c//GRID_ROWS, core_y=c%GRID_ROWS)
    env, node = domain(path[:-1]), path[-1]
    if node.is_guard:
      mask = np.broadcast_to(_indices(node.cond, env), env['core_id'].shape).astype(bool)
      return {k:v[mask] for k,v in env.items()}
    counts = np.broadcast_to(_indices(sym(node.n), env), env['core_id'].shape)
    if not counts.size: return {**env, node.var:counts}
    if counts.min() < 0 or counts.max() > 4_000_000 or counts.sum() > 4_000_000: raise _OrderedOnly
    starts = np.cumsum(counts) - counts
    index = np.arange(counts.sum()) - np.repeat(starts, counts)
    return {**{k:np.repeat(v,counts) for k,v in env.items()}, node.var:index}

  try:
    for s,path in walk_nodes(nodes):
      if isinstance(s, Scope): continue
      if isinstance(s, Copy) and s.dma:
        v = s.dst if s.dst.buf.dram else s.src
        b = v.buf
        if b.core_mask is not None or b.output and v is s.src or v is s.dst and b.value_range: raise _OrderedOnly
        if not b.output and _bounded(v): continue
        elem, ext = v.dtype.itemsize, v.extent_bytes()
        route_vars = s.route.me.vars() | s.route.lead.vars() if isinstance(s.route, Group) else frozenset()
        check_vars = frozenset().union(*(c.vars() for c in v.checks)) if v.checks else frozenset()
        guards, p = [], path
        if b.output:
          # A strided view is a set of rows, each covered like a contiguous store.
          runs = v.runs()
          base, span = v.offset * elem, sym(int((runs.pop()[0] if runs and runs[-1][1] == 1 else 1) * elem))
          rows = np.zeros(1, dtype=np.int64)
          for count,stride in runs: rows = (rows[:,None] + np.arange(count)*stride*elem).ravel()
        else: lo_off = hi_off = v.offset
        # Fold trailing affine loops. Stores must tile one interval exactly,
        # reads only need a bound over all reachable bytes.
        while p and (node := p[-1]).is_loop:
          var, n = node.var, sym(node.n)
          if n.vmin < 0 or var in route_vars or var in check_vars or any(var in g.vars() for g in guards): break
          if b.output:
            if len(rows)!=1 or not isinstance(span,Const) or (lc := _linear_coeff(base,var)) is None or abs(lc[0]) != span.val: break
            step, rest = lc
            base, span = rest + (n-1)*min(0,step), span*n
          else:
            low, high = _linear_coeff(lo_off,var), _linear_coeff(hi_off,var)
            if low is None or high is None: break
            lo_off, hi_off = low[1]+min(0,low[0])*(n-1), high[1]+max(0,high[0])*(n-1)
          if n.vmin == 0: guards.append(n > 0)
          p = p[:-1]
        env = domain(p)
        if isinstance(g := s.route, Group):
          leaders = np.broadcast_to(_indices(g.me,env) == _indices(g.lead,env), env["core_id"].shape)
          env = {k:t[leaders] for k,t in env.items()}
        for gd in guards:
          if not env["core_id"].size: break
          mask = np.broadcast_to(_indices(gd, env), env["core_id"].shape).astype(bool)
          env = {k:t[mask] for k,t in env.items()}
        if not env["core_id"].size: continue
        if not all(np.all(_indices(c,env)) for c in v.checks): raise _OrderedOnly
        limit = min(b.slot_bytes, 2**32)
        if b.output:
          starts = np.broadcast_to(_indices(base, env), env["core_id"].shape)
          ends = starts + np.broadcast_to(_indices(span, env), env["core_id"].shape)
          if len(rows) > 1:
            if len(rows) * len(starts) > 16_000_000: raise _OrderedOnly
            starts, ends = ((x[:,None] + rows).ravel() for x in (starts, ends))
          if starts.min() < 0 or int(ends.max()) > limit: raise _OrderedOnly
          stores[b].append((starts, ends))
        else:
          lo = np.broadcast_to(_indices(lo_off, env), env["core_id"].shape)
          hi = np.broadcast_to(_indices(hi_off, env), env["core_id"].shape)
          if lo.min() < 0 or int(hi.max()) * elem + ext > limit: raise _OrderedOnly
      elif any(v.buf.dram for v in (*s.read_views, *s.write_views)): raise _OrderedOnly
  except (_OrderedOnly, KeyError): return False
  for b in kernel.outputs:
    if not b.dram: continue
    check(stores[b], f"incomplete output coverage for {b.label}")
    lo, hi = (np.concatenate(parts) for parts in zip(*stores[b]))
    order = lo.argsort()
    gap = lo[order[1:]] - hi[order[:-1]]
    check(np.all(gap >= 0), "overlapping output stores")
    check(lo[order[0]] == 0 and hi[order[-1]] == b.slot_bytes and not gap.any(), f"incomplete output coverage for {b.label}")
  return True

def _fan_in(counts):
  n = len(counts)
  # Fold contiguous receivers with the same fan-in into a single test.
  cid, count, start = Var("core_id", 0, n-1, "special"), Const(0), 0
  for fan, group in groupby(counts):
    stop = start + len(list(group))
    if fan:
      cond = cid.eq(start) if stop == start+1 else (cid >= start) & (cid < stop)
      count = cond.where(fan, count)
    start = stop
  return count

def _check_scope(nodes):
  domains = {}
  written = {b for op in iter_stmts(nodes) for b in op.writes}
  for s,path in walk_nodes(nodes):
    if isinstance(s, Scope):
      expr = s.control
      # A previous launch may publish a work count in persistent L1. Each RISC
      # reads the same word independently. No in-kernel producer is allowed.
      for v in scalar_views(expr):
        if (not s.is_loop or not v.buf.is_param or not v.buf.l1 or v.buf.output or
            not isinstance(v.offset, Const) or v.checks or v.offset.vmin < 0 or v.offset.vmax >= v.buf.numel or
            v.dtype != v.buf.dtype or v.numel != 1 or v.dtype not in (dtypes.i32, dtypes.u32) or
            v.buf in written):
          raise ValueError("L1-dependent loop bound requires a fixed, read-only L1 input word")
      check(0 <= expr.vmin and prod(l.control.vmax for l in (*path,s)) < 2**31, "loop progress counter overflow")
      exprs = [expr]
    else:
      exprs = [e for v in (*s.read_views, *s.write_views) for e in (v.offset, *v.checks)]
      exprs.extend(effect(s).indices)
      if isinstance(s, (Copy, Barrier)) and isinstance(s.route, (Send, Group)):
        domains[s] = tuple(l.control for l in path)
      if isinstance(s, Copy) and isinstance(s.route, Gather):
        once = all(l.control == Const(1) if l.is_loop else is_core_only(l.cond) for l in path)
        check(once and all(is_core_only(x) for x in (s.route.to, s.src.offset, s.dst.offset)),
              "Gather requires one static transfer per participating core")
    for expr in exprs:
      for var in expr.vars():
        if var.kind == "loop": check(any(l.var == var for l in path), f"loop index {var} escaped its block")
  return domains

def _alike(kernel, nodes, bulk):
  """Group workers that take the same branches, trip counts and L1 addresses. One of each is enough to check.

  Returns worker -> representative. Evaluating every core-only part of those expressions once, over all workers,
  replaces walking the kernel once per worker.
  """
  env = dict(core_id=np.arange(kernel.cores), core_x=np.arange(kernel.cores)//GRID_ROWS, core_y=np.arange(kernel.cores)%GRID_ROWS)
  parts, columns, inbound = {}, [], []
  def split(x):
    """The core-only pieces that decide the value of `x` once the loop indices are fixed."""
    if is_core_only(x):
      if not isinstance(x, Const): yield x
    elif isinstance(x, Bin) and x.op == "+":
      terms = list(_split_add(x))
      own = [t for t in terms if is_core_only(t)]
      if any(not isinstance(t, Const) for t in own): yield sum(own, Const(0))
      for t in terms:
        if not is_core_only(t): yield from split(t)
    elif isinstance(x, Bin): yield from (*split(x.a), *split(x.b))
    elif isinstance(x, Where): yield from (*split(x.cond), *split(x.t), *split(x.f))
    elif isinstance(x, Var) and x.kind == "scalar": yield from split(x.ref.offset)
  def column(x):
    if x not in parts: parts[x] = np.broadcast_to(_indices(x, env), (kernel.cores,))
    return parts[x]
  def visit(body):
    for s,_ in walk_nodes(body):
      if isinstance(s, Scope):
        columns.extend(map(column, split(s.control)))
        continue
      for v in (*s.read_views, *s.write_views):
        if v.buf.l1 or not bulk: columns.extend(column(p) for e in (v.offset, *v.checks) for p in split(e))
        if v.buf.core_mask is not None: columns.append(np.array([v.buf.core_mask >> c & 1 for c in range(kernel.cores)]))
      if isinstance(s, Pack) and isinstance(s.l1_acc, Sym): columns.extend(map(column, split(s.l1_acc)))
      if not isinstance(s, (Barrier, Copy)) or s.route in (None, LINK): continue
      if isinstance(s.route, (Send, Gather)):
        # The sender chooses where data lands here.
        ends = (s.route.to, s.route.frm) if isinstance(s.route, Send) else (s.route.to,)
        if not all(map(is_core_only, ends)): raise _OrderedOnly
        to = column(ends[0])
        columns.append(to != 0)
        inbound.append((to, [column(p) for p in split(s.dst.offset)]))
  try: visit(nodes)
  except (_OrderedOnly, KeyError): return list(range(kernel.cores))
  rows = list(zip(*(np.asarray(c).tolist() for c in columns))) if columns else [()]*kernel.cores
  while True:
    first = {}
    like = [first.setdefault(row, c) for c,row in enumerate(rows)]
    # Workers are only alike if their senders are.
    arrive = [defaultdict(list) for _ in inbound]
    for got,(to,at) in zip(arrive, inbound):
      for c in range(kernel.cores):
        if to[c]: got[int(to[c])].append((like[c], *(int(p[c]) for p in at)))
    rows = [(like[c], *(tuple(sorted(got.get(_coord(c), ()))) for got in arrive)) for c in range(kernel.cores)]
    if len(set(rows)) == len(first): return like

def verify_memory(kernel, nodes, local=(), *, arrivals=None):
  domains = _check_scope(nodes)
  # Only memory effects matter. Execute the finite grid in lockstep at each
  # collective, keeping separate definite-write intervals for each worker.
  bulk = _dram(kernel, nodes)
  cores = range(kernel.cores)
  like = _alike(kernel, nodes, bulk)
  if not bulk and kernel.outputs: like = list(cores)  # every worker's own stores count towards output coverage
  everyone = cache(lambda active: frozenset(c for c in cores if like[c] in active))
  place = [dict(core_id=c, core_x=c//GRID_ROWS, core_y=c%GRID_ROWS) for c in cores]
  workers = {_coord(c):c for c in cores}
  initialized = defaultdict(list)
  env = [p.copy() for p in place]
  variables, fixed, extent = cache(lambda x:x.vars()), cache(_bounded), cache(View.extent_bytes)
  def ordered(v): return v.buf.l1 or not bulk and v.buf.dram
  @cache
  def body_info(loop):
    # One symbolic iteration suffices if writes, branch choices and collective
    # membership don't vary. Reads must be initialized over the entire interval.
    def depends(s):
      if isinstance(s,Scope):
        # An inner loop can initialize a different prefix on each iteration.
        return loop.var in s.control.vars() and (s.is_guard or peer or not bulk or body_info(s)[1])
      return isinstance(s,Copy) and isinstance(s.route,Send) and loop.var in s.route.to.vars() | s.route.frm.vars()
    ops = iter_stmts(loop.body)
    writes = [v for op in ops for v in op.write_views if ordered(v)]
    views = writes + [v for op in ops for v in op.read_views if ordered(v)]
    expand = any(v.buf.output or (v.buf.l1 and loop.var in v.offset.vars()) for v in writes)
    peer = any(isinstance(x, (Barrier, Copy)) and x.route is not None for x in ops)
    expand |= any(loop.var in cond.vars() for v in views for cond in v.checks) or any(depends(s) for s,_ in walk_nodes(loop.body))
    peel = any(isinstance(x, Pack) and isinstance(x.l1_acc, Sym) and loop.var in x.l1_acc.vars() for x in ops)
    return bool(views) or peer, expand, peer, peel

  def value(x, c):
    if isinstance(x, int): return Const(x)
    if isinstance(x, Const): return x
    local = env[c] if like[c] == c else {**{k:v for k,v in env[like[c]].items() if getattr(k,"kind",None) == "loop"}, **place[c]}
    static = True
    for v in variables(x):
      if v.kind == "special": local[v] = local[v.name]
      if v.kind == "loop" and v not in local: check(False, f"loop index {v} escaped its block")
      static &= isinstance(local.get(v), int)
    return Const(x.eval(local)) if static else x.substitute(local)

  def access(v, c, write=False, owner=None, definite=True):
    if not ordered(v): return
    b = v.buf
    if owner is None: owner = c
    if b.core_mask is not None: check(b.core_mask >> owner & 1, f"core {owner} does not own {b.label}")
    if not fixed(v):
      if not all(value(cond, c).vmin for cond in v.checks):
        check(False, f"index out of bounds or unproven in {v.render()} on core {c}. Use value_range or clamp")
      lo, hi = value(v.offset, c).bounds
      if lo < 0 or hi*v.dtype.itemsize + extent(v) > min(b.slot_bytes, 2**32): check(False, f"out of bounds: {v.render()}")
    if b.is_param and not b.output:
      check(not write or b.value_range is None, "cannot write a range-contracted input")
      return
    if b.output and b.dram:
      check(write and definite, "output requires unconditional write coverage")
      owner = -1
    spans = initialized[b, owner]
    if not b.output and spans == [(0,b.slot_bytes)]: return
    offset = value(v.offset, c)
    lo0, hi0 = (i * v.dtype.itemsize for i in offset.bounds)
    if write:
      if definite:
        if lo0 != hi0: check(False, f"cannot prove write coverage of {v.render()}")
        for lo, hi in _spans(v, lo0): _cover(spans, lo, hi, b.output)
    else:
      for lo, hi in _spans(v, lo0):
        if not any(a <= lo and hi + hi0-lo0 <= z for a,z in spans):
          check(False, f"uninitialized L1 read of {v.render()} on core {owner}")

  @cache
  def on_core(x, c): return int(x.eval(place[c]))
  @cache
  def domain(s, c):
    # Equal enclosing trip counts and predicates give equal visit numbers,
    # including visits before this pair met. A reciprocal address alone is
    # insufficient when peers change and credits are indexed by round.
    return tuple(x.substitute({v:place[c][v.name] for v in variables(x) if v.kind == "special"}) for x in domains[s])
  def static(x, c):
    if is_core_only(x): return on_core(x, c)
    expr = value(x, c)
    check(expr.vmin == expr.vmax, "peer route must be statically known")
    return expr.vmin

  @cache
  def multicast(g, active):
    pairs = []
    check(all(is_core_only(x) for x in (g.n,g.me,g.lead,g.coord,g.rect)), "multicast membership must be fixed per core")
    groups = defaultdict(dict)
    for c in active:
      key = tuple(static(x, c) for x in (g.n, g.coord, g.rect))
      groups[key][c] = static(g.me, c), static(g.lead, c)
    for (n, lead, rect), ranks in groups.items():
      check(g.noc in (0,1) and rect >> 24 == (g.noc | (RECT_ALL >> 24 if g.kind == "all" else 0)), "invalid multicast NoC")
      check(lead in workers and workers[lead] in ranks, "multicast leader outside group")
      if g.kind == "all":
        check(rect == RECT_ALL | (g.noc << 24), "invalid all-worker multicast")
        members = set(cores)
      else:
        lo, hi = rect & 4095, (rect >> 12) & 4095
        check(lo in workers and hi in workers, "multicast rectangle outside live worker grid")
        a, b = workers[lo], workers[hi]
        members = {i*GRID_ROWS+j for i in range(a//GRID_ROWS,b//GRID_ROWS+1) for j in range(a%GRID_ROWS,b%GRID_ROWS+1)}
      check(members == ranks.keys() and n == len(members), "nonuniform multicast group or loop count")
      check({i for i,_ in ranks.values()} == set(range(n)) and all(j == ranks[workers[lead]][0] for _,j in ranks.values()),
            "invalid multicast ranks")
      pairs.extend((workers[lead], c) for c in ranks)
    return pairs

  def route(s, active):
    g = s.route
    if isinstance(g, Group):
      pairs = multicast(g, frozenset(active))
      if isinstance(s, Copy):
        if s.src.buf.l1: check(s.src == s.dst, "L1 broadcast requires the same source and destination")
        if not isinstance(s.dst.offset, Const):
          offsets = {c:static(s.dst.offset,c) for c in active}
          check(all(offsets[a] == offsets[b] for a,b in pairs), "nonuniform multicast destination")
      yield from pairs
    elif isinstance(g, Send):
      for c in active:
        for x, reverse in ((g.to, g.frm), (g.frm, g.to)):
          if not (dest := static(x, c)): continue
          peer = workers.get(dest)
          check(peer in active and static(reverse, peer) == _coord(c), "unmatched Send or inactive peer")
        if dest := static(g.to, c): yield c, workers[dest]
    elif isinstance(g, Gather):
      writes = defaultdict(list)
      for c in active:
        if dest := static(g.to, c):
          check(workers.get(dest) in active, "Gather targets inactive worker")
          writes[workers[dest]].append(static(s.dst.offset, c) * s.dst.dtype.itemsize)
          yield c, workers[dest]
      for dest, offsets in writes.items():
        offsets.sort()
        check(all(b-a >= s.src.nbytes for a,b in zip(offsets,offsets[1:])), f"Gather writes overlap on worker {dest}")
      if arrivals is not None: arrivals[s] = _fan_in([len(writes.get(c, ())) for c in cores])
    else:
      if g is LINK: check(len(active) == len(cores), "LINK requires uniform rounds")
      for c in active: yield c, c

  @cache
  def accesses(s):
    return tuple(tuple(v for v in vs if ordered(v)) for vs in (s.read_views, s.write_views))

  @cache
  def deliveries(s, active):
    """(sender, receiver) pairs for the receivers that are checked, and who sends."""
    pairs = list(route(s, everyone(active)))
    if s in domains:
      check(all(domain(s,c) == domain(s,d) for c,d in pairs), "nonuniform peer group visit counts across loops or predicates")
    if isinstance(s.route, (Send, Gather)):
      senders = {c for c,_ in pairs}
      for c,d in pairs:
        check(value(((s.src.offset-s.dst.offset)*s.src.dtype.itemsize) % 16,c).bounds == (0,0),
              "peer source and destination must agree modulo 16 bytes")
        if s.src.buf is s.dst.buf and d in senders:
          delta = (value(s.dst.offset,c) - value(s.src.offset,d)) * s.src.dtype.itemsize
          check(delta.vmin >= s.src.nbytes or delta.vmax <= -s.src.nbytes, "incoming peer write overlaps outgoing data")
    return [(c, peer) for c,peer in pairs if like[peer] == peer], {like[c] for c,_ in pairs}
  def is_fixed(s):
    g = s.route
    return isinstance(g, Group) and isinstance(s.dst.offset, Const) or isinstance(g, (Send, Gather)) and all(
      map(is_core_only, (s.src.offset, s.dst.offset, g.to, *((g.frm,) if isinstance(g, Send) else ()))))

  def walk(body, active, definite=True):
    if not active: return
    for s in body:
      if isinstance(s, Scope) and s.is_guard:
        cond = {c:value(s.cond, c) for c in active}
        certain = frozenset(c for c,x in cond.items() if x.vmin)
        maybe = frozenset(c for c,x in cond.items() if not x.vmin and x.vmax)
        walk(s.body, certain, definite)
        if maybe:
          check(not any(isinstance(x, (Barrier, Copy)) and x.route is not None for x in iter_stmts(s.body)), "unproven peer predicate")
          walk(s.body, maybe, False)
      elif isinstance(s, Scope):
        memory, expand, peer, peel = body_info(s)
        if not memory: continue
        counts = {c:value(s.n, c) for c in active}
        if any(n.vmin != n.vmax for n in counts.values()):
          check(not peer, "unproven peer loop count")
          for c in active: env[c][s.var] = s.var
          before = {k:list(v) for k,v in initialized.items()}
          walk(s.body, active, definite)
          for b in kernel.outputs: check(initialized.get((b,-1)) == before.get((b,-1)), "dynamic output coverage")
          initialized.clear()
          initialized.update(before)
        else:
          trips = max(n.vmax for n in counts.values())
          expand |= peer and any(n.vmax != trips for n in counts.values())
          # Every iteration writes the same intervals. Check the first
          # overwrite separately, then require initialization for every
          # possible accumulation in the tail.
          for i in range(trips if expand else min(1 + peel, trips)):
            here = active if all(i < n.vmax for n in counts.values()) else frozenset(c for c,n in counts.items() if i < n.vmax)
            for c in here:
              env[c][s.var] = i if expand or peel and not i else replace(s.var, lo=i, hi=counts[c].vmax-1)
              for b in s.locals: initialized.pop((b,c), None)
            walk(s.body, here, definite)
        for c in active: env[c].pop(s.var, None)
      elif isinstance(s, Barrier): deliveries(s, active)
      elif isinstance(s, Copy) and s.route is not None:
        pairs, senders = (deliveries if is_fixed(s) else deliveries.__wrapped__)(s, active)
        for c in senders:
          for v in s.read_views: access(v, c)
        for c, peer in pairs: access(s.dst, c, True, peer, definite)
      else:
        reads, writes = accesses(s)
        if not reads and not writes: continue
        for c in active:
          for v in reads:
            if isinstance(s, Pack) and v is s.dst and not value(s.l1_acc, c).vmax: continue
            access(v, c)
          for v in writes: access(v, c, True, definite=definite)
  walk(nodes, frozenset(like))
  masks = {}
  for b in kernel.outputs:
    if b.dram:
      if not bulk: check(initialized[b,-1] == [(0,b.slot_bytes)], f"incomplete output coverage for {b.label}")
    else:
      mask = sum(1 << c for c in cores if initialized[b,like[c]] == [(0,b.slot_bytes)])
      check(mask and (b in local or b.core_mask in (None, mask)), "incomplete L1 output coverage")
      check(all(not initialized[b,like[c]] or mask >> c & 1 for c in cores), "partially initialized L1 output")
      masks[b] = mask
  return masks

# **** Prove identities in inactive lanes before folding ****

def _extent(v):
  if p := v.buf.pad: return p.rows,p.cols
  if v.dtype in dtypes.bfps: return 16,16
  return (v.shape[0] if v.layout is ROW_MAJOR and len(v.shape) == 4 else v.shape[-2]), 16

def _evaluate(expr, get, lane):
  """Conservative transfer on known pad constants. None denotes an unknown value."""
  def f(x): return _evaluate(x,get,lane)
  match expr:
    case LConst(x): return x
    case LRef(View() as v): return get(v)
    case LSf("lane"): return lane
    case LWhere(c,t,e):
      choice = f(c)
      if choice is not None: return f(t if choice else e)
    case LCast(x,_,False): return 0 if f(x) == 0 else None
    case LUnary(op,x):
      a = f(x)
      if op == "neg" and a is not None: return -a
      if op in ("exp","exp2") and a == 0: return 1.
      if op in ("trunc","stoch_round") and a == 0: return 0.
    case LBinary(op,x,y):
      a,b = f(x),f(y)
      if a is None or b is None: return None
      if op == "lt": return a < b
      if op == "eq": return a == b
      if op == "ne": return a != b
      if op == "max": return max(a,b)
      if op == "min": return min(a,b)
      if op == "add" and (a == 0 or b == 0): return a+b
      if op == "sub" and (a == 0 or b == 0): return a-b
      if op == "mul" and (a == 0 or b == 0): return a*b
  return None

def resolve_padding(nodes, outputs):
  """Propagate pad values through banks. Delay an implicit pack fill until its first consumer."""
  values, fills, banks = {}, {}, {}
  def known(v, default=0.):
    return fills.setdefault(v,default) if isinstance(v,Pack) else v
  def need(v, identity):
    if known(v,identity) != identity:
      raise ValueError(f"unsafe padding for reduction, mask with fill={identity} before folding")
  def read(v):
    return values.get(v.buf, v.buf.pad.fill if v.buf.is_param and v.buf.pad else None)
  def write(dst, v):
    b = dst.buf
    if not b.pad: return
    if b.is_param and not b.output and b.pad.fill is not None and known(v) != b.pad.fill: raise ValueError("write changes the parameter's padding")
    # A loop carry or a partial overwrite must satisfy the same invariant on
    # every visit. A later explicit pack can restore an unknown pad value.
    old = values.get(b,v)
    values[b] = v if old == v else None
  def same(dst, shape):
    if _extent(dst) != shape: raise ValueError(f"expected logical tile {shape} for {dst.render()}")
  def visit(s):
    if isinstance(s,Fill): write(s.dst,s.value)
    elif isinstance(s,ZeroDst): write(s.dst,0.)
    elif isinstance(s,Pack):
      if s.dst.buf.pad:
        same(s.dst,(min(s.rows,s.src.shape[-2]),s.cols))
        if s.l1_acc is not False: need(read(s.dst),0.)
        write(s.dst, s if s.fill is None else s.fill)
    elif isinstance(s,Copy):
      if s.dst.buf.pad:
        same(s.dst,_extent(s.src))
        if not s.src.buf.pad: raise ValueError("copy to a padded face requires matching tile axes")
        write(s.dst,read(s.src))
    elif isinstance(s,Unpack):
      shape, v = _extent(s.src), read(s.src)
      if s.dst is None: banks[1<<s.unit] = (shape[::-1] if s.transpose else shape),v
      elif s.dst.buf.pad or s.src.buf.pad:
        same(s.dst,shape)
        write(s.dst,v)
    elif isinstance(s,Transpose):
      shape,v = banks[SRCB]
      banks[SRCB] = shape[::-1],v
    elif isinstance(s,Mov):
      shape,v = banks[s.src] if isinstance(s.src,int) else (_extent(s.src),read(s.src))
      if isinstance(s.dst,int): banks[s.dst] = shape,v
      elif s.dst.buf.pad:
        same(s.dst,shape)
        write(s.dst,v)
    elif isinstance(s,(Elw,Mvmul)):
      ((ar,ac),a), ((br,bc),b) = banks[SRCA], banks[SRCB]
      if isinstance(s,Elw):
        if s.dst.buf.pad:
          same(s.dst,(ar,ac))
          if s.bcast or (br,bc) != (ar,ac): raise ValueError("padded elw requires matching tiles")
          write(s.dst,0. if known(a) == known(b) == 0 and (not s.acc or read(s.dst) == 0) else None)
      elif s.pool:
        if ar < 16: need(a,-inf)
        if ac < 16 or s.dst.buf.pad: same(s.dst,(1,ac))
        write(s.dst,None)
      else:
        if ar != bc: raise ValueError("GEMM logical K extents differ")
        if ar < 16: need(a,0.); need(b,0.)
        same(s.dst,(br,ac))
        write(s.dst,0. if (ac == 16 or known(a) == 0) and (br == s.dst.shape[-2] or known(b) == 0) and read(s.dst) == 0 else None)
    elif isinstance(s,SfpMacro): write(s.dst,None)
    elif isinstance(s,Sfpu):
      if s.reduce:
        x, = s.read_views
        if x.buf.pad and any(i in s.axis and m < n for i,m,n in zip((x.ndim-2,x.ndim-1),_extent(x),x.shape[-2:])):
          need(read(x), 0. if s.reduce == "add" else -inf)
        write(s.dst,None)
      elif p := s.dst.buf.pad:
        for x in s.read_views:
          if x.buf.pad: same(x,(p.rows,p.cols))
        def get(v): return known(read(v))
        lanes = (r*16+c for r in range(s.dst.shape[-2]) for c in range(16) if r >= p.rows or c >= p.cols)
        vals = {_evaluate(s.expr,get,i) for i in lanes}
        write(s.dst,vals.pop() if len(vals) == 1 else None)
  ops = iter_stmts(nodes)
  while True:
    before = values.copy()
    for s in ops: visit(s)
    if values == before: break
  def finish(s): yield replace(s, fill=known(s)) if isinstance(s, Pack) and s.fill is None else s
  return rewrite(nodes,finish), {b:replace(b.pad,fill=known(values.get(b))) for b in outputs if b.pad}
