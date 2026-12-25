"""Prove view bounds, scratch initialization and exact output coverage before placement."""
from __future__ import annotations
from collections import defaultdict
from itertools import groupby, product
from functools import cache
from dataclasses import replace
import numpy as np
from tinybh.dtype import dtypes
from tinybh.helpers import prod
from tinybh.hw.cfg import RECT_ALL
from tinybh.hw.program import GRID_ROWS, worker_x
from tinybh.kernel.ir import Barrier, Copy, Gather, Group, LINK, Pack, Scope, Send, effect, iter_stmts, scalar_views, walk_nodes
from tinybh.kernel.view import View
from tinybh.kernel.place import check
from tinybh.kernel.sym import OPS, Bin, Const, Sym, Var, Where, _binary, _linear_coeff, _split_add, is_core_only, sym

def _coord(cid):
  x, y = divmod(cid, GRID_ROWS)
  return (y + 2)*64 + worker_x(x)

def _spans(v, start):
  """Coalesce contiguous dimensions before expanding strided rows, in bytes."""
  runs, width = v.row_runs()
  for offsets in product(*(range(0, n*s, s) for n, s in runs)):
    lo = start + sum(offsets)*v.dtype.itemsize
    yield lo, lo + width*v.dtype.itemsize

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

# Vectorize static integer expressions for worker equivalence and output coverage.
_OPS = {**OPS, "min":np.minimum, "max":np.maximum}

class _NotStatic(Exception): pass

def _indices(x, env):
  if not -2**63 < x.vmin <= x.vmax < 2**63: raise _NotStatic
  match x:
    case Const(val): return np.int64(val)
    case Var(name, kind=kind): return env[name if kind == "special" else x]
    case Where(c,t,f): return np.where(_indices(c,env), _indices(t,env), _indices(f,env))
    case Bin(op,a,b):
      if op in ("//","%") and b.vmin <= 0: raise _NotStatic
      return _OPS[op](_indices(a,env), _indices(b,env)).astype(np.int64)
  raise _NotStatic

def _output_coverage(kernel,nodes):
  """Only functional DRAM outputs must partition their allocation exactly once.

  Collapse unit-stride affine loops to one interval. Irregular tile order and
  strided rows contribute separate intervals over the actual active domain.
  """
  outputs = {b:[] for b in kernel.outputs if b.dram}
  if not outputs: return
  # Visit irregular domains in bounded batches. In particular, reject a
  # repeated address without first allocating an array of billions of visits.
  batch = 1 << 16
  def domain(path):
    if not path:
      c = np.arange(kernel.cores,dtype=np.int64)
      yield dict(core_id=c,core_x=c//GRID_ROWS,core_y=c%GRID_ROWS)
      return
    l = path[-1]
    for env in domain(path[:-1]):
      count = np.broadcast_to(_indices(l.control,env),env["core_id"].shape)
      if l.is_guard:
        if count.any(): yield {k:v[count.astype(bool)] for k,v in env.items()}
        continue
      check(count.min() >= 0, "negative loop count")
      ends = np.cumsum(count)
      for i in range(0,ends[-1],batch):
        visit = np.arange(i,min(i+batch,ends[-1]))
        outer = np.searchsorted(ends,visit,side="right")
        yield {**{k:v[outer] for k,v in env.items()},l.var:visit-(ends-count)[outer]}
  def merge(lo,hi):
    order = lo.argsort()
    lo,hi = lo[order],hi[order]
    gap = lo[1:]-hi[:-1]
    check(np.all(gap>=0), "overlapping output stores")
    cuts = np.flatnonzero(gap)+1
    return lo[np.r_[0,cuts]],hi[np.r_[cuts-1,-1]]
  def intervals(lo,sz,runs):
    if not runs:
      yield merge(lo,lo+sz)
      return
    count,stride = runs[-1]
    step = max(1,batch//lo.size)
    for i in range(0,count,step):
      offsets = np.arange(i,min(count,i+step))*stride
      yield from intervals((lo[:,None]+offsets).ravel(),np.repeat(sz,offsets.size),runs[:-1])
  for s,path in walk_nodes(nodes):
    if not isinstance(s,Copy) or (b:=s.dst.buf) not in outputs: continue
    v = s.dst
    runs,width = v.row_runs()
    start,span = v.offset*v.dtype.itemsize,sym(width*v.dtype.itemsize)
    while path and (l:=path[-1]).is_loop and isinstance(span,Const):
      if (lc:=_linear_coeff(start,l.var)) is None or abs(lc[0]) != span.val: break
      n = sym(l.n)
      start,span,path = lc[1]+(n-1)*min(0,lc[0]),span*n,path[:-1]
    strides = [(count,stride*v.dtype.itemsize) for count,stride in runs]
    try:
      for env in domain(path):
        lo,sz,_ = np.broadcast_arrays(_indices(start,env),_indices(span,env),env["core_id"])
        if np.any(sz>0): outputs[b].extend(intervals(lo[sz>0],sz[sz>0],strides))
    except (_NotStatic,KeyError):
      check(False, f"cannot prove dynamic output coverage of {v.render()}")
  for b,stores in outputs.items():
    check(stores, f"incomplete output coverage for {b.label}")
    lo,hi = merge(*(np.concatenate(parts) for parts in zip(*stores)))
    check(len(lo)==1 and lo[0]==0 and hi[0]==b.slot_bytes, f"incomplete output coverage for {b.label}")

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

def _alike(kernel, nodes):
  """Group workers that take the same branches, trip counts and L1 addresses. One of each is enough to check.

  Returns worker -> representative. Evaluating every core-only part of those expressions once, over all workers,
  replaces walking the kernel once per worker.
  """
  env = dict(core_id=np.arange(kernel.cores), core_x=np.arange(kernel.cores)//GRID_ROWS, core_y=np.arange(kernel.cores)%GRID_ROWS)
  parts, columns, inbound, pending = {}, [], [], set()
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
  def specialize(scope, workers):
    # Bound the complete worker-dependent subexpression. Independent min/max
    # coordinates can include holes or impossible branches in a folded grid.
    @cache
    def narrow(x):
      if isinstance(x,Const): return x
      if is_core_only(x):
        values = column(x)[workers]
        lo,hi = int(values.min()),int(values.max())
        if lo == hi: return Const(bool(lo) if x.is_bool else lo)
        return x if x.is_bool else Var("range",lo,hi,ref=x)
      if isinstance(x,Bin): return _binary(x.op,narrow(x.a),narrow(x.b))
      if isinstance(x,Where): return narrow(x.cond).where(narrow(x.t),narrow(x.f))
      return scope.get(x,x)
    return narrow
  @cache
  def ranges(path):
    # Shards may give the final workers one fewer trip. Bound the core
    # coordinates and loop indices together for each distinct trip schedule.
    counts = [column(l.control) if is_core_only(l.control) else [l.control.vmax]*kernel.cores for l in path]
    groups = defaultdict(list)
    for c in range(kernel.cores): groups[tuple(int(n[c]) for n in counts)].append(c)
    scopes = []
    for trips, workers in groups.items():
      if not all(trips): continue
      scope = {l.var:replace(l.var,hi=n-1) for l,n in zip(path,trips) if l.is_loop}
      scopes.append(specialize(scope,workers))
    return scopes
  @cache
  def bounded(path,x,checks,limit):
    for narrow in ranges(path):
      lo,hi = narrow(x).bounds
      if lo < 0 or hi > limit or not all(narrow(c).vmin for c in checks): return False
    return True
  def visit(body):
    for s,path in walk_nodes(body):
      if isinstance(s, Scope):
        columns.extend(map(column, split(s.control)))
        continue
      for v in (*s.read_views, *s.write_views):
        if v.buf.dram and not _bounded(v):
          limit = (min(v.buf.slot_bytes,2**32)-v.extent_bytes())//v.dtype.itemsize
          if not bounded(path,v.offset,v.checks,limit): pending.add(v)
        if v.buf.l1 or v in pending: columns.extend(column(p) for e in (v.offset, *v.checks) for p in split(e))
        if v.buf.core_mask is not None: columns.append(np.array([v.buf.core_mask >> c & 1 for c in range(kernel.cores)]))
      if isinstance(s, Pack) and isinstance(s.l1_acc, Sym): columns.extend(map(column, split(s.l1_acc)))
      if not isinstance(s, (Barrier, Copy)) or s.route in (None, LINK): continue
      if isinstance(s.route, (Send, Gather)):
        # The sender chooses where data lands here.
        ends = (s.route.to, s.route.frm) if isinstance(s.route, Send) else (s.route.to,)
        if not all(map(is_core_only, ends)): raise _NotStatic
        to = column(ends[0])
        columns.append(to != 0)
        inbound.append((to, [column(p) for p in split(s.dst.offset)]))
  try: visit(nodes)
  except (_NotStatic, KeyError): return list(range(kernel.cores)), None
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
    if len(set(rows)) == len(first): return like, pending

def verify_memory(kernel, nodes, local=(), *, arrivals=None):
  for s in iter_stmts(nodes):
    for v in s.read_views:
      check(not (v.buf.dram and v.buf.output), "functional DRAM outputs cannot be read before return")
    for v in s.write_views:
      b = v.buf
      check(not b.is_param or b.value_range is None, "cannot write a range-contracted input")
      check(not b.is_param or b.output or b.mutable, f"{s.origin}: write to read-only {b.label}. Annotate the parameter with Mut[...]")
  domains = _check_scope(nodes)
  # Only memory effects matter. Execute the finite grid in lockstep at each
  # collective, keeping separate definite-write intervals for each worker.
  cores = range(kernel.cores)
  like,pending = _alike(kernel,nodes)
  everyone = cache(lambda active: frozenset(c for c in cores if like[c] in active))
  place = [dict(core_id=c, core_x=c//GRID_ROWS, core_y=c%GRID_ROWS) for c in cores]
  workers = {_coord(c):c for c in cores}
  initialized = defaultdict(list)
  env = [p.copy() for p in place]
  variables, fixed, extent = cache(lambda x:x.vars()), cache(_bounded), cache(View.extent_bytes)
  @cache
  def needs_check(v):
    return v.buf.l1 or v.buf.dram and (v.buf.core_mask is not None or (not fixed(v) if pending is None else v in pending))
  @cache
  def body_info(loop):
    # One symbolic iteration suffices if writes, branch choices and collective
    # membership don't vary. Reads must be initialized over the entire interval.
    def depends(s):
      if isinstance(s,Scope):
        # An inner loop can initialize a different prefix on each iteration.
        return loop.var in s.control.vars() and (s.is_guard or peer or body_info(s)[1])
      return isinstance(s,Copy) and isinstance(s.route,Send) and loop.var in s.route.to.vars() | s.route.frm.vars()
    ops = iter_stmts(loop.body)
    writes = [v for op in ops for v in op.write_views if needs_check(v)]
    views = writes + [v for op in ops for v in op.read_views if needs_check(v)]
    expand = any(v.buf.l1 and loop.var in v.offset.vars() for v in writes)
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
    if not needs_check(v): return
    b = v.buf
    if owner is None: owner = c
    if b.core_mask is not None: check(b.core_mask >> owner & 1, f"core {owner} does not own {b.label}")
    if not fixed(v):
      if not all(value(cond, c).vmin for cond in v.checks):
        check(False, f"index out of bounds or unproven in {v.render()} on core {c}. Use value_range or clamp")
      lo, hi = value(v.offset, c).bounds
      if lo < 0 or hi*v.dtype.itemsize + extent(v) > min(b.slot_bytes, 2**32): check(False, f"out of bounds: {v.render()}")
    if b.dram or b.is_param and not b.output: return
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
    return tuple(tuple(v for v in vs if needs_check(v)) for vs in (s.read_views, s.write_views))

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
          before = {k:list(v) for k,v in initialized.items()}
          walk(s.body, maybe)
          initialized.clear()
          initialized.update(before)
      elif isinstance(s, Scope):
        memory, expand, peer, peel = body_info(s)
        if not memory: continue
        counts = {c:value(s.n, c) for c in active}
        if any(n.vmin != n.vmax for n in counts.values()):
          # Dynamic loop counts are safe around collectives when they contain no
          # per-core scalar loads (so equal symbolic domains guarantee equal runtime
          # trip counts on every peer pair, checked by deliveries()).
          check(not peer or all(v.kind != "scalar" for v in variables(s.n)), "unproven peer loop count")
          # A split may be empty even when another worker's trip count is
          # dynamic. Specialize each induction variable to its own upper bound.
          possible = frozenset(c for c,n in counts.items() if n.vmax)
          for c in possible: env[c][s.var] = replace(s.var,hi=counts[c].vmax-1)
          before = {k:list(v) for k,v in initialized.items()}
          walk(s.body, possible, definite)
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
  _output_coverage(kernel,nodes)
  for b in kernel.outputs:
    if b.dram: continue
    mask = sum(1 << c for c in cores if initialized[b,like[c]] == [(0,b.slot_bytes)])
    check(mask and (b in local or b.core_mask in (None, mask)), "incomplete L1 output coverage")
    check(all(not initialized[b,like[c]] or mask >> c & 1 for c in cores), "partially initialized L1 output")
    masks[b] = mask
  return masks
