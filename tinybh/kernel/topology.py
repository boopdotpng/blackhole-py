"""Worker coordinates, workload partitioning and reciprocal on-chip NoC routes."""
from dataclasses import dataclass
from math import prod
from tinybh.hw import cfg
from tinybh.hw.program import GRID_ROWS, worker_x, worker_y
from tinybh.kernel.ir import Group, Send
from tinybh.kernel.place import check
from tinybh.kernel.sym import Const, Index, Sym, Var, is_core_only, sym
from tinybh.kernel.trace import _predicate, _trace, loop, on
from tinybh.kernel.view import _contiguous_strides

@dataclass(frozen=True, slots=True)
class Remote:
  device: int|None

@dataclass(frozen=True, slots=True, eq=False)
class _Coord(Index):
  x: Sym
  y: Sym

@dataclass(frozen=True, slots=True, eq=False)
class _ShardIndex(Index):
  active: Index

class Workers:
  def __init__(self, dims):
    if not dims or any(k in ("at","active") or k.startswith("_") or type(n) is not int or n < 1 for k,n in dims.items()):
      raise ValueError("expected positive named worker dimensions")
    tr = _trace()
    if prod(dims.values()) > (prod(tr.grid) if tr.partial else tr.cores): raise ValueError("worker map exceeds launch")
    self._dims = dims
    self.active = core.id < prod(dims.values())
    self._strides = dict(zip(dims,_contiguous_strides(tuple(dims.values()))))
    for k,n in dims.items(): setattr(self,k,core.id // self._strides[k] % n if self._strides[k]*n < prod(dims.values()) else core.id // self._strides[k])

  def at(self, **coords):
    if extra := coords.keys()-self._dims.keys(): raise TypeError(f"unknown worker axes {sorted(extra)}")
    index, valid = 0, Const(True)
    for k,n in self._dims.items():
      i = sym(coords.get(k,getattr(self,k)))
      valid &= (i >= 0) & (i < n)
      index += i*self._strides[k]
    h = _trace().grid[1]
    dest = coord(index//h,index%h)
    return _Coord(valid.where(dest.expr,0xfff),dest.x,dest.y)

class _Core:
  @property
  def id(self):
    tr = _trace()
    return self.x*tr.grid[1]+self.y if tr.partial else Index(Var("core_id", 0, tr.cores - 1, "special"))
  @property
  def x(self): return Index(Var("core_x", 0, (_trace().cores-1) // GRID_ROWS, "special"))
  @property
  def y(self): return Index(Var("core_y", 0, min(_trace().cores-1, GRID_ROWS - 1), "special"))

  def map(self, **dims): return Workers(dims)
  def offset(self, dx=0, dy=0, wrap=False):
    w,h = _trace().grid
    x,y = self.x+dx,self.y+dy
    return coord(x%w,y%h) if wrap else coord(x,y)
  def remote(self, device=None):
    if device is not None and (type(device) is not int or device < 0): raise ValueError("invalid remote device")
    return Remote(device)

core = _Core()

def coord(x, y):
  x, y = sym(x), sym(y)
  valid = (x >= 0) & (y >= 0) & (y < _trace().grid[1]) & (x*GRID_ROWS+y < _trace().cores)
  return _Coord(valid.where((y + 2) * 64 + x + (x < 7).where(1, 3), 0xfff),x,y)

def rect(x0, y0, w, h, *, root, noc=0):
  if noc not in (0, 1): raise ValueError("expected NoC 0 or 1")
  if not isinstance(root,_Coord): raise TypeError("rect requires a root coordinate")
  x0,y0,w,h = map(sym,(x0,y0,w,h))
  return Group(w*h, (sym(core.y)-y0)*w + sym(core.x)-x0, (root.y-y0)*w + root.x-x0, root.expr,
               sym(coord(x0,y0)) + sym(coord(x0+w-1,y0+h-1))*4096 + (noc << 24), noc=noc)

def all_cores(noc=1):
  if noc not in (0, 1): raise ValueError("expected NoC 0 or 1")
  if _trace().partial: return rect(0, 0, *_trace().grid, root=coord(0,0), noc=noc)
  return Group(Const(_trace().cores), sym(core.id), Const(0), sym(coord(0, 0)), Const(cfg.RECT_ALL | (noc << 24)), "all", noc)

def partition(extent, *, per_row=None):
  if type(extent) is not int or extent < 0: raise ValueError("expected a nonnegative core extent")
  n = prod(_trace().grid) if _trace().partial else _trace().cores
  def split(i, jobs, width):
    q, r = divmod(jobs, width)
    return i*q + i.min(r), (i < r).where(q+1, q)
  if per_row is None: return tuple(map(Index,split(sym(core.id), extent, n)))
  height = _trace().grid[1]
  if len(per_row) != height or min(per_row) < 0 or sum(per_row) != extent: raise ValueError("invalid row per_row")
  # Consecutive rows with identical partitions share one affine expression.
  row = 0
  while row < len(per_row):
    width, jobs = len(range(row, n, height)), per_row[row]
    start, size = split(sym(core.x), jobs, width)
    start += sum(per_row[:row]) + (sym(core.y)-row)*jobs
    if row == 0: base, count = start, size
    else:
      base = (sym(core.y) < row).where(base, start)
      count = (sym(core.y) < row).where(count, size)
    row += 1
    while row < len(per_row) and per_row[row] == jobs and len(range(row, n, height)) == width: row += 1
  return Index(base), Index(count)

def shard(*dims, per_row=None, uniform=False):
  """Uniform shards visit equal waves. Guard stores with where=job.active on the final wave."""
  if type(uniform) is not bool: raise TypeError("uniform must be bool")
  if uniform and per_row is not None: raise ValueError("uniform sharding uses all launched workers")
  if not dims or any(type(n) is not int or n < 0 for n in dims): raise ValueError("shard expects nonnegative integer extents")
  total = prod(dims)
  if not total: return
  if uniform:
    tr = _trace()
    workers = prod(tr.grid) if tr.partial else tr.cores
    base,size,step = core.id,(total+workers-1)//workers,workers
  else:
    base,size = partition(total,per_row=per_row)
    step = 1
  for wave in loop(size):
    raw = sym(base + wave*step)
    active = Index(raw < total if uniform else Const(True))
    idx = raw.min(total-1) if uniform else raw
    if len(dims) == 1: yield _ShardIndex(idx,active)
    else:
      strides = _contiguous_strides(dims)
      yield tuple(_ShardIndex(idx//s % d if i else idx//s,active) for i,(s,d) in enumerate(zip(strides,dims)))

def grid_2d(mb, nb, *, step=(1, 1)):
  rm, rn = step
  if min(rm, rn, mb, nb) < 1 or mb % rm or nb % rn: raise ValueError("grid_2d requires complete per-worker blocks")
  def waves(n, width):
    full, tail = divmod(n, width)
    if full:
      for i in loop(full): yield i*width, width
    if tail: yield full*width, tail
  tr = _trace()
  cols, rows = tr.grid
  if not tr.partial: cols = max(1,tr.cores//rows)
  for m, h in waves(mb//rm, rows):
    for n, w in waves(nb//rn, cols):
      with on((core.x < w) & (core.y < h)):
        row = rect(0, core.y, w, 1, root=coord(core.y % w, core.y))
        col = rect(core.x, 0, 1, h, root=coord(core.x, (core.x+1) % h), noc=1)
        yield (m+core.y)*rm, (n+core.x)*rn, row, col

def send_route(peer, where):
  """Invert a partial permutation. A sender predicate must not disable the receiver."""
  tr = _trace()
  to, enabled = sym(peer), Const(True) if where is None else _predicate(where)
  if not is_core_only(to): raise ValueError("noc.send needs a static core-only peer")
  mask = tr.mask & enabled
  addresses = {worker_y(c%GRID_ROWS)*64 + worker_x(c//GRID_ROWS):c for c in range(tr.cores)}
  inbound = {}
  for addr,c in addresses.items():
    env = dict(core_id=c, core_x=c//GRID_ROWS, core_y=c%GRID_ROWS)
    active = mask.substitute({v:env[v.name] for v in mask.vars() if v.kind == "special"})
    if not active.vmax: continue
    d = addresses.get(to.eval(env))
    check(d is not None, f"noc.send from worker {c} targets an inactive peer")
    check(d not in inbound, f"unmatched Send: multiple senders for worker {d}, use noc.gather")
    inbound[d] = (c-d, active)
  # Encode runs of the same inverse displacement, e.g. an entire column,
  # with one RV32 select. Physical NoC X coordinates have two holes.
  cid = Var("core_id",0,tr.cores-1,"special")
  frm = Const(0)
  start = 0
  while start < tr.cores:
    entry, stop = inbound.get(start), start+1
    while stop < tr.cores and inbound.get(stop) == entry: stop += 1
    if entry is not None:
      delta, active = entry
      src = cid+delta
      here = (cid >= start) & (cid < stop) & active
      frm = here.where(sym(coord(src//GRID_ROWS,src%GRID_ROWS)),frm)
    start = stop
  return Send(enabled.where(to,0),frm)
