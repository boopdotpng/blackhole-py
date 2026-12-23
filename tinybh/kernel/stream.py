"""Lower tile addresses to the firmware's nested DMA counters."""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast
from tinybh.helpers import prod
from tinybh.kernel.ir import Copy, Group, Loop, When, RISC_NAMES, scalar_views
from tinybh.kernel.sync import Counter
from tinybh.kernel.place import PlacedBuf, check, node_trips
from tinybh.kernel.sym import Bin, Const, Sym, Var, _split_add, _term_coeff, sym
from tinybh.kernel.view import View
if TYPE_CHECKING: from tinybh.kernel.plan import KernelPlan

STREAM_MAX_DIMS, STREAM_MAX_STREAMS, STREAM_PEER, STREAM_BYTES = 6, 8, 1, 80

def _inner_runs(v:View) -> list[tuple[int, int]]:
  rs = list(reversed(v.runs()))
  if not rs: return [(1, 1)]
  out: list[tuple[int, int]] = []
  for cnt, st in rs:
    check(isinstance(cnt, int) and isinstance(st, int), f"dynamic stride/shape run in {v.render()}")
    out.append((int(cnt), int(st)))
  return out

def _exact_div(s:Sym, d:int) -> Sym|None:
  if d == 1: return s
  const, terms = 0, dict[Sym, int]()
  for p in _split_add(s):
    if isinstance(p, Const): const += int(p.val)
    else:
      t, k = _term_coeff(p)
      terms[t] = terms.get(t, 0) + k
  if const % d != 0 or any(k % d != 0 for k in terms.values()): return None
  acc: Sym = Const(const // d)
  for t, k in terms.items():
    if k: acc = acc + t * (k // d)
  return acc

def _linear_coeff(s:Sym, v:Var) -> tuple[int, Sym]|None:
  const, k_v, rest = 0, 0, cast(Sym, Const(0))
  for p in _split_add(s):
    if isinstance(p, Const): const += int(p.val)
    else:
      t, k = _term_coeff(p)
      if t == v: k_v += k
      elif v in t.vars(): return None
      else: rest = rest + t * k
  return k_v, rest + const

def _quotient(x:Sym, v:Var) -> tuple[Sym,int]|None:
  """Recover (v + base) // divisor, including invariant terms lifted by sym._divmod."""
  if x == v: return Const(0), 1
  if isinstance(x, Bin) and x.op == "//" and isinstance(x.b, Const) and x.b.val > 0:
    if part := _quotient(x.a, v):
      base, divisor = part
      return base, divisor * x.b.val
  if isinstance(x, Bin) and x.op == "+":
    terms = list(_split_add(x))
    dep = [t for t in terms if v in t.vars()]
    if len(dep) == 1 and (part := _quotient(dep[0], v)):
      base, divisor = part
      return base + sum(t for t in terms if v not in t.vars()) * divisor, divisor

def _periodic(offset:Sym, v:Var):
  # Each floor((v + base)/d) contributes one jump every d iterations.
  # Modulo contributes a regular step and the opposite jump on wrap.
  jumps, bases = {1:0}, []
  for term in _split_add(offset):
    if v not in term.vars(): continue
    x, scale = _term_coeff(term)
    mod = None
    if isinstance(x,Bin) and x.op == "%" and isinstance(x.b,Const) and x.b.val > 0:
      x, mod = x.a, x.b.val
    if not (part := _quotient(x,v)): return None
    base, d = part
    jumps[d] = jumps.get(d,0) + scale
    if mod:
      d *= mod
      jumps[d] = jumps.get(d,0) - scale * mod
    bases.append((d,base))
  # A single odometer requires nested periods and a common starting phase.
  period, start = max(bases, key=lambda p:p[0])
  if period >= 2**31 or start.vmin < 0 or start.vmax >= 2**31: return None
  if any(_exact_div(start-base, d) is None for d,base in bases): return None
  dims, step, prev = [], jumps[1], 1
  for d in sorted(jumps)[1:]:
    n, rem = divmod(d,prev)
    if rem: return None
    dims.append((Const(n),step))
    step, prev = n*step + jumps[d], d
  # The outermost dimension supplies the carry. Stream.total terminates
  # the stream, including partial first and last rows of a worker shard.
  return offset.substitute({v:0}), [*dims,(Const(1),step)], start % period

def stream_steps(offset:Sym, nest:tuple[Loop,...]):
  """Return starting byte offset, inner-first (count, step) pairs and initial phase."""
  dims = []
  for l in reversed(nest):
    lc = _linear_coeff(offset, l.var)
    if lc is None: return _periodic(offset,l.var) if len(nest) == 1 else None
    step, offset = lc
    n = sym(l.n)
    if n == Const(1): continue
    if dims and isinstance(dims[-1][0], Const) and step == dims[-1][0].val * dims[-1][1]:
      dims[-1] = dims[-1][0] * n, dims[-1][1]
    else: dims.append((n,step))
  return offset, dims or [(Const(1),0)], Const(0)

@dataclass(frozen=True, slots=True)
class Share:
  """A group owns one credit line per slot and one completion flag."""
  credits: int
  publish: int|None
  reused: bool
  ready: int|None
  rendezvous: bool

  @property
  def flag(self): return self.publish or self.credits + 4

@dataclass(frozen=True, slots=True)
class Stream:
  s: Copy
  dram: View
  pb: PlacedBuf
  rem: Sym
  phase: Sym
  merged: tuple[tuple[Sym, int], ...]
  total: Sym
  first: Sym
  l1_addr: Sym
  depth_sym: Sym
  slot_step: int
  rows: int
  row_bytes: int
  pitch: int
  l1_stride: int
  wait: Counter|None
  post: Counter|None
  outer_path: tuple[Loop|When, ...]
  share: Share|None

  @property
  def repeats(self): return any(isinstance(l,Loop) for l in self.outer_path[1:])

  @property
  def peer_steps(self):
    if self.wait is None: return Const(0)
    if self.repeats: return self.total
    return (self.total - self.pb.depth).max(0)

def analyze_stream(plan:KernelPlan, s:Copy, nest:tuple[Loop, ...], wait:Counter|None, post:Counter|None,
                   t:int, outer_before:tuple[Loop|When, ...]) -> tuple[Stream|None, str|None]:
  is_read = s.src.buf.dram
  local, dram = (s.dst, s.src) if is_read else (s.src, s.dst)
  pb, sz, n = plan.bufs[local.buf], local.dtype.itemsize, int(local.nbytes)
  share = plan.shares.get(s)
  sides = (_inner_runs(dram), _inner_runs(local))
  row = min(sd[0][0] for sd in sides)
  rows = n // sz // row
  if not all(sd[0][1] == 1 and (len(sd) == 1 or (len(sd) == 2 and sd[0][0] == row)) for sd in sides):
    return None, "3D+ non-contiguous DMA view"
  if rows == 1 or all(len(sd) == 1 for sd in sides):
    rows_out, row_bytes, pitch, l1_stride = 1, n, 0, 0
  else:
    pitch, l1_stride = ((sd[1][1] if len(sd) == 2 else row) * sz for sd in sides)
    rows_out, row_bytes = rows, row * sz
    if isinstance(s.route, Group) and l1_stride != row_bytes: return None, "2D Share with strided L1"

  if nest:
    epoch = plan.epoch(plan.path[s],t)
    if wait and wait.target != epoch + (1 - (pb.depth if is_read else 0)): return None, "non-ring wait"
    if post and post.target != epoch + 1: return None, "non-unit progress"
    if any(l.var in v.offset.vars() for v in scalar_views(dram.offset) for l in nest):
      return None, "indirect index varies within the stream"
    if share:
      if share.reused and share.ready is None: return None, "reused multicast destination"
      # A stream can publish each arrival on one counter only.
      if post and share.publish != post.addr: return None, "multicast arrival also awaited by another buffer"
  steps = stream_steps(dram.offset * dram.dtype.itemsize, nest)
  if steps is None: return None, "non-linear DRAM offset"
  rem, merged, phase = steps
  if len(merged) > STREAM_MAX_DIMS: return None, f">{STREAM_MAX_DIMS} non-contiguous loop dims"

  total: Sym = Const(1)
  for l in nest: total = total * sym(l.n)

  if not nest:
    first, outer_path = plan.epoch(plan.path[s], t) if share or post else Const(0), ()
    l1_addr, depth_sym, slot_step = plan.l1_addr(local, t), Const(1), 0
  elif pb.path[-len(nest):] == nest and n * pb.depth == pb.size:
    outer_path = pb.path[:len(pb.path) - len(nest)]
    if wait is None and (not is_read or prod(node_trips(l) for l in pb.path) > pb.depth):
      return None, "missing back-pressure edge"
    if nest[0] in plan.counts:
      inner_prod: Sym = Const(1)
      for l in nest[1:]: inner_prod = inner_prod * sym(l.n)
      first = plan._count_var(nest[0], t) * inner_prod
    else: first = plan.epoch(outer_path, t) * total
    l1_addr, depth_sym, slot_step = plan.l1_base(pb), cast(Sym, Const(pb.depth)), pb.slot_bytes
  elif not isinstance(s.route, Group) and pb.path == outer_before and wait is None and post is None:
    l1_rem, l1_coeffs = local.offset * sz, dict[Loop, int]()
    for l in reversed(nest):
      lc = _linear_coeff(l1_rem, l.var)
      if lc is None: return None, "partial/outer-scoped L1 buffer"
      l1_coeffs[l], l1_rem = lc
    nz = [l for l in nest if not (isinstance(l.n, int) and l.n == 1)]
    l1_step = l1_coeffs[nz[-1]] if nz else 0
    if not (l1_step >= 0 and all(isinstance(x.n, int) for x in nz[1:]) and all(
        l1_coeffs[l] == l1_step * prod(int(x.n) for x in nz[i + 1:]) for i, l in enumerate(nz))):
      return None, "partial/outer-scoped L1 buffer"
    outer_path = outer_before
    l1_addr = plan.l1_base(pb) + plan.slot(pb, t) * pb.slot_bytes + l1_rem
    depth_sym = Const(1) if l1_step == 0 else total
    slot_step, first = l1_step, Const(0)
  else:
    return None, "partial/outer-scoped L1 buffer"

  return Stream(s, dram, pb, rem, phase, tuple(merged), total, first, l1_addr, depth_sym, slot_step,
                rows_out, row_bytes, pitch, l1_stride, wait, post, outer_path, share), None

def loop_streams(plan:KernelPlan, loop:Loop, t:int, path:tuple[Loop|When,...], points) -> tuple[Stream,...]|None:
  """Fuse the maximal perfect nest on this RISC without crossing any sync edge."""
  nest = [loop]
  while True:
    inner = nest[-1]
    body = [s for s in inner.body if t in plan.riscs[s]]
    if len(body) != 1 or not isinstance(body[0], Loop) or body[0] in plan.counts or (body[0],t) in points: break
    nest.append(body[0])
  if not all(isinstance(s, Copy) and s.dma for s in body): return None
  dmas = cast(list[Copy], body)
  def miss(why):
    if len(nest) == 1 and node_trips(loop) > 1:
      plan._warn(f"{RISC_NAMES[t]} loop missed FW_STREAM ({why}). Using one stream per iteration")
  if len(dmas) > STREAM_MAX_STREAMS: return miss(f">{STREAM_MAX_STREAMS} concurrent DMAs")
  if len({s.local.buf for s in dmas}) != len(dmas): return miss("multiple DMAs share one L1 buffer")
  streams = []
  for s in dmas:
    waits, posts = points.get((s,t), ((),()))
    if len(waits) > 1 or len(posts) > 1: return miss("multiple sync edges")
    # Two stores can reuse a packed slab. The earlier DMA must retire before
    # the packer can overwrite it, and the later DMA waits for that pack.
    for other in streams:
      if plan.bufs[s.local.buf].overlaps(other.pb) and not (s.dst.buf.dram and other.s.dst.buf.dram and waits and other.post):
        return miss("aliased stream slots")
    spec, err = analyze_stream(plan, s, tuple(nest), next(iter(waits), None), next(iter(posts), None), t, path)
    if spec is None: return miss(err)
    streams.append(spec)
  return tuple(streams)
