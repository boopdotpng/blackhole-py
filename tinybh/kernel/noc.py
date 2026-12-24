"""Lower DMA descriptors and emit BRISC / NCRISC programs."""
from __future__ import annotations
from dataclasses import dataclass
import struct
from typing import TYPE_CHECKING, cast
from tinybh.hw import cfg
from tinybh.kernel.asm import RInst, RV32Builder, S0, ZERO, _s32
from tinybh.helpers import prod
from tinybh.kernel.ir import Atomic, Barrier, BRISC, Copy, Gather, Group, LINK, NCRISC, RISC_NAMES, Scope, Send, scalar_views
from tinybh.kernel.sync import Counter
from tinybh.kernel.place import CompileError, PlacedBuf, check
from tinybh.kernel.sym import Bin, Const, Sym, Var, _exact_div, _linear_coeff, _split_add, _term_coeff, sym
from tinybh.kernel.view import Buf, View
if TYPE_CHECKING: from tinybh.kernel.streams import SendPlan, StreamProgram

STREAM_MAX_DIMS, STREAM_MAX_STREAMS, STREAM_PEER, STREAM_BYTES = 6, 8, 1, 80

def _inner_runs(v:View) -> list[tuple[int, int]]:
  runs = v.runs()
  check(all(isinstance(n,int) and isinstance(step,int) for n,step in runs), f"dynamic stride/shape run in {v.render()}")
  return runs[::-1] or [(1,1)]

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

def stream_steps(offset:Sym, nest:tuple[Scope,...]):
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

  flag = property(lambda self: self.publish or self.credits + 4)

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
  outer_path: tuple[Scope, ...]
  share: Share|None

  repeats = property(lambda self: any(l.is_loop for l in self.outer_path[1:]))

  @property
  def peer_steps(self):
    if self.wait is None: return Const(0)
    if self.repeats: return self.total
    return (self.total - self.pb.depth).max(0)

def analyze_stream(plan:StreamProgram, s:Copy, nest:tuple[Scope, ...], wait:Counter|None, post:Counter|None,
                   t:int, outer_before:tuple[Scope, ...]) -> tuple[Stream|None, str|None]:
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

  total = sym(prod(sym(l.n) for l in nest))

  if not nest:
    first, outer_path = plan.epoch(plan.path[s], t) if share or post else Const(0), ()
    l1_addr, depth_sym, slot_step = plan.l1_addr(local, t), Const(1), 0
  elif pb.path[-len(nest):] == nest and n * pb.depth == pb.size:
    outer_path = pb.path[:len(pb.path) - len(nest)]
    if wait is None and (not is_read or prod(l.trips for l in pb.path) > pb.depth):
      return None, "missing back-pressure edge"
    if nest[0] in plan.counts:
      first = plan.counts[nest[0]][t] * prod(sym(l.n) for l in nest[1:])
    else: first = plan.epoch(outer_path, t) * total
    l1_addr, depth_sym, slot_step = plan.l1_base(pb), cast(Sym, Const(pb.depth)), pb.slot_bytes
  elif not isinstance(s.route, Group) and pb.path == outer_before and wait is None and post is None:
    l1_rem, l1_coeffs = local.offset * sz, dict[Scope, int]()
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

def loop_streams(plan:StreamProgram, loop:Scope, t:int, path:tuple[Scope,...], points) -> tuple[Stream,...]|None:
  """Fuse the maximal perfect nest on this RISC without crossing any sync edge."""
  nest = [loop]
  while True:
    inner = nest[-1]
    body = [s for s in inner.body if t in plan.riscs[s]]
    if len(body) != 1 or not isinstance(body[0], Scope) or not body[0].is_loop or body[0] in plan.counts or (body[0],t) in points: break
    nest.append(body[0])
  if not all(isinstance(s, Copy) and s.dma for s in body): return None
  dmas = cast(list[Copy], body)
  def miss(why):
    if len(nest) == 1 and loop.trips > 1:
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

# **** Emit the two NoC programs ****

def _noc_ptr(plan:StreamProgram, b:RV32Builder, buf:Buf):
  if not (off := plan.kernargs[buf.slot]): return S0
  return b.emit(RInst("addi", rd=b.vreg(), rs1=S0, imm=off))

def _wait(b:RV32Builder, c:Counter):
  b.call(cfg.FW_WAIT, b.li(c.addr), b.eval_sym(c.target))

def _post(b:RV32Builder, counters):
  if not counters: return
  b.call(cfg.FW_WAIT, ZERO, ZERO)
  b.emit(RInst("fence"))
  for c in counters: b.st(ZERO, b.eval_sym(c.target), c.addr)
  b.emit(RInst("fence"))

def _share(plan:StreamProgram, b:RV32Builder, spec:Stream, t:int):
  g, share = spec.s.route, spec.share
  first, depth = spec.first, spec.pb.depth
  if share.rendezvous:
    line = b.eval_sym(share.credits + (first % depth)*16)
    b.gate(g.me.ne(g.lead), lambda: b.call(cfg.FW_INC, line, b.eval_sym(g.coord + (g.noc << 24))))
  def lead():
    if share.rendezvous: b.call(cfg.FW_WAIT, line, b.eval_sym((first // depth + 1) * (g.n-1)))
    _emit_stream_multi(plan, b, (spec,), t)
  b.gate(g.me.eq(g.lead), lead)

def _emit_stream_multi(plan:StreamProgram, b:RV32Builder, specs:tuple[Stream,...], t:int) -> None:
  args_base = plan.stream_args[t]
  for k, sp in enumerate(specs):
    s, dram, pb = sp.s, sp.dram, sp.pb
    merged, total, first, wait, post, outer_path = sp.merged, sp.total, sp.first, sp.wait, sp.post, sp.outer_path
    ndims, desc_addr = len(merged), args_base + k * STREAM_BYTES

    def fill_dma(rect:Sym=Const(0), cred:int=0, peers:Sym=Const(0), out_addr:int|None=None):
      step0 = merged[0][1]
      if ndims == 1: dims_ptr = ZERO
      elif all(isinstance(dm, Const) for dm, _ in merged):
        dims_ptr = b.rodata(struct.pack(f"<{ndims * 2}I", *(v for dm, stp in merged for v in (int(cast(Const, dm).val), stp & 0xffffffff))))
      else:
        db = b.li(plan.stream_dims[t] + k * STREAM_MAX_DIMS * 8)
        for d_i, (dm, stp) in enumerate(merged):
          b.st(db, b.eval_sym(dm), 8 * d_i); b.st(db, b.li(_s32(stp)), 8 * d_i + 4)
        dims_ptr = db
      oa = out_addr if out_addr is not None else (plan.zero + 4 if post is None else post.addr)
      fields = (sp.rem, _s32(step0), sp.l1_addr, sp.row_bytes, sp.depth_sym, total,
                wait.addr if wait else 0, oa, first, rect, cred, peers, sp.phase,
                sp.rows if sp.rows > 1 else 0, sp.pitch, sp.l1_stride, sp.slot_step, (ndims-1) << 8)
      b.st(ZERO, _noc_ptr(plan, b, dram.buf), desc_addr)
      for i,v in enumerate(fields, 1): b.st(ZERO, b.eval_sym(v), desc_addr + 4*i)
      b.st(ZERO, dims_ptr, desc_addr + 76)

    if not isinstance(s.route, Group): fill_dma(); continue
    g, share = s.route, sp.share
    out_addr = share.flag
    if not outer_path:
      fill_dma(g.rect, out_addr=out_addr)
      continue
    if share.ready is not None:
      # The local alias edge protects this core. Before slot zero, prove
      # all other cores have also retired their previous consumers.
      def ready():
        line = b.li(share.ready)
        b.call(cfg.FW_WAIT, ZERO, ZERO)
        b.gate(g.me.ne(g.lead), lambda: b.call(cfg.FW_INC, line, b.eval_sym(g.coord + (g.noc << 24))))
        b.gate(g.me.eq(g.lead), lambda: b.call(cfg.FW_WAIT, line, b.eval_sym(g.n-1)))
      b.gate(first.eq(0) & (total > 0), ready)
    def fill_lead(): fill_dma(g.rect, share.credits, g.n-1 if wait else Const(0), out_addr=out_addr)
    def fill_peer():
      for idx, val in ((5, pb.depth), (6, sp.peer_steps), (7, wait.addr if wait else 0), (9, first),
                       (10, g.coord + (g.noc << 24)), (11, share.credits), (12, 1), (18, STREAM_PEER)):
        b.st(ZERO, b.eval_sym(val), desc_addr + 4*idx)
    b.gate(g.me.eq(g.lead), fill_lead)
    b.gate(g.me.ne(g.lead), fill_peer)

  b.emit(RInst("fence"))
  b.call(cfg.FW_STREAM, b.li(args_base), b.li(len(specs)))

def _emit_send(plan:StreamProgram, b:RV32Builder, s:Copy, send:SendPlan):
  # The receiver lends a slot to the sender. The flag travels behind the
  # payload on the same virtual channel, so it can also publish the result.
  g, arrival = s.route, send.arrival
  b.gate(g.frm.ne(0), lambda: b.call(cfg.FW_INC, b.eval_sym(send.credit_addr), b.eval_sym(g.frm + (1 << 24))))
  def transfer():
    b.call(cfg.FW_WAIT, b.eval_sym(send.credit_addr), b.eval_sym(send.credit))
    b.call(cfg.FW_SEND, b.eval_sym(g.to), b.eval_sym(plan.l1_addr(s.dst,NCRISC)), b.eval_sym(plan.l1_addr(s.src,NCRISC)),
           b.li(int(s.src.nbytes)), b.li(arrival.addr), b.eval_sym(arrival.target))
  b.gate(g.to.ne(0), transfer)
  if send.publish: b.gate(g.frm.eq(0), lambda: _post(b,(arrival,)))
  else:
    b.call(cfg.FW_WAIT, ZERO, ZERO)
    b.gate(g.frm.ne(0), lambda: _wait(b,arrival))

def _emit_gather(plan:StreamProgram, b:RV32Builder, s:Copy):
  arrival, noc1 = plan.sent[s], 1 << 24
  b.gate(s.route.to.ne(0), lambda: (
    b.call(cfg.FW_SEND, b.eval_sym(s.route.to), b.eval_sym(plan.l1_addr(s.dst, NCRISC)),
           b.eval_sym(plan.l1_addr(s.src, NCRISC)), b.li(int(s.src.nbytes)), ZERO, ZERO),
    b.call(cfg.FW_WAIT, ZERO, ZERO),
    b.call(cfg.FW_INC, b.li(arrival), b.eval_sym(s.route.to + noc1))))
  b.gate(plan.arrivals[s].ne(0), lambda: b.call(cfg.FW_WAIT, b.li(arrival), b.eval_sym(plan.arrivals[s])))

def _emit_bcast_l1(plan:StreamProgram, b:RV32Builder, s:Copy|Barrier, t:int):
  # Rendezvous on the local worker first, then the group's leader. Every
  # arrival and release is monotonic, including repeated barriers in loops.
  g, line, target = s.route, plan.sent[s], plan.epoch(plan.path[s], t)+1
  b.call(cfg.FW_WAIT, ZERO, ZERO)
  if isinstance(s, Barrier):
    if t == BRISC:
      b.st(ZERO, b.eval_sym(target), line+32+4*t)
      b.emit(RInst("fence"))
      b.call(cfg.FW_WAIT, b.li(line), b.eval_sym(target))
      return
    for r in range(4): b.call(cfg.FW_WAIT, b.li(line+32+4*r), b.eval_sym(target))
  def leader():
    b.gate(g.n > 1, lambda: b.call(cfg.FW_WAIT, b.li(line+16), b.eval_sym(target * (g.n-1))))
    addr, size = (ZERO, ZERO) if isinstance(s, Barrier) else (b.eval_sym(plan.l1_addr(s.dst, t)), b.li(int(s.dst.nbytes)))
    b.call(cfg.FW_BCAST, addr, size, b.eval_sym(g.rect | noc), b.li(line), b.eval_sym(target))
  noc = int(t == NCRISC) << 24
  b.gate(g.me.ne(g.lead), lambda: (
    b.call(cfg.FW_INC, b.li(line+16), b.eval_sym(g.coord + noc)),
    b.call(cfg.FW_WAIT, b.li(line), b.eval_sym(target))))
  b.gate(g.me.eq(g.lead), leader)

def _emit_exchange(plan:StreamProgram, b:RV32Builder, s:Copy):
  b.call(cfg.FW_EXCHANGE, b.eval_sym(plan.l1_addr(s.src, BRISC)), b.eval_sym(plan.l1_addr(s.dst, BRISC)),
         b.li(int(s.src.nbytes)), b.li(plan.cores), b.li(plan.exchange_ctrl))
  b.emit(RInst("fence"))

def emit_noc(plan:StreamProgram, t:int, b:RV32Builder):
  program = plan.streams[t]
  def finish(waits, drain=False):
    if waits and drain: b.call(cfg.FW_WAIT, ZERO, ZERO)
    for w in waits: b.gate(w.cond, lambda: _wait(b,w.counter))
  def advance(x, amount):
    if x in plan.counts:
      count = plan.counts[x][t]
      b.st(ZERO, b.eval_sym(count+amount), count.ref)
      b.emit(RInst("fence"))
  def walk(steps):
    for k in steps:
      x = k.op
      for c in k.waits: _wait(b,c)
      if k.streams:
        if isinstance(x,Copy) and k.streams[0].share: _share(plan,b,k.streams[0],t)
        else: _emit_stream_multi(plan,b,k.streams,t)
        finish(k.retire,drain=True)
        if isinstance(x, Scope) and x.is_loop: advance(x, sym(x.n))
      elif isinstance(x, Scope) and x.is_loop:
        b.loop(x.var, x.n, lambda _: walk(k.body))
        advance(x, sym(x.n))
      elif isinstance(x, Scope):
        def gated():
          walk(k.body)
          advance(x, 1)
        b.gate(x.cond, gated)
      elif isinstance(x, Barrier) or isinstance(x.route, Group): _emit_bcast_l1(plan,b,x,t)
      elif isinstance(x.route, Atomic):
        b.call(cfg.FW_WAIT, ZERO, ZERO)
        b.call(cfg.FW_ATOMIC, b.eval_sym(plan.l1_addr(x.dst,t)), b.eval_sym(x.src._scalar()), b.li(plan.atomic))
      elif x.route is LINK: _emit_exchange(plan,b,x)
      elif isinstance(x.route, Send): _emit_send(plan,b,x,k.send)
      elif isinstance(x.route, Gather): _emit_gather(plan,b,x)
      else: raise CompileError(f"unsupported NoC statement {type(x).__name__} on {RISC_NAMES[t]}")
      finish(k.landed)
      _post(b,k.posts)
  def run_all():
    walk(program.body)
    finish(program.exit)
    # brisc_done and ncrisc_next drain on return. Only retirement needs it earlier.
    finish(program.retire, drain=True)
  if not isinstance(plan.cores_sym, Const):
    b.gate(Var("core_id", 0, max(0, plan.cores - 1), "special") < plan.cores_sym, run_all)
  else: run_all()
  # Firmware clears the control region and only reads descriptors. Omit zero
  # stores only for words that stay zero across ALL launches of this descriptor.
  if t in plan.stream_args:
    def descriptor(i): return i.op == "sw" and i.rs1 == ZERO and plan.stream_args[t] <= i.imm < plan.exchange_ctrl
    dirty = {i.imm for i in b.insts if descriptor(i) and i.rs2 != ZERO}
    b.insts[:] = [i for i in b.insts if not descriptor(i) or i.imm in dirty]
