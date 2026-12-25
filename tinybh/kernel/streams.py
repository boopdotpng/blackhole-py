"""Project one choreography onto five concurrent RISC streams and verify their handoffs."""
from __future__ import annotations
from collections import Counter as Counts, defaultdict
from dataclasses import dataclass
from tinybh.helpers import VIZ, prod, round_up
from tinybh.hw.program import CTRL_MAX, DATA_BASE, KERNEL_CTRL, L1_END
from tinybh.kernel.ir import (Atomic, Barrier, BRISC, Copy, Gather, Group, Kernel, LINK, MATH, NCRISC, Node, PACK, Pack,
                              SRCA, SRCB, Scope, Send, SfpMacro, Sfpu, Stmt, Transpose, UNPACK, Unpack,
                              _fmt_stmt, effect, iter_stmts, resolve_lowering, walk_nodes)
from tinybh.kernel.fusion import fuse_sfpu
from tinybh.kernel.lregs import lregs_of
from tinybh.kernel.place import (CompileError, PlacedBuf, around, check, check_dst, collect_bufs, lower_fills,
                                 normalize_core_scopes, place_dst, place_l1, reuse_dst, seed_dst_validity)
from tinybh.kernel.noc import STREAM_BYTES, STREAM_MAX_DIMS, STREAM_MAX_STREAMS, Share, Stream, analyze_stream, loop_streams, stream_steps
from tinybh.kernel.sym import Bin, Const, Sym, Var, sym
from tinybh.kernel.sync import (BankTransport, Channel, Counter, CounterTransport, SemTransport, Semaphore, Signal,
                                allocate_channels, handoffs, stmt_riscs, verify_order, verify_sync)
from tinybh.kernel.view import Buf, View

NAMES = {UNPACK: "TRISC0 unpack", MATH: "TRISC1 math", PACK: "TRISC2 pack", BRISC: "BRISC", NCRISC: "NCRISC"}
Place = Buf | int

# **** Derived logical value provenance (analysis, not primary IR) ****

@dataclass(frozen=True, slots=True)
class Dep:
  place: Place; version: int; producer: Stmt | None = None
  def __str__(self) -> str:
    p = self.place
    tag = ("SrcA" if p == SRCA else "SrcB") if isinstance(p, int) else p.tag
    return f"{tag}.{self.version}"

@dataclass(frozen=True, slots=True)
class Provenance:
  reads: dict[Stmt, tuple[Dep, ...]]; writes: dict[Stmt, tuple[Dep, ...]]

def trace_provenance(root:Scope) -> Provenance:
  """Derive logical def-use provenance over the lowered Choreography."""
  versions, reads, writes = Counts(), {}, {}
  def fresh(p:Place, producer:Stmt|None=None) -> Dep:
    versions[p] += 1
    return Dep(p, versions[p], producer)
  def stmt_writes(s:Stmt):
    yield from (v.buf for v in s.write_views)
    yield from (b for b in (SRCA, SRCB) if effect(s).banks[1] & b or isinstance(s, Transpose) and b == SRCB)
  def walk(nodes:tuple[Node, ...], env:dict[Place, Dep]):
    read = lambda p: env.setdefault(p, Dep(p, 0, None))
    for n in nodes:
      if isinstance(n, Scope):
        changed = tuple(dict.fromkeys(p for op in iter_stmts(n.body) for p in stmt_writes(op) if not n.is_loop or p not in n.locals))
        walk(n.body, {**env, **{p: fresh(p) for p in changed}})
        env.update({p: fresh(p) for p in changed})
      else:
        changed = tuple(stmt_writes(n))
        banks = (b for b in (SRCA, SRCB) if effect(n).banks[0] & b)
        reads[n] = tuple(map(read, dict.fromkeys((*(v.buf for v in n.read_views), *banks, *changed))))
        writes[n] = outs = tuple(fresh(p, n) for p in changed)
        env.update(zip(changed, outs))
  walk(root.body, {})
  return Provenance(reads, writes)

# **** Five Projected RISC Streams ****

@dataclass(frozen=True, slots=True)
class SendPlan:
  arrival: Counter; credits: int; varying: bool; publish: bool
  @property
  def credit_addr(self): return self.credits + 16*(self.arrival.target-1) if self.varying else Const(self.credits)
  credit = property(lambda self: Const(1) if self.varying else self.arrival.target)

@dataclass(frozen=True, slots=True)
class Wait: cond: Sym; counter: Counter

@dataclass(frozen=True, slots=True)
class Step:
  op: Node
  waits: tuple[Signal, ...] = ()
  posts: tuple[Signal, ...] = ()
  body: tuple[Step, ...] = ()
  streams: tuple[Stream, ...] = ()
  send: SendPlan | None = None
  landed: tuple[Wait, ...] = ()
  retire: tuple[Wait, ...] = ()

@dataclass(frozen=True, slots=True)
class RiscStream:
  risc: int
  body: tuple[Step, ...]
  sem_inits: tuple[tuple[int, int, Sym], ...] = ()
  exit: tuple[Wait, ...] = ()
  retire: tuple[Wait, ...] = ()

# **** Complete Lowered 5-Stream Program ****

def _kernarg_offsets(params:tuple[Buf|Var, ...]) -> dict[int, int]:
  offs, off = {}, 0
  for p in sorted(params, key=lambda x: x.slot):
    sz = 8 if isinstance(p, Buf) else 4
    offs[p.slot] = off = round_up(off, sz)
    off += sz
  return offs

class StreamProgram:
  """Complete Layer 2 representation: five concurrent RISC streams joined by typed Channels."""
  def __init__(self, kernel:Kernel, *, l1_limit:int|tuple[int,...]=L1_END):
    self.kernel, self.name = kernel, kernel.name
    self.cores_sym = sym(kernel.cores)
    self.cores = int(self.cores_sym.vmax)
    self.kernargs = _kernarg_offsets(kernel.params)
    self.warnings: list[str] = []
    self.arrivals: dict[Copy, Sym] = {}

    # Keep the immutable pass outputs for VIZ only. Never rerun a pass to draw it.
    self.stages = {}
    def stage(name, body):
      if VIZ: self.stages[name] = body
      return body
    nodes = stage("choreography", kernel.verify(arrivals=self.arrivals))
    nodes = stage("normalize_core_scopes", normalize_core_scopes(nodes, self.cores))
    self.splits, self.sfpu_stats = [], {}
    nodes = stage("fuse_sfpu", fuse_sfpu(nodes, self.splits))
    nodes = stage("reuse_dst", reuse_dst(nodes))
    root = lower_fills(Scope.loop(Var("__kernel__",0,0,"loop"), 1, nodes))
    stage("lower_fills", root.body)
    root, self.seeded = seed_dst_validity(root)
    stage("seed_dst_validity", root.body)
    body, self.resolved = resolve_lowering(self.name, root.body)
    self.lowered = root.with_body(stage("infer_releases", body))
    self.provenance: Provenance = trace_provenance(self.lowered)

    # 2. Place Dst & index scopes
    self.bufs = collect_bufs(self.lowered, self.cores)
    place_dst(self.lowered, self.bufs)
    if bad_zeros := check_dst(self.lowered, self.bufs):
      raise CompileError(f"TT: SFPU reads unmaterialized ZEROACC rows in {next(iter(bad_zeros)).dst.render()}")

    self.l1_limit = l1_limit
    self._index()
    self.l1_end = place_l1(self.lowered, self.bufs, l1_limit=l1_limit, cores=self.cores)
    for pb in self.bufs.values():
      if pb.l1 and not pb.is_param and pb.depth == 1 and pb.buf.depth is not None and pb.trips > 1:
        self._warn(f"{pb.buf.label} has stages=1 inside {pb.trips}-trip loop (serializes DMA and Tensix). Omit stages or use stages=2..8")

    # 3. Allocate Channels & physical transports (semaphores, L1 counters, hw SrcA/B valid bits)
    es = handoffs(self.lowered, self.bufs)
    bound, self.sem_init, at, self.demoted = allocate_channels(self.lowered, es, self.cores, KERNEL_CTRL + 32*len(self.counts))
    self.zero, at = at, at + 16
    self.atomic = None
    if any(isinstance(s, Copy) and isinstance(s.route, Atomic) for s in self.path): self.atomic, at = at, at + 16
    self.channels = (*bound, *self._banks())
    # 4. Collectives, verification, 5-stream projection, and race check
    at = self._collectives(at)
    verify_sync(self.lowered, list(self.channels), self.sem_init, self.name, self.cores)
    self.streams = project_streams(self)
    verify_streams(self, self.streams)
    verify_order(self.lowered, self.bufs, list(self.channels), self.name)
    self._exchange(self._dma_descriptors(at))

  def _banks(self):
    # Keep concrete endpoints, including repeated handoffs in the same loop.
    for dst,deps in self.provenance.reads.items():
      for d in deps:
        if isinstance(d.place,int) and (src := d.producer) and src.risc != dst.risc:
          yield Channel("SrcA" if d.place == SRCA else "SrcB", src.risc, dst.risc, -1, -1, self.path[dst],
                        ring=d.place, transport=BankTransport(d.place,src,dst))

  def _index(self):
    self.path, self.counts, self.riscs = {}, {}, defaultdict(set)
    for x,path in walk_nodes(self.lowered.body,(self.lowered,)):
      if isinstance(x,Scope):
        if any(v.kind == "loop" for v in x.control.vars()):
          visits = prod(l.trips for l in path)*x.trips
          check(visits < 2**31, "loop progress counter overflow")
          at = KERNEL_CTRL + 32*len(self.counts)
          self.counts[x] = tuple(Var(f"visit{len(self.counts)}_{t}",0,visits,"count",ref=at+4*t) for t in range(5))
      else:
        self.path[x] = path
        for n in (*path,x): self.riscs[n].update(stmt_riscs(x))
    self.shared_sfpu = len({s.risc for s in self.path if isinstance(s, (Sfpu, SfpMacro))}) > 1
    self._pinned_lregs: dict[int, set[int]] = {}
    last, self.short_unpacks = {}, set[Pack]()
    for s in self.path:
      if isinstance(s, Sfpu) and (ls := lregs_of(s.expr)):
        check(not self.shared_sfpu, "explicit LRegs cannot survive an SFPU thread handoff")
        self._pinned_lregs.setdefault(s.thread, set()).update(ls)
      if isinstance(s, Pack) and isinstance(last.get(s.src.buf), Unpack): self.short_unpacks.add(s)
      for b in s.writes: last[b] = s

  def _collectives(self, at:int) -> int:
    self.shares: dict[Copy, Share] = {}
    self.sends: dict[Copy, SendPlan] = {}
    self.sent: dict[Stmt, int] = {}
    self.publish: dict[Copy, int] = {}
    writers = Counts(b for s in self.path for b in s.writes)
    for ch in self.channels:
      if not isinstance(ch.transport, CounterTransport) or ch.transport.progress is not None: continue
      s = ch.path[-1].body[ch.at_p]
      if isinstance(s, Copy) and ch.ring is self.bufs[s.local.buf if s.dma else s.dst.buf]:
        if s.route is None or self.path[s] == ch.ring.path and writers[s.dst.buf] == 1:
          self.publish[s] = ch.transport.addr
    for s, path in self.path.items():
      if not isinstance(s, (Copy, Barrier)): continue
      trips = prod(l.trips for l in path)
      if isinstance(s, Copy) and isinstance(s.route, Group) and s.src.buf.dram:
        b = self.bufs[s.dst.buf]
        check(trips < 2**31 and ((trips+b.depth-1)//b.depth) * (s.route.n.vmax-1) < 2**31, "multicast credit overflow")
        prior = self._prior(s)
        credits, at = at, at + 16*b.depth
        ready, ready_scope = None, ()
        if prior and all(u is not b.buf for u in prior):
          deepest = max((around(self.lowered, u, b.buf) for u in prior), key=len)
          if prod(l.trips for l in deepest) == 1 or len(deepest) < len(b.path):
            ready, ready_scope, at = at, deepest, at + 16
        self.shares[s] = Share(credits, self.publish.get(s), bool(prior), ready, trips > 1 or bool(prior), ready_scope)
      elif isinstance(s.route, Group):
        check(trips * max(1, s.route.n.vmax-1) < 2**31, "group counter overflow")
        self.sent[s], at = at, at + (48 if isinstance(s, Barrier) else 32)
      elif isinstance(s.route, Gather):
        self.sent[s], at = at, at + 16
      elif isinstance(s.route, Send):
        check(trips < 2**31, "Send counter overflow")
        b, epoch = self.bufs[s.dst.buf], self.epoch(path, NCRISC)
        varying = any(v.kind == "loop" for v in (s.route.to.vars() | s.route.frm.vars()))
        publish = s in self.publish and not varying and not any(x is not b and x.overlaps(b) for x in self.bufs.values())
        arrival = self.publish[s] if publish else at
        if not publish: at += 16
        self.sends[s] = SendPlan(Counter(arrival, epoch+1), at, varying, publish)
        at += 16 * (trips if varying else 1)
    return at

  def _dma_descriptors(self, at:int) -> int:
    self.dma_streams: dict[tuple[Scope, int], tuple[Stream, ...]] = {}
    self.stream_args, self.stream_dims = {}, {}
    def batches(steps:tuple[Step, ...], t:int):
      for k in steps:
        if k.streams:
          if isinstance(k.op, Scope) and k.op.is_loop: self.dma_streams[k.op, t] = k.streams
          yield k.streams
        yield from batches(k.body, t)
    for t in (BRISC, NCRISC):
      if not (arrays := list(batches(self.streams[t].body, t))): continue
      n = max(map(len, arrays))
      self.stream_args[t] = round_up(at, 16)
      at = self.stream_args[t] + n * STREAM_BYTES
      if any(len(s.merged) > 1 and any(not isinstance(d, Const) for d, _ in s.merged) for a in arrays for s in a):
        self.stream_dims[t], at = at, at + n * STREAM_MAX_DIMS * 8
    return at

  def _exchange(self, at:int):
    self.exchange_bytes = self.rounds = 0
    for s, path in self.path.items():
      if isinstance(s, Copy) and s.route is LINK:
        check(isinstance(self.cores_sym, Const) and all(l.is_loop and isinstance(l.n, int) for l in path),
              "exchange needs fixed cores and unconditional fixed-trip loops")
        n = int(s.dst.nbytes)
        check(n > 0 and n % 64 == 0 and self.exchange_bytes in (0, n), "exchange needs one 64B-multiple size per kernel")
        self.exchange_bytes = n
        self.rounds += prod(int(l.n) for l in path)
        check(self.rounds < 2**31, "exchange round counter overflow")
    self.exchange_ctrl = round_up(at, 16)
    self.ctrl = self.exchange_ctrl + (32 if self.exchange_bytes else 0) - KERNEL_CTRL
    check(self.ctrl <= CTRL_MAX, f"too many L1 hand-overs: {self.ctrl}/{CTRL_MAX} bytes")

  def _warn(self, msg:str):
    if (full := f"WARN {self.name}: {msg}") not in self.warnings: self.warnings.append(full)

  def epoch(self, path:tuple[Scope, ...], t:int) -> Sym:
    n: Sym = Const(0)
    for l in path[1:]:
      if l.is_loop: n = (self.counts[l][t] + l.var) if l in self.counts else (n * sym(l.n) + l.var)
      elif l in self.counts: n = self.counts[l][t]
    return n

  def slot(self, b:PlacedBuf, t:int) -> Sym:
    n, d = self.epoch(b.path, t), b.depth
    if d == 1 or n == Const(0): return Const(0)
    if n.vmax < d: return n
    return (n & (d - 1)) if (d & (d - 1)) == 0 else (n % d)

  def l1_base(self, b:PlacedBuf) -> Sym:
    return Var(f"__l1p{b.buf.slot}", 0, L1_END, "param", slot=b.buf.slot) if b.is_param else Const(b.at)

  def l1_rel(self, v:View, t:int) -> Sym:
    b = self.bufs[v.buf]
    return v.offset * v.dtype.itemsize + self.slot(b, t) * b.slot_bytes

  def l1_addr(self, v:View, t:int) -> Sym:
    b = self.bufs[v.buf]
    return self.l1_base(b) + self.l1_rel(v, t)

  def _prior(self, s:Copy):
    buf, prior, seen = self.bufs[s.dst.buf], set(), False
    for op in self.path:
      if op is s:
        seen = True
        continue
      for u in (*op.reads, *op.writes):
        if not seen:
          if u is buf.buf or u.l1 and buf.overlaps(self.bufs[u]): prior.add(u)
        elif (u is buf.buf and u in op.writes) or (u is not buf.buf and u.l1 and buf.overlaps(self.bufs[u])):
          if prod(l.trips for l in around(self.lowered, u, buf.buf)) > 1: prior.add(u)
    return prior

  def render(self) -> str: return render_streams(self)

# **** Endpoint Projection: Choreography -> 5 RISC Streams ****

def _project_endpoints(prog:StreamProgram):
  points = defaultdict(lambda: ({}, {}))
  for ch in prog.channels:
    if isinstance(ch.transport, BankTransport): continue
    src,dst = ch.nodes
    for wait, t, node in ((False,ch.p,src), (True,ch.c,dst)):
      events = points[node,t][0 if wait else 1]
      if isinstance(ch.transport, SemTransport):
        events[ch] = (0, Semaphore(ch.transport.slot))
      elif isinstance(ch.transport, CounterTransport):
        addr, (stride, rank) = ch.transport.addr, ch.transport.progress or (1, 1)
        rank -= ch.lag if wait else 0
        if addr not in events or rank > events[addr][0]:
          events[addr] = rank, Counter(addr, prog.epoch(ch.path, t)*stride + rank)
  return {key: tuple(tuple(x for _, x in side.values()) for side in pair) for key, pair in points.items()}

def _completion(prog:StreamProgram, s:Stmt, path:tuple[Scope, ...], addr:int, cond:Sym=Const(True)) -> Wait:
  target = prog.epoch(path, s.risc) + 1
  for l in prog.path[s][len(path):]:
    if l in prog.counts: target = prog.counts[l][s.risc]
    elif l.is_guard: cond = cond & l.cond
    else: target = target * sym(l.n)
  return Wait(cond, Counter(addr, target))

def _credits(sp:Stream, total:Sym):
  depth, group = sp.pb.depth, sp.s.route
  for i in range(depth):
    target = ((total + depth-1-i) // depth) * (group.n-1)
    if target.vmax: yield Wait(group.me.eq(group.lead), Counter(sp.share.credits + 16*i, target))

def _incoming(prog:StreamProgram, t:int):
  for s in prog.path:
    if s.risc != t: continue
    if s in prog.shares and prog.shares[s].publish: yield s, (prog.shares[s].flag, Const(True))
    if s in prog.sends and prog.sends[s].publish: yield s, (prog.sends[s].arrival.addr, s.route.frm.ne(0))

def _retirement(prog:StreamProgram, incoming, path, x, posts, streams, final):
  landed, retire = [], []
  for sp in streams:
    if sp.share is None: continue
    if not sp.share.publish: landed.append(Wait(Const(True), Counter(sp.share.flag, sp.first + sp.total)))
    if sp.repeats and sp.wait:
      if any(l.is_guard for l in sp.outer_path): retire.extend(_credits(sp, sp.first + sp.total))
      else: final.extend(_credits(sp, _completion(prog, sp.s, (prog.lowered,), sp.share.flag).counter.target))
  if posts and incoming:
    for s in iter_stmts((x,)):
      if s in incoming: landed.append(_completion(prog, s, path, *incoming[s]))
  return tuple(landed), tuple(retire)

def project_streams(prog:StreamProgram) -> tuple[RiscStream, ...]:
  """Project the lowered Choreography and Channels onto five independent RISC streams."""
  points = _project_endpoints(prog)
  def project(t:int) -> RiscStream:
    def walk(nodes:tuple[Node, ...], path:tuple[Scope, ...]):
      for x in nodes:
        if t not in prog.riscs[x]: continue
        waits, posts = points.get((x, t), ((), ()))
        body, streams, send = (), (), None
        if isinstance(x, Scope) and x.is_loop and t >= BRISC: streams = loop_streams(prog, x, t, path, points) or ()
        if isinstance(x, Scope):
          if not streams: body = tuple(walk(x.body, (*path, x)))
        elif isinstance(x, Copy) and x.dma:
          post = next((p for p in posts if p.addr == prog.publish.get(x)), None)
          sp, error = analyze_stream(prog, x, (), None, post, t, ())
          if sp is None: raise CompileError(f"invalid DMA: {error}")
          streams, posts = (sp,), tuple(p for p in posts if p is not post)
        elif isinstance(x, Copy) and isinstance(x.route, Send):
          send = prog.sends[x]
          if send.publish: posts = tuple(p for p in posts if p != send.arrival)
        landed, retire = _retirement(prog, incoming, path, x, posts, streams, final_credits)
        yield Step(x, waits, posts, body, streams, send, landed, retire)
    incoming, final_credits = dict(_incoming(prog, t)), []
    body = tuple(walk(prog.lowered.body, (prog.lowered,)))
    inits = tuple((i, n, cond) for (i, c, n), cond in prog.sem_init.items() if c == t)
    exits = tuple(_completion(prog,s,(prog.lowered,),*v) for s,v in incoming.items())
    return RiscStream(t,body,inits,exits,tuple(final_credits))
  return tuple(project(t) for t in range(5))

# **** Independent Projection Verification ****

def _verify_endpoints(prog:StreamProgram, points):
  sems, counters, justified = Counts(), {}, set()
  for (s, t), pair in points.items():
    for wait, events in zip((True, False), pair):
      for event in events:
        if isinstance(event, Semaphore): sems[s, t, wait, event.slot] += 1
        else:
          key = s, t, wait, event.addr
          check(key not in counters, "duplicate counter endpoint")
          counters[key] = event.target
  for ch in prog.channels:
    if isinstance(ch.transport, BankTransport): continue
    for wait, t, i in ((True, ch.c, ch.at_c), (False, ch.p, ch.at_p)):
      node = ch.path[-1].body[i]
      if isinstance(ch.transport, SemTransport):
        sems[node, t, wait, ch.transport.slot] -= 1
        continue
      assert isinstance(ch.transport, CounterTransport)
      key = node, t, wait, ch.transport.addr
      check(key in counters, "missing physical counter endpoint")
      step, rank = ch.transport.progress or (1, 1)
      target = prog.epoch(ch.path, t)*step + rank - (ch.lag if wait else 0)
      if counters[key] == target: justified.add(key)
      else: check(wait and (counters[key]-target).vmin > 0, "incorrect physical counter target")
  check(not any(sems.values()) and counters.keys() == justified, "unmatched physical wait or post")

def _expand(x:Sym):
  """Canonical polynomial for checking grouped, per-core DMA loop epochs."""
  if isinstance(x,Const): return {():int(x.val)} if x.val else {}
  if not isinstance(x,Bin) or x.op not in ("+","*"): return {(x,):1}
  a,b = _expand(x.a),_expand(x.b)
  terms = Counts()
  if x.op == "+":
    terms.update(a)
    terms.update(b)
  else:
    for f,i in a.items():
      for g,j in b.items(): terms[tuple(sorted(f+g,key=str))] += i*j
  return {f:i for f,i in terms.items() if i}

def verify_streams(prog:StreamProgram, streams:tuple[RiscStream, ...]):
  """Prove that the five projected streams preserve Choreography order, endpoints, and firmware contracts."""
  check(len(streams) == 5, "expected one program per RISC")
  points = {}
  def record(s, t, waits, posts):
    check((s, t) not in points, "duplicate RISC step")
    points[s, t] = waits, posts
  def check_dma(k:Step, path:tuple[Scope, ...], t:int):
    nest, expected = (), [k.op]
    while len(expected) == 1 and isinstance(expected[0], Scope) and expected[0].is_loop:
      loop = expected[0]
      check(not nest or loop not in prog.counts, "fused loop skips an inner visit counter")
      nest, expected = (*nest, loop), [s for s in loop.body if t in prog.riscs[s]]
    check(not k.body and 0 < len(k.streams) <= STREAM_MAX_STREAMS and
          all(isinstance(s, Copy) and s.dma for s in expected) and expected == [sp.s for sp in k.streams],
          "invalid DMA stream projection")
    posts = k.posts
    for sp in k.streams:
      s = sp.s
      check(prog.path[s] == (*path, *nest) and sp.pb is prog.bufs[s.local.buf], "incorrect stream storage or scope")
      check(nest or sp.wait is None, "standalone DMA must wait before launch")
      # Match the hardware iteration count, byte traversal and slot geometry
      # directly against the two original views, independent of batching.
      local,dram = s.local,s.src if s.src.buf.dram else s.dst
      total = sym(prod(sym(l.n) for l in nest))
      check(sp.dram == dram and sp.total == total and sp.share == prog.shares.get(s),"incorrect firmware transfer")
      check((sp.rem,list(sp.merged),sp.phase) == stream_steps(dram.offset*dram.dtype.itemsize,nest),
            "incorrect DRAM traversal")
      check(sp.rows*sp.row_bytes == local.nbytes and sp.rows > 0 and sp.row_bytes > 0,"incorrect DMA size")
      for v,stride in ((dram,sp.pitch),(local,sp.l1_stride)):
        r,width = v.row_runs()
        if r:
          check(len(r) == 1 and r[0][0] == sp.rows and width*v.dtype.itemsize == sp.row_bytes and
                stride == r[0][1]*v.dtype.itemsize,"incorrect DMA pitch")
        else: check(stride == (sp.row_bytes if sp.rows > 1 else 0),"incorrect contiguous DMA stride")
      pb = sp.pb
      if nest and pb.path[-len(nest):] == nest:
        check(sp.depth_sym == Const(pb.depth) and sp.slot_step == pb.slot_bytes == local.nbytes and
              sp.l1_addr == prog.l1_base(pb),"incorrect firmware ring")
      elif nest:
        first = prog.l1_addr(local,t).substitute({l.var:0 for l in nest})
        check(sp.depth_sym == (total if sp.slot_step else Const(1)) and sp.l1_addr == first,"incorrect linear L1 traversal")
        index = Const(0)
        for l in nest: index = index*sym(l.n)+l.var
        check((prog.l1_addr(local,t)-first-index*sp.slot_step).bounds == (0,0),"incorrect L1 slot stride")
      else:
        check(sp.depth_sym == Const(1) and not sp.slot_step and sp.l1_addr == prog.l1_addr(local,t),"incorrect standalone L1 address")
        check(sp.first == (prog.epoch(path,t) if sp.share or sp.post else Const(0)),"incorrect standalone DMA epoch")
      if nest:
        if sp.wait or sp.post or sp.share:
          first = prog.epoch(prog.path[s], t).substitute({l.var: 0 for l in nest})
          check(sp.outer_path == path and ((sp.first-first).bounds == (0,0) or _expand(sp.first) == _expand(first)),
                f"{prog.name}: firmware starts at {sp.first}, expected {first}")
        record(s, t, (sp.wait,) if sp.wait else (), (sp.post,) if sp.post else ())
      elif sp.post:
        check(sp.post == Counter(prog.publish.get(s), sp.first+1), "incorrect standalone DMA publication")
        posts = (*posts, sp.post)
    return posts
  def walk(nodes:tuple[Node, ...], steps:tuple[Step, ...], path:tuple[Scope, ...], t:int):
    expected = [n for n in nodes if t in prog.riscs[n]]
    check(len(expected) == len(steps) and all(k.op is n for k, n in zip(steps, expected)), "missing or reordered RISC step")
    for k in steps:
      s, posts = k.op, k.posts
      if k.streams: posts = check_dma(k, path, t)
      elif isinstance(s, Scope): walk(s.body, k.body, (*path, s), t)
      else:
        check(not k.body, "unexpected nested RISC step")
        check(not isinstance(s, Copy) or not s.dma, "missing DMA descriptor")
      check(k.send == prog.sends.get(s), "incorrect Send protocol")
      if k.send and k.send.publish: posts = (*posts, k.send.arrival)
      # Every incoming transfer must be observed before an enclosing post.
      # Unpublished multicast arrivals have no later consumer to do this.
      landed,retire = Counts(k.landed),Counts(k.retire)
      if k.posts:
        for op in iter_stmts((s,)):
          if op in incoming: landed[_completion(prog,op,path,*incoming[op])] -= 1
      for sp in k.streams:
        if not sp.share: continue
        if not sp.share.publish: landed[Wait(Const(True),Counter(sp.share.flag,sp.first+sp.total))] -= 1
        if sp.repeats and sp.wait:
          guarded = any(l.is_guard for l in sp.outer_path)
          visits = sp.first+sp.total if guarded else _completion(prog,sp.s,(prog.lowered,),sp.share.flag).counter.target
          (retire if guarded else final).subtract(_credits(sp,visits))
      check(not any(landed.values()) and not any(retire.values()), "incorrect remote completion or slot retirement")
      record(s, t, k.waits, posts)
  for t, program in enumerate(streams):
    check(program.risc == t, "incorrect RISC identity")
    check(program.sem_inits == tuple((i,n,c) for (i,r,n),c in prog.sem_init.items() if r == t), "incorrect semaphore initialization")
    incoming, final = dict(_incoming(prog,t)), Counts(program.retire)
    walk(prog.lowered.body, program.body, (prog.lowered,), t)
    exits = Counts(program.exit)
    for s,p in incoming.items(): exits[_completion(prog,s,(prog.lowered,),*p)] -= 1
    check(not any(exits.values()) and not any(final.values()), "incorrect remote exit waits")
  _verify_endpoints(prog, points)

# **** Pretty 5-Stream + Channel Renderer ****

def _fmt_sig(sig:Signal) -> str:
  return f"sem{sig.slot}" if isinstance(sig, Semaphore) else f"{sig.addr:#x}={sig.target.render()}"

def render_streams(prog:StreamProgram) -> str:
  """Render the Channels and five independent RISC streams."""
  lines = [f"streams {prog.name} (cores={prog.cores}, L1={(prog.l1_end - DATA_BASE)/1024:.1f} KiB, ctrl={prog.ctrl}B):"]
  if prog.channels:
    lines += ["  channels:", *(f"    {ch.fmt()}" for ch in prog.channels)]
  def signals(op, events):
    return f"{op}({', '.join(map(_fmt_sig,events))})" if events else ""
  def waits(pad, op, items):
    for w in items: lines.append(pad + signals(op,[w.counter]) + ("" if w.cond == Const(True) else f" on {w.cond}"))
  def emit(steps, pad):
    for k in steps:
      head = k.op.render()+":" if isinstance(k.op,Scope) else _fmt_stmt(k.op,prog.resolved)
      if k.streams: head += f" [FW_STREAM · {len(k.streams)} DMA stream{'s' if len(k.streams)>1 else ''}]"
      lines.append(pad + " ".join(filter(None,(signals("wait",k.waits), head))))
      inner = pad+"  "
      if k.streams and isinstance(k.op,Scope):
        path = prog.path[k.streams[0].s]
        for loop in path[path.index(k.op)+1:]:
          lines.append(inner + loop.render()+":")
          inner += "  "
      for sp in k.streams:
        desc = _fmt_stmt(sp.s,prog.resolved)+" " if isinstance(k.op,Scope) else ""
        sync = " ".join(f"{op}({_fmt_sig(sig)})" for op,sig in (("wait",sp.wait),("post",sp.post)) if sig)
        lines.append(f"{inner}{desc}×{sp.total} depth={sp.pb.depth} {sync}".rstrip())
      emit(k.body, pad+"  ")
      waits(pad,"retire",k.retire)
      waits(pad,"landed",k.landed)
      if k.posts: lines.append(pad + signals("post",k.posts))
  for t in (BRISC, UNPACK, MATH, PACK, NCRISC):
    st = prog.streams[t]
    lines.append(f"  stream {NAMES[t]}:")
    for slot,n,cond in st.sem_inits:
      lines.append(f"    sem_init(sem{slot}={n})" + ("" if cond == Const(True) else f" on {cond}"))
    if not st.body: lines.append("    (idle)")
    emit(st.body,"    ")
    waits("    ","exit",st.exit)
    waits("    ","retire",st.retire)
  return "\n".join(lines)

def lower_kernel(kernel:Kernel, *, l1_limit:int|tuple[int,...]=L1_END) -> StreamProgram:
  """Verify a Choreography Kernel and lower it to five verified RISC streams + Channels."""
  return StreamProgram(kernel, l1_limit=l1_limit)
