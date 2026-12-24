"""Project the checked schedule onto the five RISCs before encoding any instructions.

A handoff has two endpoints in one block. Project them together, then allow a
firmware transfer to own an endpoint only if it implements the same counter
sequence. A remote completion also has to reach this worker before a dependent
post or kernel exit. A local NoC drain alone cannot establish that.
"""
from __future__ import annotations
from collections import Counter as Counts, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING
from tinybh.kernel.ir import BRISC, Binding, Copy, Loop, Node, Send, When, iter_stmts
from tinybh.kernel.place import CompileError, check
from tinybh.kernel.stream import STREAM_MAX_STREAMS, Stream, analyze_stream, loop_streams
from tinybh.kernel.sym import Bin, Const, Sym, sym
from tinybh.kernel.sync import Counter, Semaphore, Signal
if TYPE_CHECKING: from tinybh.kernel.plan import KernelPlan

@dataclass(frozen=True, slots=True)
class SendPlan:
  arrival: Counter
  credits: int
  varying: bool
  publish: bool

  @property
  def credit_addr(self): return self.credits + 16*(self.arrival.target-1) if self.varying else Const(self.credits)

  @property
  def credit(self): return Const(1) if self.varying else self.arrival.target

@dataclass(frozen=True, slots=True)
class Wait:
  cond: Sym
  counter: Counter

@dataclass(frozen=True, slots=True)
class Step:
  binding: Binding
  waits: tuple[Signal,...]
  posts: tuple[Signal,...]
  body: tuple[Step,...] = ()
  streams: tuple[Stream,...] = ()
  send: SendPlan|None = None
  landed: tuple[Wait,...] = ()
  retire: tuple[Wait,...] = ()

  @property
  def node(self) -> Node: return self.binding.op

@dataclass(frozen=True, slots=True)
class Schedule:
  body: tuple[Step,...]
  exit: tuple[Wait,...] = ()
  retire: tuple[Wait,...] = ()

def _project(plan:KernelPlan):
  # Keep the strongest wait at each address. All the corresponding producer
  # ranks are ordered on the same RISC (verified by verify_sync).
  points = defaultdict(lambda: ({}, {}))
  for e in plan.es:
    for wait, t, i in ((False,e.p,e.at_p), (True,e.c,e.at_c)):
      events = points[e.path[-1].body[i], t][0 if wait else 1]
      if e.sem:
        events[e] = (0, Semaphore(plan.sem[e]))
      else:
        addr = plan.ctr[e]
        stride, rank = plan.progress.get(e,(1,1))
        rank -= e.lag if wait else 0
        if addr not in events or rank > events[addr][0]:
          events[addr] = rank, Counter(addr, plan.epoch(e.path,t)*stride + rank)
  return {key:tuple(tuple(x for _,x in side.values()) for side in pair) for key,pair in points.items()}

def _completion(plan, s, path, addr, cond=Const(True)):
  """Number of visits to s when the current visit to path has finished."""
  target = plan.epoch(path,s.risc) + 1
  for l in plan.path[s][len(path):]:
    if l in plan.counts: target = plan._count_var(l,s.risc)
    elif isinstance(l, When): cond = cond & l.cond
    else: target = target * sym(l.n)
  return Wait(cond, Counter(addr,target))

def _credits(sp, total):
  """Each peer acknowledges a consumed slot once, including the final partial wave."""
  depth, group = sp.pb.depth, sp.s.route
  for i in range(depth):
    target = ((total + depth-1-i) // depth) * (group.n-1)
    if target.vmax: yield Wait(group.me.eq(group.lead), Counter(sp.share.credits + 16*i,target))

def _incoming(plan, t):
  """These flags can be written by a peer, outside this RISC's transfer queue."""
  for s in plan.path:
    if s.risc != t: continue
    if s in plan.shares and plan.shares[s].publish: yield s, (plan.shares[s].flag,Const(True))
    if s in plan.sends and plan.sends[s].publish: yield s, (plan.sends[s].arrival.addr,s.route.frm.ne(0))

def _retirement(plan, incoming, path, x, posts, streams, final):
  landed, retire = [], []
  for sp in streams:
    if sp.share is None: continue
    if not sp.share.publish: landed.append(Wait(Const(True), Counter(sp.share.flag,sp.first + sp.total)))
    if sp.repeats and sp.wait:
      # Conditional paths may skip the last wave. Retire their slots here.
      if any(isinstance(l,When) for l in sp.outer_path): retire.extend(_credits(sp, sp.first + sp.total))
      else:
        done = _completion(plan,sp.s,(plan.root,),sp.share.flag)
        final.extend(_credits(sp, done.counter.target))
  if posts and incoming:
    for s in iter_stmts([x]):
      if s in incoming: landed.append(_completion(plan,s,path,*incoming[s]))
  return tuple(landed), tuple(retire)

def _exits(plan, incoming):
  return tuple(_completion(plan,s,(plan.root,),*p) for s,p in incoming.items())

def lower_schedule(plan:KernelPlan) -> tuple[Schedule,...]:
  points = _project(plan)
  def project(t):
    def walk(bindings, path):
      for binding in bindings:
        x = binding.op
        if t not in plan.riscs[x]: continue
        waits, posts = points.get((x,t), ((),()))
        body, streams, send = (), (), None
        if isinstance(x, Loop) and t >= BRISC:
          streams = loop_streams(plan,x,t,path,points) or ()
        if isinstance(x, (Loop,When)):
          if not streams: body = tuple(walk(binding.body, (*path,x)))
        elif isinstance(x, Copy) and x.dma:
          # FW_STREAM / FW_SHARE can publish one unit-stride counter.
          addr = plan.publish.get(x)
          post = next((p for p in posts if p.addr == addr), None)
          sp, error = analyze_stream(plan, x, (), None, post, t, ())
          if sp is None: raise CompileError(f"invalid DMA: {error}")
          streams = (sp,)
          posts = tuple(p for p in posts if p is not post)
        elif isinstance(x, Copy) and isinstance(x.route, Send):
          send = plan.sends[x]
          if send.publish: posts = tuple(p for p in posts if p != send.arrival)

        landed, retire = _retirement(plan,incoming,path,x,posts,streams,final_credits)
        yield Step(binding, waits, posts, body, streams, send, landed, retire)

    incoming, final_credits = dict(_incoming(plan,t)), []
    body = tuple(walk(plan.bindings,(plan.root,)))
    return Schedule(body, _exits(plan,incoming), tuple(final_credits))
  return tuple(project(t) for t in range(5))

def _verify_endpoints(plan, points):
  """Decode physical handoffs independently of _project.

  Every edge must be covered. Only identical counter posts and weaker waits
  may disappear. An extra wait is illegal even if all required waits exist.
  """
  sems, counters, justified = Counts(), {}, set()
  for (s,t),pair in points.items():
    for wait, events in zip((True,False),pair):
      for event in events:
        if isinstance(event,Semaphore): sems[s,t,wait,event.slot] += 1
        else:
          key = s,t,wait,event.addr
          check(key not in counters, "duplicate counter endpoint")
          counters[key] = event.target
  for e in plan.es:
    for wait,t,i in ((True,e.c,e.at_c),(False,e.p,e.at_p)):
      node = e.path[-1].body[i]
      if e.sem:
        sems[node,t,wait,plan.sem[e]] -= 1
        continue
      key = node,t,wait,plan.ctr[e]
      check(key in counters, "missing physical counter endpoint")
      step, rank = plan.progress.get(e,(1,1))
      target = plan.epoch(e.path,t)*step + rank - (e.lag if wait else 0)
      if counters[key] == target: justified.add(key)
      else: check(wait and (counters[key]-target).vmin > 0, "incorrect physical counter target")
  check(not any(sems.values()) and counters.keys() == justified, "unmatched physical wait or post")

def _expand(x:Sym) -> Counts[tuple[Sym,...]]:
  """Multiply out sums and products, so regrouped trip counts compare equal."""
  if x.vmin == x.vmax: return Counts({(): x.vmin})
  if not isinstance(x, Bin) or x.op not in ("+","*"): return Counts({(x,): 1})
  a, b, out = _expand(x.a), _expand(x.b), Counts()
  if x.op == "+":
    for terms in (a,b): out.update(terms)
  else:
    for f,j in a.items():
      for g,k in b.items(): out[f+g] += j*k
  return out

def verify_lowering(plan:KernelPlan, schedules:tuple[Schedule,...]):
  """Recover the logical iteration domain of each instruction and firmware endpoint."""
  check(len(schedules) == 5, "expected one program per RISC")
  points = {}
  def record(s,t,waits,posts):
    check((s,t) not in points, "duplicate RISC step")
    points[s,t] = waits, posts
  def streams(k, path, t):
    # Firmware may flatten only a perfect nest on this RISC. It cannot
    # execute an inner conditional, advance a second visit counter, or
    # cross a wait or post (checked by _verify_endpoints).
    x, nest = k.node, ()
    expected = [x]
    while len(expected) == 1 and isinstance(expected[0], Loop):
      loop = expected[0]
      check(not nest or loop not in plan.counts, "fused loop skips an inner visit counter")
      nest = (*nest, loop)
      expected = [s for s in loop.body if t in plan.riscs[s]]
    check(not k.body and 0 < len(k.streams) <= STREAM_MAX_STREAMS and
          all(isinstance(s,Copy) and s.dma for s in expected) and expected == [sp.s for sp in k.streams],
          "invalid DMA stream projection")
    posts = k.posts
    for sp in k.streams:
      s = sp.s
      check(plan.path[s] == (*path,*nest) and sp.pb is plan.bufs[s.local.buf], "incorrect stream storage or scope")
      check(nest or sp.wait is None, "standalone DMA must wait before launch")
      canonical, _ = analyze_stream(plan,s,nest,sp.wait,sp.post,t,path)
      check(sp == canonical, "incorrect firmware descriptor")
      if nest:
        if sp.wait or sp.post or sp.share:
          first = plan.epoch(plan.path[s],t).substitute({l.var:0 for l in nest})
          check(_expand(sp.first) == _expand(first) and sp.outer_path == path, f"{plan.name}: firmware starts at {sp.first}, expected {first}")
        record(s,t,(sp.wait,) if sp.wait else (),(sp.post,) if sp.post else ())
      elif sp.post:
        check(sp.post == Counter(plan.publish.get(s),sp.first+1), "incorrect standalone DMA publication")
        posts = (*posts,sp.post)
    return posts
  def walk(bindings, steps, path, t):
    expected = [b for b in bindings if t in plan.riscs[b.op]]
    check(len(expected) == len(steps) and all(k.binding is b for k,b in zip(steps,expected)), "missing or reordered RISC step")
    for k in steps:
      s, posts = k.node, k.posts
      if k.streams: posts = streams(k,path,t)
      elif isinstance(s,(Loop,When)): walk(k.binding.body,k.body,(*path,s),t)
      else:
        check(not k.body, "unexpected nested RISC step")
        check(not isinstance(s,Copy) or not s.dma, "missing DMA descriptor")
      check(k.send == plan.sends.get(s), "incorrect Send protocol")
      if k.send and k.send.publish: posts = (*posts,k.send.arrival)
      obligations = _retirement(plan,incoming,path,s,k.posts,k.streams,final)
      check((k.landed,k.retire) == obligations, "incorrect remote completion or slot retirement")
      record(s,t,k.waits,posts)
  for t,program in enumerate(schedules):
    incoming, final = dict(_incoming(plan,t)), []
    walk(plan.bindings,program.body,(plan.root,),t)
    check(program.exit == _exits(plan,incoming) and program.retire == tuple(final), "incorrect remote exit waits")
  _verify_endpoints(plan,points)
