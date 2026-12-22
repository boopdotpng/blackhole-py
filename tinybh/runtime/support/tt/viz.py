"""VIZ snapshots of the TT schedule. These nodes never enter the executable program."""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from tinybh.renderer import Estimates
from tinybh.renderer.tt import UNPACK
from tinybh.renderer.tt.lower import NAMES, Edge, Loop, Lower, ops
from tinybh.uop.ops import Ops, PatternMatcher, UOp, graph_rewrite, srender

@dataclass(frozen=True)
class TTStreamsInfo:
  name:str
  estimates:Estimates
  params:tuple[tuple[int, str], ...]
  buffers:tuple[tuple[int, int, int, str], ...]
  counters:tuple[tuple[int, str], ...]
  sems:tuple[tuple[int, str], ...]
  def __str__(self): return f"{self.name}  {len(self.buffers)} buffers  {len(self.counters)} counters  {len(self.sems)} semaphores"
  def ctrl_name(self, addr:int) -> str|None: return dict(self.counters).get(addr)

def trace_schedule(k:Lower, sink:UOp, estimates:Estimates):
  def handoff(e:Edge):
    return f"{NAMES[e.p]} -> {NAMES[e.c]}  {e.name}" + (f"  lag {e.lag}" if e.lag else "")
  def label(e:Edge):
    return (f"sem{k.sem[e]}" if e.sem else f"counter {k.ctr[e]:#x}") + "  " + handoff(e)
  params = {p.arg.slot:p for p in sink.toposort() if p.op is Ops.PARAM and p.arg.slot in k.kernargs}
  info = TTStreamsInfo(sink.arg.name, estimates,
    tuple((off, f"p{i} {params[i].dtype.name}{params[i].shape}") for i,off in k.kernargs.items()),
    tuple((b.at, b.size if b.l1 else 0, b.u.arg.slot, b.name) for b in k.bufs.values()),
    tuple((a, handoff(e)) for e,a in k.ctr.items()), tuple((s, handoff(e)) for e,s in k.sem.items()))
  layout = [UOp(Ops.NOOP, arg=f"{name} @ " + (f"{at:#x} + {size} B" if size else f"row {at}")) for at,size,_,name in info.buffers]
  graph_rewrite(UOp(Ops.LINEAR, src=tuple(layout), arg=info), PatternMatcher([]), name="TT place L1 and Dst")
  # Project the scheduled edges back onto the unlowered STORE graph. A loop handoff surrounds
  # the first/last participating store. A lagged wait belongs to the next trip, so don't create a cycle.
  before:dict[UOp,list[Edge]] = defaultdict(list)
  after:dict[UOp,list[Edge]] = defaultdict(list)
  for e in k.es:
    body = e.path[-1].body
    before[next(k.stores[o] for o in ops(body[e.at_c]) if o.risc == e.c)].append(e)
    after[next(k.stores[o] for o in reversed(ops(body[e.at_p])) if o.risc == e.p)].append(e)
  def previous(e:Edge): return UOp(Ops.NOOP, arg=f"previous epoch  {label(e)}")
  mapped:dict[UOp,UOp] = {}
  signals:dict[Edge,UOp] = {}
  for u in k.ordered:
    v = u.replace(src=tuple(mapped.get(s,s) for s in u.src))
    if u in before:
      waits = [UOp(Ops.BARRIER, src=(previous(e) if e.lag else signals[e],), arg="WAIT  "+label(e)) for e in before[u]]
      v = v.replace(src=(v.src[0].after(*waits), v.src[1]))
    for e in after.get(u, ()): signals[e] = UOp(Ops.BARRIER, src=(v,), arg="POST  "+label(e))
    mapped[u] = v
  root = mapped[k.ordered[-1]]
  graph_rewrite(root.replace(src=(*root.src, *(signals[e] for e in k.es if e.lag))), PatternMatcher([]), name="TT tile graph with sync")
  graph_rewrite(UOp(Ops.LINEAR, src=tuple(k.ordered)), PatternMatcher([]), name="TT linearize tiles")
  # Keep a chain per RISC. A forward wait depends on its post. A return edge consumes a credit from an
  # earlier iteration, represented by a separate input so the graph stays acyclic.
  tails:dict[int,UOp] = {}
  posts:dict[Edge,UOp] = {}
  def emit(t:int, op:Ops, name:str, *deps:UOp):
    tails[t] = UOp(op, src=(tails[t], *deps) if t in tails else deps, arg=f"{NAMES[t]}  {name}")
    return tails[t]
  def visit(loop:Loop):
    for i,x in enumerate(loop.body):
      for e in k.es:
        if e.path[-1] is loop and e.at_c == i:
          post = previous(e) if e.lag else posts[e]
          emit(e.c, Ops.BARRIER, f"WAIT  {label(e)}", post)
      if isinstance(x, Loop): visit(x)
      else:
        bufs = ", ".join(str(b.arg.slot) for b in (*x.reads, *x.writes))
        trips = " * ".join(srender(l.n) for l in k.path[x][1:]) or "1"
        if x.kind in ("mvmul", "elw"): emit(x.risc, Ops.BARRIER, "SrcA and SrcB valid (hardware)", tails[UNPACK])
        emit(x.risc, Ops.NOOP, f"{x.kind}  buffers [{bufs}]  x {trips}")
      for e in k.es:
        if e.path[-1] is loop and e.at_p == i: posts[e] = emit(e.p, Ops.BARRIER, f"POST  {label(e)}")
  visit(k.root)
  graph_rewrite(UOp.sink(*tails.values()), PatternMatcher([]), name="TT insert sync")
