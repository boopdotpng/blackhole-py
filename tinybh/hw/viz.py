"""VIZ snapshots of the TT schedule. These nodes never enter the executable program."""
from __future__ import annotations
from collections import defaultdict
from tinybh.compiler import UNPACK
from tinybh.compiler.lower import NAMES, Edge, Loop, Lower, TTStreamsInfo, handoff, ops
from tinybh.ir.ops import Ops, PatternMatcher, UOp, graph_rewrite, srender

def trace_schedule(k:Lower, info:TTStreamsInfo):
  def label(e:Edge):
    return (f"sem{k.sem[e]}" if e.sem else f"counter {k.ctr[e]:#x}") + "  " + handoff(e)
  layout = [UOp(Ops.NOOP, arg=f"{name} @ " + (f"{at:#x} + {size} B" if size else f"row {at}")) for at,size,_,name in info.buffers]
  graph_rewrite(UOp(Ops.LINEAR, src=tuple(layout), arg=str(info)), PatternMatcher([]), name="place L1 and Dst")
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
  graph_rewrite(root.replace(src=(*root.src, *(signals[e] for e in k.es if e.lag))), PatternMatcher([]), name="tile graph with sync")
  graph_rewrite(UOp(Ops.LINEAR, src=tuple(k.ordered)), PatternMatcher([]), name="linearize tiles")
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
  graph_rewrite(UOp.sink(*tails.values()), PatternMatcher([]), name="insert sync")
