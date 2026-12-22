"""VIZ snapshots of the TT schedule. These nodes never enter the executable program."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from math import prod
from tinybh.compiler import UNPACK, place as dstrows
from tinybh.hw.program import KERNEL_CTRL, CTRL_MAX, PROG_SLOT0, DATA_BASE, L1_END, PROG_SLOT_BYTES
from tinybh.compiler.lower import NAMES, Edge, Loop, Lower, TTStreamsInfo, handoff, ops
from tinybh.ir.ops import Ops, PatternMatcher, UOp, graph_rewrite, srender, tracing, TrackedGraphRewrite

@dataclass(frozen=True)
class ScheduleStep(TrackedGraphRewrite):
  view:dict

def snapshot(root:UOp, name:str, **view):
  # Keep the original graph, with extra data on the trace only. Old pickles have plain TrackedGraphRewrites.
  graph_rewrite(root, PatternMatcher([]), name=name)
  if tracing and (steps:=tracing[-1].rewrites) and steps[-1].name == name:
    steps[-1] = ScheduleStep(**vars(steps[-1]), view=view)

def memory_map(k:Lower) -> dict:
  def region(name, base, size, kind="reserved"):
    return {"name":name, "base":base, "size":size, "kind":kind}
  regions = [region("Firmware", 0, KERNEL_CTRL), region("CB control", KERNEL_CTRL, CTRL_MAX),
             region("PMC", KERNEL_CTRL + CTRL_MAX, PROG_SLOT0 - (KERNEL_CTRL + CTRL_MAX)),
             *(region(f"Program arena {i}", DATA_BASE-(2-i)*PROG_SLOT_BYTES, PROG_SLOT_BYTES) for i in range(2))]
  dst, rows, cursor = [], set(), DATA_BASE
  for b in sorted((b for b in k.bufs.values() if not b.is_param), key=lambda b:b.at):
    common = {"slot":b.u.arg.slot, "depth":b.depth, "aliases":[a.u.arg.slot for a in k.bufs.values() if a is not b and a.overlaps(b)]}
    if b.l1:
      if b.at > cursor: regions.append(region("Free", cursor, b.at-cursor, "free"))
      regions.append({**region(b.name, b.at, b.size, "ring"), **common, "slot_bytes":b.slot_size})
      cursor = max(cursor, b.at+b.size)
    else:
      half = dstrows.tiles_per_half(b.u.dtype)
      rows.update(b.all_phys)
      dst.append({**common, "name":b.name, "bits":8*b.u.dtype.itemsize, "rows":b.shape[-2],
                  "tiles":prod(b.shape[:-2]), "starts":[b.at//16+i*half for i in range(b.depth)]})
  if cursor < L1_END: regions.append(region("Free", cursor, L1_END-cursor, "free"))
  free = sum(r["size"] for r in regions if r["kind"] == "free")
  return {"l1":{"regions":regions, "size":L1_END, "free":free, "used":L1_END-free, "pct":100*(L1_END-free)/L1_END},
          "dst":{"buffers":dst, "used_rows":len(rows), "rows":2*dstrows.HALF, "pct":100*len(rows)/(2*dstrows.HALF)}}

def trace_schedule(k:Lower, info:TTStreamsInfo):
  def label(e:Edge):
    return (f"sem{k.sem[e]}" if e.sem else f"counter {k.ctr[e]:#x}") + "  " + handoff(e)
  layout = [UOp(Ops.NOOP, arg=f"{name} @ " + (f"{at:#x} + {size} B" if size else f"row {at}")) for at,size,_,name in info.buffers]
  snapshot(UOp(Ops.LINEAR, src=tuple(layout), arg=str(info)), "place L1 and Dst", layout=memory_map(k))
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
  events:list[dict] = []
  edges = {e:i for i,e in enumerate(k.es)}
  def sync(e:Edge, kind:str, depth:int):
    events.append({"lane":NAMES[e.c if kind == "WAIT" else e.p], "kind":kind, "depth":depth, "edge":edges[e],
                   "resource":f"sem{k.sem[e]}" if e.sem else f"counter {k.ctr[e]:#x}", "lag":e.lag, "label":handoff(e)})
  def visit(loop:Loop, depth=0):
    for i,x in enumerate(loop.body):
      for e in k.es:
        if e.path[-1] is loop and e.at_c == i:
          sync(e, "WAIT", depth)
          post = previous(e) if e.lag else posts[e]
          emit(e.c, Ops.BARRIER, f"WAIT  {label(e)}", post)
      if isinstance(x, Loop):
        events.append({"kind":"loop", "depth":depth, "label":f"when {srender(x.cond)}" if x.cond is not None else f"loop × {srender(x.n)}"})
        visit(x, depth+1)
        events.append({"kind":"end", "depth":depth, "label":"end"})
      else:
        bufs = ", ".join(str(b.arg.slot) for b in (*x.reads, *x.writes))
        events.append({"kind":"op", "lane":NAMES[x.risc], "depth":depth, "label":f"{x.kind} [{bufs}]"})
        trips = " * ".join(srender(l.n) for l in k.path[x][1:]) or "1"
        if x.kind in ("mvmul", "elw"): emit(x.risc, Ops.BARRIER, "SrcA and SrcB valid (hardware)", tails[UNPACK])
        emit(x.risc, Ops.NOOP, f"{x.kind}  buffers [{bufs}]  x {trips}")
      for e in k.es:
        if e.path[-1] is loop and e.at_p == i:
          sync(e, "POST", depth)
          posts[e] = emit(e.p, Ops.BARRIER, f"POST  {label(e)}")
  visit(k.root)
  snapshot(UOp.sink(*tails.values()), "insert sync", swimlane={"lanes":list(NAMES.values()), "events":events})
