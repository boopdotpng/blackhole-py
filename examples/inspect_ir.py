"""Offline RANGE/END experiment. Run python -m examples.inspect_ir DIR with Graphviz installed."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path
from subprocess import run
from textwrap import shorten

from tinybh import Tile, bf16, core, f32, full, kernel, load, loop, mm, on, output
from tinybh.kernel import TileEmitter
from tinybh.kernel.ir import SRCA, SRCB, Binding, Kernel, Loop, Value, When, _fmt_stmt, effect
from tinybh.kernel.plan import NAMES, KernelPlan
from tinybh.kernel.sym import Sym, Var
from tinybh.kernel.view import Buf


# A flat, ordered projection of the existing SSA. Range identity matters even for equal bounds.
@dataclass(frozen=True, eq=False)
class Range:
  index: Var|None  # None binds no index. The bool bound is a guard, executed zero or one time.
  bound: int|Sym
  locals: tuple[Buf,...]
  inputs: tuple[Value,...]
  params: tuple[Value,...]

@dataclass(frozen=True)
class End:
  start: Range
  yields: tuple[Value,...]
  outputs: tuple[Value,...]

def flatten(block:tuple[Binding,...]) -> Iterator[Range|End|Binding]:
  for b in block:
    x = b.op
    if isinstance(x, (Loop, When)):
      r = (Range(x.var, x.n, x.locals, b.inputs, b.params) if isinstance(x, Loop)
           else Range(None, x.cond, (), b.inputs, b.params))
      yield r
      yield from flatten(b.body)
      yield End(r, b.yields, b.outputs)
    else: yield b

def structure(events:Iterable[Range|End|Binding]) -> tuple[Binding,...]:
  """Reconstruct the trace. Kernel.schedule() still checks its SSA and memory effects."""
  stack, body = [], []
  for e in events:
    if isinstance(e, Range):
      stack.append((e, body))
      body = []
    elif isinstance(e, End):
      if not stack or stack[-1][0] is not e.start: raise ValueError("unmatched END")
      r, parent = stack.pop()
      if r.index is None:
        if r.locals or not isinstance(r.bound, Sym) or not r.bound.is_bool: raise ValueError("invalid guard")
        op = When(r.bound)
      else: op = Loop(r.index, r.bound, locals=r.locals)
      parent.append(Binding(op, r.inputs, e.outputs, r.params, tuple(body), e.yields))
      body = parent
    else: body.append(e)
  if stack: raise ValueError("unclosed RANGE")
  return tuple(body)

# The same colors identify the five processors in both graphs.
_COLORS = ("#097662", "#7643a8", "#a24a17", "#2459ab", "#9c3661")
_SCOPE = "#475569"

def _quote(s): return '"' + str(s).replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n') + '"'
def _names(values): return ", ".join(map(str, values))

def _header(title):
  return ['digraph kernel {', 'graph [bgcolor="#fafbfd", pad=.25, nodesep=.36, ranksep=.36, labelloc=t, '
          f'fontname="DejaVu Sans Bold", fontcolor="#192c43", fontsize=15, label={_quote(title)}]',
          'node [shape=box, style="rounded,filled", fillcolor=white, margin="0.17,0.10", fontname="DejaVu Sans", fontsize=11]',
          'edge [fontname="DejaVu Sans Mono", fontsize=10, color="#75869b", fontcolor="#36465d", arrowsize=.65]']

def _box(node, color, title, details, tooltip):
  label = f'<B><FONT COLOR="{color}">{escape(title)}</FONT></B>'
  label += ''.join(f'<BR/><FONT POINT-SIZE="10" COLOR="#24354d">{escape(s)}</FONT>' for s in details if s)
  return f'n{node} [label=<{label}>, color="{color}", tooltip={_quote(tooltip)}]'

def _storage(b):
  return f"p{b.slot}" if b.is_param else f"b{b.id}"

def _placement(p):
  loc = f"L1 {p.at:#x}" if p.l1 else f"Dst row {p.at}"
  return f"{_storage(p.buf)}  ·  {p.buf.dtype.name}  ·  {loc}  × {p.depth}"

def dataflow(ir:Kernel, plan:KernelPlan|None=None) -> str:
  """Draw bindings, including block arguments and yields. Entry versions have no producer."""
  out = _header(f"{ir.name}    /    " + ("Placed SSA" if plan else "Traced SSA"))
  defs, stack, edges = {}, [], []
  for i, item in enumerate(flatten(plan.bindings if plan else ir.body)):
    if isinstance(item, Range):
      ins, outs = item.inputs, item.params
      title = f"RANGE  {item.index} < {item.bound}" if item.index is not None else f"GUARD  {item.bound}"
      details = ["params  " + _names(outs) if outs else ""]
      info, color = title + "   locals " + ", ".join(map(_storage, item.locals)), _SCOPE
      out.append(f'subgraph cluster_{i} {{ color="#bdcadb" style="rounded,dashed" margin=16 label=""')
    elif isinstance(item, End):
      start = stack.pop()
      ins, outs = item.yields, item.outputs
      title = "END  " + (str(item.start.index) if item.start.index is not None else "guard")
      details = ["result  " + _names(outs) if outs else ""]
      info, color = "Skipped body forwards " + _names(item.start.inputs[:len(outs)]), _SCOPE
    else:
      ins, outs = item.inputs, item.outputs
      s = item.op
      info = _fmt_stmt(s, plan.resolved if plan else None)
      roles = effect(s).riscs
      title = " + ".join(NAMES[t].split()[0] for t in roles) + "   /   " + type(s).__name__
      color = _COLORS[roles[0]]
      details = [shorten(info, width=62, placeholder="…")]
      details.extend(f"output  {_storage(v.place)}  ·  {v.place.dtype.name}" for v in outs if isinstance(v.place, Buf) and v.place.output)
      if plan:
        details.extend(_placement(plan.bufs[b]) for b in s.writes if not b.is_param)
    out.append(_box(i, color, title, details, f"{info}\n{_names(ins)} → {_names(outs)}"))
    links = defaultdict(list)
    for v in ins:
      if v in defs: links[defs[v]].append(v)
    for j, vs in links.items():
      edges.append(f'n{j} -> n{i} [label={_quote(_names(vs))}]')
    if isinstance(item, End):
      if not links: edges.append(f'n{start} -> n{i} [style=invis]')
    elif stack and not any(j >= stack[-1] for j in links):
      edges.append(f'n{stack[-1]} -> n{i} [style=dotted, color="#95a4b9"]')
    defs.update(dict.fromkeys(outs, i))
    if isinstance(item, Range): stack.append(i)
    if isinstance(item, End):
      if item.start.index is not None:
        edges.append(f'n{i} -> n{start} [constraint=false, style=dashed, color="{_SCOPE}", label="next"]')
      out.append('}')
  return '\n'.join([*out, *edges, '}'])

def handoffs(plan:KernelPlan) -> str:
  """Group explicit channels by direction and lag. Dots mark direct bank dependencies."""
  def steps(body, depth=0):
    for k in body:
      x = k.node
      name = f"RANGE {x.var} < {x.n}" if isinstance(x, Loop) else f"GUARD {x.cond}" if isinstance(x, When) else type(x).__name__
      if k.streams: name += f"   ·   {len(k.streams)} DMA stream" + ("s" if len(k.streams) > 1 else "")
      yield "› " * depth + name
      yield from steps(k.body, depth+1)
  out = _header(f"{plan.name}    /    Five RISC programs")
  for t, schedule in enumerate(plan.schedules):
    rows = list(steps(schedule.body)) or ["idle"]
    out.append(_box(t, _COLORS[t], NAMES[t], rows, "\n".join(rows)))
  groups = defaultdict(list)
  for e in plan.es:
    scope = e.path[-1]
    tag = _storage(e.ring.buf) if e.ring else e.name
    signal = f"sem {plan.sem[e]}" if e.sem else f"{plan.ctr[e]:#x}"
    desc = f"  {tag}  ·  {signal}"
    tip = f"{e.name}   {type(scope.body[e.at_p]).__name__} → {type(scope.body[e.at_c]).__name__}"
    groups[e.p, e.c, e.lag].append((desc, tip))
  for (p,c,lag), lines in groups.items():
    desc, tip = map("\n".join, zip(*lines))
    if lag: desc += f"\nlag {lag}"
    style = 'dashed, constraint=false, tailport=e, headport=e' if lag else 'solid'
    out.append(f'n{p} -> n{c} [label={_quote(desc)}, tooltip={_quote(tip)}, style={style}, color="{_COLORS[p]}"]')
  # Only show bank values with a direct producer and consumer, never infer through a region.
  producers, banks = {}, defaultdict(set)
  for b in flatten(plan.bindings):
    if not isinstance(b, Binding): continue
    e = effect(b.op)
    for v in b.inputs:
      if v in producers and producers[v] != e.risc:
        banks[producers[v],e.risc].add("A" if v.place == SRCA else "B")
    for v in b.outputs:
      if v.place in (SRCA, SRCB) and e.gives & v.place: producers[v] = e.risc
  for (p,c), names in banks.items():
    label = "  Src" + "/".join(sorted(names)) + " valid"
    out.append(f'n{p} -> n{c} [label="{label}", style=dotted, color="{_COLORS[p]}"]')
  return '\n'.join([*out, '}'])

def inspect_kernel(ir:Kernel, directory):
  path = Path(directory)
  path.mkdir(parents=True, exist_ok=True)
  plan = TileEmitter(ir)
  for stage, dot in (("trace", dataflow(ir)), ("placed", dataflow(ir, plan)), ("sync", handoffs(plan))):
    file = path / f"{ir.name}-{stage}.svg"
    run(["dot", "-Tsvg", "-o", file], input=dot, text=True, check=True)
    print(file)

@kernel(cores=1)
def matmul(x: Tile[bf16, 8, 4], w: Tile[bf16, 8, 4]):
  acc = full(Tile[f32, 4, 4], 0.)
  for k in loop(8):
    left = load(x[k], stages=2)
    right = load(w[k], stages=2)
    acc += mm(left, right, phases=2)
  y = output(Tile[bf16, 4, 4])
  y[...] = acc
  return y

@kernel(cores=2)
def guarded(x: Tile[bf16, 4, 1]):
  y = output(Tile[bf16, 4, 1])
  for i in loop(4):
    with on(core.id == 0): y[i] = load(x[i])
  return y

if __name__ == "__main__":
  import argparse
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  args = parser.parse_args()
  for fn in (matmul, guarded):
    ir = fn.trace()
    rebuilt = replace(ir, body=structure(flatten(ir.body)))
    if TileEmitter(rebuilt).compile()[0] != fn.compile(): raise ValueError(f"{ir.name} changed after round trip")
    inspect_kernel(ir, args.directory)
