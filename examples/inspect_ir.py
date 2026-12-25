"""Inspect Choreography (Layer 1) and 5-Stream + Channel IR (Layer 2).

Run `python -m examples.inspect_ir DIR` (with Graphviz installed) to emit SVGs,
or run without arguments to print the text choreography and five-stream views.
"""
from __future__ import annotations

from collections import defaultdict
from html import escape
from pathlib import Path
from subprocess import run
from textwrap import shorten

from tinybh import Tile, bf16, core, f32, dram, dst, fpu, kernel, loop, noc, on, pack, unpack
from tinybh.kernel import (BankTransport, CounterTransport, Kernel, Scope, SemTransport, StreamProgram, lower_kernel,
                           render_kernel, render_streams)
from tinybh.kernel.ir import _fmt_stmt, effect
from tinybh.kernel.streams import NAMES

_COLORS = ("#097662", "#7643a8", "#a24a17", "#2459ab", "#9c3661")
_SCOPE = "#475569"

def _quote(s): return '"' + str(s).replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n') + '"'

def _header(title):
  return ['digraph kernel {', 'graph [bgcolor="#fafbfd", pad=.25, nodesep=.36, ranksep=.36, labelloc=t, '
          f'fontname="DejaVu Sans Bold", fontcolor="#192c43", fontsize=15, label={_quote(title)}]',
          'node [shape=box, style="rounded,filled", fillcolor=white, margin="0.17,0.10", fontname="DejaVu Sans", fontsize=11]',
          'edge [fontname="DejaVu Sans Mono", fontsize=10, color="#75869b", fontcolor="#36465d", arrowsize=.65]']

def _box(node, color, title, details, tooltip):
  label = f'<B><FONT COLOR="{color}">{escape(title)}</FONT></B>'
  label += ''.join(f'<BR/><FONT POINT-SIZE="10" COLOR="#24354d">{escape(s)}</FONT>' for s in details if s)
  return f'n{node} [label=<{label}>, color="{color}", tooltip={_quote(tooltip)}]'

def _storage(b): return f"p{b.slot}" if b.is_param else f"b{b.id}"

def _placement(p):
  loc = f"L1 {p.at:#x}" if p.l1 else f"Dst row {p.at}"
  return f"{_storage(p.buf)}  ·  {p.buf.dtype.name}  ·  {loc}  × {p.depth}"

def choreography_dot(ir:Kernel, prog:StreamProgram|None=None) -> str:
  """Render the Choreography (or lowered Choreography with derived provenance and placements)."""
  out = _header(f"{ir.name}    /    " + ("Lowered Choreography" if prog else "Choreography"))
  nodes = prog.lowered.body if prog else ir.body
  resolved = prog.resolved if prog else None
  prov = prog.provenance if prog else None
  nid, edges = [0], []
  def next_id():
    i = nid[0]; nid[0] += 1; return i
  def walk(block, prev=None):
    for x in block:
      if isinstance(x, Scope):
        cid = next_id()
        head = f"LOOP  {x.var} < {x.n}" if x.is_loop else f"GUARD  {x.cond}"
        out.append(f'subgraph cluster_{cid} {{ color="#bdcadb" style="rounded,dashed" margin=16 label={_quote(head)}')
        prev = walk(x.body, prev)
        out.append('}')
      else:
        i = next_id()
        info = _fmt_stmt(x, resolved)
        roles = effect(x).riscs
        title = " + ".join(NAMES[t].split()[0] for t in roles) + "   /   " + type(x).__name__
        details = [shorten(info, width=62, placeholder="…")]
        if prog:
          details.extend(_placement(prog.bufs[b]) for b in x.writes if not b.is_param)
        tip = info
        if prov and x in prov.reads:
          tip += f"\n{', '.join(map(str, prov.reads[x]))} → {', '.join(map(str, prov.writes[x]))}"
        out.append(_box(i, _COLORS[roles[0]], title, details, tip))
        if prev is not None: edges.append(f'n{prev} -> n{i} [style=dotted, color="#95a4b9"]')
        prev = i
    return prev
  walk(nodes)
  return '\n'.join([*out, *edges, '}'])

def streams_dot(prog:StreamProgram) -> str:
  """Render the five independent RISC streams joined by typed Channels."""
  def steps(body, depth=0):
    for k in body:
      x = k.op
      name = (f"LOOP {x.var} < {x.n}" if x.is_loop else f"GUARD {x.cond}") if isinstance(x, Scope) else type(x).__name__
      if k.streams: name += f"   ·   {len(k.streams)} DMA stream" + ("s" if len(k.streams) > 1 else "")
      yield "› " * depth + name
      yield from steps(k.body, depth+1)
  out = _header(f"{prog.name}    /    Five RISC streams & channels")
  for t, st in enumerate(prog.streams):
    rows = list(steps(st.body)) or ["idle"]
    out.append(_box(t, _COLORS[t], NAMES[t], rows, "\n".join(rows)))
  groups = defaultdict(list)
  for ch in prog.channels:
    match ch.transport:
      case SemTransport(slot): via = f"sem {slot}"
      case CounterTransport(addr): via = f"{addr:#x}"
      case BankTransport(): via = "hw valid"
      case _: via = ""
    desc = f"  {ch.name}  ·  {via}"
    groups[ch.producer, ch.consumer, ch.lag, ch.kind == "bank"].append(desc)
  for (p, c, lag, is_bank), lines in groups.items():
    desc = "\n".join(lines)
    if lag: desc += f"\nlag {lag}"
    style = 'dotted' if is_bank else ('dashed, constraint=false, tailport=e, headport=e' if lag else 'solid')
    out.append(f'n{p} -> n{c} [label={_quote(desc)}, style={style}, color="{_COLORS[p]}"]')
  return '\n'.join([*out, '}'])

def inspect_kernel(ir:Kernel, directory:Path):
  directory.mkdir(parents=True, exist_ok=True)
  prog = lower_kernel(ir)
  for stage, dot in (("choreography", choreography_dot(ir)), ("lowered", choreography_dot(ir, prog)), ("streams", streams_dot(prog))):
    file = directory / f"{ir.name}-{stage}.svg"
    run(["dot", "-Tsvg", "-o", file], input=dot, text=True, check=True)
    print(file)

@kernel(cores=1)
def matmul(x: Tile[bf16, 8, 4], w: Tile[bf16, 8, 4]):
  acc = dst.alloc(Tile[f32, 4, 4], 0.)
  for k in loop(8):
    left = noc.read(x[k], stages=2)
    right = noc.read(w[k], stages=2)
    fpu.mvmul(acc, unpack.b(left), unpack.a(right), fidelity=2)
  y = dram.alloc(Tile[bf16, 4, 4])
  noc.write(pack(acc, dtype=bf16), to=y)
  return y

@kernel(cores=2)
def guarded(x: Tile[bf16, 4, 1]):
  y = dram.alloc(Tile[bf16, 4, 1])
  for i in loop(4):
    with on(core.id == 0): noc.write(noc.read(x[i]), to=y[i])
  return y

if __name__ == "__main__":
  import argparse
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path, nargs="?")
  args = parser.parse_args()
  for fn in (matmul, guarded):
    ir = fn.trace()
    if args.directory: inspect_kernel(ir, args.directory)
    else:
      print(render_kernel(ir))
      print()
      print(render_streams(lower_kernel(ir)))
      print("=" * 72)
