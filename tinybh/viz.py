"""Trace Blackhole kernels at VIZ=1, add per-worker counters at VIZ=2. Inspect with python3 -m tinybh.viz."""
from __future__ import annotations
import argparse, atexit, collections, difflib, json, os, pickle, statistics, sys
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
import numpy as np
from tinybh.helpers import VIZ
from tinybh.hw import pmc
from tinybh.hw.disasm import disassemble
from tinybh.hw.program import DATA_BASE, GRID_ROWS, PROG_MAX_BYTES, Grid
from tinybh.kernel.sym import core_mask_upper, fmt_core_mask, sym

DEFAULT_VIZ_PATH = "/tmp/tinybh_viz.pkl"

@dataclass(frozen=True)
class VizBuf:
  name: str
  origin: str
  space: str       # "L1" | "Dst"
  dtype: str
  shape: tuple[int, ...]
  depth: int
  at: int
  size: int
  core_mask: int
  scope: str
  layout: str = ""
  value_range: tuple|None = None

@dataclass(frozen=True)
class VizStage:
  name: str
  text: str

@dataclass(frozen=True)
class VizKernel:
  pid: int
  name: str
  cores: int
  l1_end: int
  ctrl: int
  image: bytes
  ir: str
  bufs: tuple[VizBuf, ...]
  warnings: tuple[str, ...]
  active: int = -1
  limits: tuple = ()
  stats: dict|None = None
  stages: tuple[VizStage, ...] = ()
  svg: str = ""

@dataclass(frozen=True)
class VizEvent:
  idx: int
  device: str
  kind: str        # "exec" | "copy_local" | "copy_host" | "link" | "ring"
  name: str
  pid: int         # 0 for non-exec
  cores: int
  elapsed_us: float
  pmc_names: tuple[str, ...] = ()
  pmc_rows: bytes = b""

_KERNELS: dict[int, VizKernel] = {}
_EVENTS: list[VizEvent] = []
_MARKERS, _GRAPHS = [], []
_REGISTERED = False
_LEVEL = 0

def viz_path() -> str: return os.getenv("VIZ_OUT", DEFAULT_VIZ_PATH)

def _flush():
  if not (_EVENTS or _KERNELS): return
  path = viz_path()
  lvl = _LEVEL or int(VIZ.value)
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  with open(path, "wb") as f:
    pickle.dump({"version": 2, "level": lvl, "kernels": _KERNELS, "events": _EVENTS, "markers": _MARKERS, "graphs": _GRAPHS}, f)
  tot_us = sum(e.elapsed_us for e in _EVENTS)
  tot_s = f"{tot_us:.1f} us" if tot_us < 1000 else f"{tot_us / 1000:.2f} ms"
  execs = sum(1 for e in _EVENTS if e.kind == "exec")
  print(f"VIZ={lvl}: {execs} kernel launch(es) ({len(_EVENTS)} ops, {tot_s}) -> {path}  "
        f"(inspect: python3 -m tinybh.viz)", file=sys.stderr)

def _ensure_hook():
  global _REGISTERED, _LEVEL
  _LEVEL = max(_LEVEL, int(VIZ.value))
  if not _REGISTERED:
    _REGISTERED = True
    atexit.register(_flush)

def profile_marker(name:str):
  if VIZ: _MARKERS.append((name, len(_EVENTS)))

def record_graph(graph):
  _ensure_hook()
  def describe(t):
    x = t.tensor
    return dict(first=t.first, last=t.last, name=graph.launches[t.first].name if t.first < len(graph.launches) else "unused", addr=t.mem.addr if t.mem else t.addr,
                mask=x.core_mask, size=x.nbytes, dtype=x.dtype.name, card="offline" if x.is_abstract else x.card.name)
  _GRAPHS.append([describe(t) for t in graph._temps.values()])

def render_swimlane_svg(prog) -> str:
  """Render a self-contained 5-swimlane SVG (BRISC | UNPACK | MATH | PACK | NCRISC) with Channel arrows."""
  from html import escape
  from textwrap import shorten
  from tinybh.kernel.ir import BRISC, MATH, NCRISC, PACK, UNPACK, Scope, _fmt_stmt, effect
  from tinybh.kernel.sync import BankTransport, CounterTransport, SemTransport

  cols = (BRISC, UNPACK, MATH, PACK, NCRISC)
  col_idx = {r: i for i, r in enumerate(cols)}
  titles = ("BRISC", "TRISC0 UNPACK", "TRISC1 MATH", "TRISC2 PACK", "NCRISC")
  colors = ("#0d7c66", "#2563eb", "#7c3aed", "#c2410c", "#be123c")
  bg_tints = ("#ecfdf5", "#eff6ff", "#f5f3ff", "#fff7ed", "#fff1f2")

  margin_x, col_w, col_gap = 28, 210, 86
  width = margin_x * 2 + 5 * col_w + 4 * col_gap
  cx = [margin_x + i * (col_w + col_gap) + col_w / 2 for i in range(5)]
  left_x = [margin_x + i * (col_w + col_gap) for i in range(5)]
  right_x = [x + col_w for x in left_x]

  # Collect which scopes are fused into FW_STREAM on BRISC/NCRISC
  fused_scopes = {sc for sc, _ in prog.dma_streams}

  # Lay out lowered Choreography top-to-bottom across the 5 RISC lanes
  y = 92
  row_h, row_gap = 44, 12
  stmt_box: dict[object, tuple[int, int, float, float]] = {}  # node -> (c0, c1, y_top, y_bot)
  scope_boxes: list[tuple[Scope, int, int, float, float, int]] = []
  stmt_items: list[tuple[object, int, int, float, float]] = []

  def layout(nodes, depth=0):
    nonlocal y
    for n in nodes:
      if isinstance(n, Scope):
        riscs = prog.riscs.get(n, set())
        if not riscs: continue
        c0, c1 = min(col_idx[r] for r in riscs), max(col_idx[r] for r in riscs)
        y0 = y
        y += 28
        layout(n.body, depth + 1)
        y1 = y + 6
        scope_boxes.append((n, c0, c1, y0, y1, depth))
        stmt_box[n] = (c0, c1, y0, y1)
        y = y1 + 12
      else:
        roles = effect(n).riscs
        c0, c1 = min(col_idx[r] for r in roles), max(col_idx[r] for r in roles)
        y0, y1 = y, y + row_h
        stmt_box[n] = (c0, c1, y0, y1)
        stmt_items.append((n, c0, c1, y0, y1))
        y = y1 + row_gap

  layout(prog.lowered.body)
  height = max(240, int(y + 52))

  l1_kib = (prog.l1_end - DATA_BASE) / 1024
  n_sems = len({ch.transport.slot for ch in prog.channels if isinstance(ch.transport, SemTransport)})
  n_ctrs = len({ch.transport.addr for ch in prog.channels if isinstance(ch.transport, CounterTransport)})
  subtitle = f"cores={prog.cores}  ·  L1={l1_kib:.1f} KiB  ·  ctrl={prog.ctrl} B  ·  {n_sems} sem  ·  {n_ctrs} ctr  ·  {len(prog.channels)} channels"

  svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
    '<defs>',
    '<style>',
    '  text { font-family: "DejaVu Sans", "Inter", system-ui, sans-serif; }',
    '  .mono { font-family: "DejaVu Sans Mono", ui-monospace, monospace; }',
    '</style>',
    *(f'<marker id="arr{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
      f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{colors[i]}"/></marker>' for i in range(5)),
    '</defs>',
    f'<rect width="{width}" height="{height}" fill="#f8fafc" rx="10"/>',
    f'<text x="{margin_x}" y="28" font-size="16" font-weight="700" fill="#0f172a">{escape(prog.name)} — Five Streams &amp; Channels</text>',
    f'<text x="{margin_x}" y="46" font-size="11" fill="#475569" class="mono">{escape(subtitle)}</text>',
  ]

  # Vertical swimlane rails + column headers
  for i in range(5):
    svg.append(f'<line x1="{cx[i]}" y1="84" x2="{cx[i]}" y2="{height - 34}" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="4,4"/>')
    svg.append(f'<rect x="{left_x[i]}" y="58" width="{col_w}" height="24" rx="6" fill="{bg_tints[i]}" stroke="{colors[i]}" stroke-width="1.2"/>')
    svg.append(f'<text x="{cx[i]}" y="74" text-anchor="middle" font-size="11" font-weight="700" fill="{colors[i]}">{titles[i]}</text>')

  # Scope frames (outermost first)
  for sc, c0, c1, y0, y1, depth in reversed(scope_boxes):
    pad = max(4, 12 - depth * 3)
    sx, sw = left_x[c0] - pad, (right_x[c1] - left_x[c0]) + 2 * pad
    head = f"for {sc.var.name} in 0..{sc.n}" if sc.is_loop else f"on {sc.cond.render()}"
    if sc in fused_scopes: head += "  [FW_STREAM]"
    stroke = "#64748b" if sc.is_loop else "#0284c7"
    fill = "#f1f5f9" if sc.is_loop else "#f0f9ff"
    svg.append(f'<rect x="{sx}" y="{y0}" width="{sw}" height="{y1 - y0}" rx="8" fill="{fill}" fill-opacity="0.55" stroke="{stroke}" stroke-width="1.2" stroke-dasharray="6,3"/>')
    pill_w = max(92, len(head) * 6.8 + 16)
    svg.append(f'<rect x="{sx + 8}" y="{y0 - 9}" width="{pill_w:.0f}" height="18" rx="9" fill="white" stroke="{stroke}" stroke-width="1"/>')
    svg.append(f'<text x="{sx + 16}" y="{y0 + 3}" font-size="10" font-weight="600" fill="{stroke}" class="mono">{escape(head)}</text>')

  # Statement cards
  for n, c0, c1, y0, y1 in stmt_items:
    bx, bw = left_x[c0] + 4, (right_x[c1] - left_x[c0]) - 8
    col = colors[c0]
    info = _fmt_stmt(n, prog.resolved)
    title = type(n).__name__
    detail = shorten(info, width=max(26, int(bw / 6.3)), placeholder="…")
    places = [prog.bufs[b] for b in n.writes if not b.is_param and b in prog.bufs]
    sub = ""
    if places:
      pb = places[0]
      loc = f"L1 {pb.at:#x}" if pb.l1 else f"Dst {pb.at}"
      sub = f"{pb.buf.dtype.name} {loc}" + (f" ×{pb.depth}" if pb.depth > 1 else "")
    svg.append(f'<rect x="{bx}" y="{y0}" width="{bw}" height="{y1 - y0}" rx="7" fill="white" stroke="{col}" stroke-width="1.4"/>')
    svg.append(f'<rect x="{bx}" y="{y0}" width="5" height="{y1 - y0}" rx="2" fill="{col}"/>')
    svg.append(f'<text x="{bx + 12}" y="{y0 + 16}" font-size="10.5" font-weight="700" fill="{col}">{escape(title)}</text>')
    if sub:
      svg.append(f'<text x="{bx + bw - 8}" y="{y0 + 16}" text-anchor="end" font-size="9.5" fill="#64748b" class="mono">{escape(sub)}</text>')
    svg.append(f'<text x="{bx + 12}" y="{y0 + 33}" font-size="9.5" fill="#1e293b" class="mono">{escape(detail)}</text>')

  # Resolve concrete (producer_node, consumer_node) for every Channel
  bank_pairs: dict[tuple[int, int, int, tuple], tuple[object, object]] = {}
  for s, deps in prog.provenance.reads.items():
    c_risc = effect(s).risc
    for d in deps:
      if isinstance(d.place, int) and d.producer is not None:
        p_risc = effect(d.producer).risc
        if p_risc != c_risc:
          bank_pairs.setdefault((p_risc, c_risc, d.place, prog.path[s]), (d.producer, s))

  grouped: dict[tuple, list[str]] = collections.defaultdict(list)
  for ch in prog.channels:
    if isinstance(ch.transport, (SemTransport, CounterTransport)):
      sc = ch.scope[-1]
      pn, cn = sc.body[ch.at_p], sc.body[ch.at_c]
    elif isinstance(ch.storage, int):
      pair = bank_pairs.get((ch.producer, ch.consumer, ch.storage, ch.scope))
      if not pair: continue
      pn, cn = pair
    else: continue
    if pn not in stmt_box or cn not in stmt_box: continue
    match ch.transport:
      case SemTransport(slot): lbl = f"sem{slot}"
      case CounterTransport(addr): lbl = f"{addr:#x}"
      case BankTransport(): lbl = ch.name
      case _: lbl = ch.name
    if ch.lag: lbl = f"{lbl} (lag {ch.lag})"
    grouped[ch.producer, ch.consumer, pn, cn, ch.lag > 0, ch.kind == "bank"].append(lbl)

  # Draw Channel arrows (scope waits attach at scope entry, scope posts attach at scope exit)
  slot_offset: dict[tuple[object, int], int] = collections.defaultdict(int)
  placed_labels: list[tuple[float, float, float]] = []
  for (p_r, c_r, pn, cn, is_back, is_bank), labels in grouped.items():
    pc, cc = col_idx[p_r], col_idx[c_r]
    _, _, py0, py1 = stmt_box[pn]
    _, _, cy0, cy1 = stmt_box[cn]
    k_p = slot_offset[pn, 1 if cc >= pc else -1]; slot_offset[pn, 1 if cc >= pc else -1] += 1
    k_c = slot_offset[cn, -1 if cc >= pc else 1]; slot_offset[cn, -1 if cc >= pc else 1] += 1
    if isinstance(pn, Scope): py = py1 - 12 - k_p * 10
    else: py = (py0 + py1) / 2 + (-8 if is_back else 6) + (k_p * 7 if not is_back else -k_p * 7)
    if isinstance(cn, Scope): cy = cy0 + 12 + k_c * 10
    else: cy = (cy0 + cy1) / 2 + (8 if is_back else -6) + (k_c * 7 if not is_back else -k_c * 7)
    if cc > pc:
      x1, x2 = right_x[pc] - 4, left_x[cc] + 4
    elif cc < pc:
      x1, x2 = left_x[pc] + 4, right_x[cc] - 4
    else:
      x1 = x2 = right_x[pc] - 4
    col = colors[pc]
    dash = ' stroke-dasharray="2,3"' if is_bank else (' stroke-dasharray="5,3"' if is_back else '')
    if cc == pc:
      mx = x1 + 34
      d_path = f"M {x1:.1f} {py:.1f} C {mx:.1f} {py:.1f}, {mx:.1f} {cy:.1f}, {x2:.1f} {cy:.1f}"
      lx, ly = mx + 6, (py + cy) / 2
    else:
      mid_x = (x1 + x2) / 2 + (12 if is_back else -12)
      d_path = f"M {x1:.1f} {py:.1f} C {mid_x:.1f} {py:.1f}, {mid_x:.1f} {cy:.1f}, {x2:.1f} {cy:.1f}"
      lx = (x1 + x2) / 2
      ly = py + (cy - py) * (0.28 if is_back else 0.72)
    text = ", ".join(dict.fromkeys(labels))
    tw = len(text) * 5.6 + 10
    # Nudge vertically if another label pill sits nearby in the same gap
    while any(abs(lx - ox) < (tw + ow) / 2 + 4 and abs(ly - oy) < 17 for ox, oy, ow in placed_labels):
      ly += 18 if not is_back else -18
    placed_labels.append((lx, ly, tw))
    svg.append(f'<path d="{d_path}" fill="none" stroke="{col}" stroke-width="1.5"{dash} marker-end="url(#arr{pc})"/>')
    svg.append(f'<rect x="{lx - tw/2:.1f}" y="{ly - 8:.1f}" width="{tw:.1f}" height="15" rx="4" fill="white" fill-opacity="0.94" stroke="{col}" stroke-width="0.75"/>')
    svg.append(f'<text x="{lx:.1f}" y="{ly + 2.5:.1f}" text-anchor="middle" font-size="9" font-weight="600" fill="{col}" class="mono">{escape(text)}</text>')

  # Footer legend
  ly = height - 14
  svg.append(f'<text x="{margin_x}" y="{ly}" font-size="10" fill="#64748b">Channels:  ─── forward handoff (counter / semaphore)    ··· hardware SrcA/B valid    - - - lagged credit / backpressure</text>')
  svg.append('</svg>')
  return "\n".join(svg)

def record_kernel(prog, e, asms):
  from tinybh.hw import cfg, tensix as tt
  from tinybh.kernel.asm import SP, T1, T2
  from tinybh.kernel.ir import RISC_NAMES, Scope, _fmt_stmt, render_kernel
  from tinybh.kernel.place import _scope_tag
  from tinybh.kernel.streams import render_streams
  from tinybh.kernel.sync import CounterTransport, SemTransport
  from tinybh.spec.lift import audit_kernel
  _ensure_hook()
  bufs = tuple(VizBuf(b.name or f"b{b.id}", b.origin, "L1" if p.l1 else "Dst", b.dtype.name, b.shape, p.depth, p.at,
                      p.size, p.core_mask, _scope_tag(p), b.layout.name if p.l1 else "", b.value_range)
               for b,p in e.bufs.items() if not p.is_param)
  active = 0
  for path in set(e.path.values()):
    mask = (1 << e.cores) - 1
    for node in path[1:]:
      mask &= core_mask_upper(node.cond if node.is_guard else sym(node.n) > 0, e.cores)
    active |= mask
  limits = (e.l1_limit,) * e.cores if isinstance(e.l1_limit,int) else e.l1_limit[:e.cores]
  ins = [i for code in asms.values() for i in code]
  ops = collections.Counter(tt.outline(w) >> 24 for i in ins for w in i.words)
  spills = {RISC_NAMES[t]:sum(i.rs1 == SP and (i.rd or i.rs2) in (T1,T2) and i.op in ("lw","sw") for i in code)
            for t,code in asms.items()}
  sems = len({ch.transport.slot for ch in e.channels if isinstance(ch.transport, SemTransport)})
  ctrs = len({ch.transport.addr for ch in e.channels if isinstance(ch.transport, CounterTransport)})
  stats = dict(sems=sems, counters=ctrs, demoted=e.demoted, spills=spills,
               MOP=ops[tt.TensixOp.MOP], REPLAY=ops[tt.TensixOp.REPLAY], FW_STREAM=sum(i.op == "call" and i.imm == cfg.FW_STREAM for i in ins))
  traced_ir = render_kernel(e.kernel)
  def _render_nodes(nodes, ind=0):
    lines = []
    for n in nodes:
      pad = "  " * ind
      if isinstance(n, Scope):
        head = f"for {n.var.name} in 0..{n.n}:" if n.is_loop else f"on {n.cond.render()}:"
        lines.append(pad + head)
        lines.extend(_render_nodes(n.body, ind + 1))
      else: lines.append(pad + _fmt_stmt(n, e.resolved))
    return lines
  lowered_ir = "\n".join(_render_nodes(e.lowered.body))
  streams_ir = render_streams(e)
  prec = audit_kernel(e.kernel, nodes=e.lowered.body, resolved=e.resolved)
  prec_lines = [f"error budget: {prec.err_units} / 2^24 (~{prec.rel_bound:.2e})"] + [f"  WARN [{w.kind}] {w.op}: {w.detail}" for w in prec.warnings]
  stages = (
    VizStage("1_choreography", traced_ir),
    VizStage("2_lowered", lowered_ir),
    VizStage("3_streams", streams_ir),
    VizStage("4_precision", "\n".join(prec_lines)),
  )
  _KERNELS[prog.pid] = VizKernel(prog.pid, e.name, e.cores, e.l1_end, prog.ctrl, prog.image, traced_ir,
                                 bufs, tuple(e.warnings), active, tuple(limits), stats, stages, render_swimlane_svg(e))

def record_event(device:str, kind:str, name:str, pid:int, cores:int, elapsed_us:float,
                 pmc_names:tuple[str, ...]=(), pmc_rows:bytes=b""):
  if not VIZ: return
  _ensure_hook()
  _EVENTS.append(VizEvent(len(_EVENTS), device, kind, name, pid, cores, elapsed_us, pmc_names, pmc_rows))

def reset():
  global _LEVEL
  _KERNELS.clear()
  _EVENTS.clear()
  _MARKERS.clear()
  _GRAPHS.clear()
  _LEVEL = 0

@lru_cache(maxsize=256)
def _worker_mask(active, n): return np.fromiter((active >> i & 1 for i in range(n)), dtype=bool)

def _pmc_metrics(ev:VizEvent, vk:VizKernel|None=None) -> dict:
  if not ev.pmc_rows: return {}
  cols = {name:i for i,name in enumerate(ev.pmc_names)}
  rows = np.frombuffer(ev.pmc_rows, dtype="<u4").reshape(-1, pmc.row_bytes(ev.pmc_names)//4)
  clock = rows[:,cols[pmc.clock_column(cols)]]
  # Firmware zeros the final word on failed selector readback.
  ids = np.flatnonzero(_worker_mask(vk.active if vk else -1,len(rows)) & (clock != 0) & (rows[:,-1] != 0))
  if not ids.size: return {}
  ticks = clock[ids].tolist()
  low, high = min(ticks), max(ticks)
  out = dict(cyc_min=low, cyc_med=int(statistics.median(ticks)), cyc_max=high,
             skew=round(high / low, 2), cycles=dict(zip(ids.tolist(),ticks)))
  totals = rows[ids].sum(axis=0, dtype=np.uint64).tolist()
  for raw,short in pmc.SHORT.items():
    if raw in cols and (ref := pmc.reference(raw)) in cols and (denom := totals[cols[ref]]):
      out[short] = round(100 * totals[cols[raw]] / denom, 1)
  return out

def _load_trace(path, interval=None, exec_only=False):
  with open(path, "rb") as f: data = pickle.load(f)
  events = data["events"]
  data["offline"] = not events and not interval
  if interval:
    marks = iter(data.get("markers", ()))
    try: a,b = [next(i for name,i in marks if name == key) for key in interval]
    except StopIteration: raise ValueError(f"interval {interval} missing, markers {data.get('markers', [])}") from None
    events = events[a:b]
  data["events"] = [e for e in events if not exec_only or e.kind == "exec"]
  return data

def _group_rows(data, merge=False, target=None, counters=True):
  kernels = data["kernels"]
  groups = collections.defaultdict(list)
  for e in data["events"]: groups[e.kind, e.name, None if merge else e.pid].append(e)
  if data.get("offline"):
    for vk in kernels.values(): groups["exec",vk.name,None if merge else vk.pid].append(vk)
  rows = []
  for (kind,name,_),group in groups.items():
    events = [] if data.get("offline") else group
    pids = {e.pid for e in group}
    vk = max((kernels[i] for i in pids if i in kernels), key=lambda k:len(k.image), default=None)
    times = [e.elapsed_us for e in events]
    rows.append(dict(kind=kind, pid=vk.pid if vk else group[0].pid, variants=len(pids), name=name, runs=len(events),
                     cores=vk.cores if vk else group[0].cores, active=vk.active.bit_count() if vk and vk.active >= 0 else group[0].cores,
                     min_us=min(times, default=None), max_us=max(times, default=None), avg_us=sum(times)/len(times) if times else None,
                     tot_us=sum(times) if times else None, pmc={}, cycles={},
                     binary=len(vk.image) if vk else 0, l1_kib=round((vk.l1_end-DATA_BASE)/1024, 1) if vk else 0,
                     warns=len(vk.warnings) if vk else 0, stats=vk.stats if vk else None, vk=vk, events=events))
  rows.sort(key=lambda r:-(r["tot_us"] or 0))
  if target:
    rows = rows[int(target):int(target)+1] if target.isdecimal() else [r for r in rows if target.lower() in r["name"].lower()]
  if counters:
    for row in rows:
      samples, metrics = [], row["pmc"]
      for e in row["events"]:
        if m := _pmc_metrics(e,kernels.get(e.pid)):
          if not row["vk"] or e.pid == row["pid"]: row["cycles"] = m["cycles"]
          samples.append(m)
      if not samples: continue
      for k in pmc.SHORT.values():
        if vals := [m[k] for m in samples if k in m]: metrics[k] = round(statistics.mean(vals), 1)
      for k,fn in (("cyc_min",min), ("cyc_max",max), ("cyc_med",statistics.median), ("skew",max)):
        metrics[k] = fn(m[k] for m in samples)
  return rows

def _time(us): return "-" if us is None else f"{us:.1f}us" if us < 1000 else f"{us/1000:.2f}ms"

def render_overview(rows):
  if not rows: return "VIZ trace is empty"
  tot = sum(r["tot_us"] or 0 for r in rows) or 1
  cols = [k for k in (*pmc.SHORT.values(),"skew") if any(k in r["pmc"] for r in rows)]
  width = max(6, min(32, max(len(r["name"]) for r in rows)))
  out = [f" #  {'kernel':{width}}    pid runs   c      avg      tot     %    L1  bytes  spill W" +
         "".join(f" {k:>6}" for k in cols)]
  for i,r in enumerate(rows):
    tag = f"{r['pid'] & 0xfffff:05x}" if r["variants"] == 1 else f"x{r['variants']}"
    code = f"{r['binary']:6}{'!' if r['binary'] > PROG_MAX_BYTES else ' '}"
    spill = sum((r["stats"] or {}).get("spills",{}).values())
    pct = f"{100*r['tot_us']/tot:5.1f}" if r["runs"] else "    -"
    out.append(f"{i:2}  {r['name'][:width]:{width}}  {tag:>5} {r['runs']:4} {r['active']:3} {_time(r['avg_us']):>8} {_time(r['tot_us']):>8} "
               f"{pct} {r['l1_kib']:4.0f}K {code} {spill:4} {r['warns']}" +
               "".join(f" {r['pmc'].get(k, '-'):>6}" for k in cols))
  if not rows[0]["runs"]: out.insert(0, "Offline build · no timing samples")
  if "waitA" in cols or "waitB" in cols: out.append("waitA/B count explicit source-valid waits. mathQ counts available math instructions (cycles %).")
  if any(r["variants"] > 1 for r in rows): out.append("Variant groups show code and memory for the largest binary.")
  return "\n".join(out)

def render_detail(row, *, show_ir=True, show_mem=True, asm_filter=None, show_workers=False, grid=False,
                  show_stages=False, diff_stage=False, show_streams=False):
  v, m, cycles = row["vk"], row["pmc"], row["cycles"]
  out = [f"{row['name']}  offline build"] if not row["runs"] else [f"{row['name']}  {row['runs']} runs  avg {_time(row['avg_us'])}  range {_time(row['min_us'])}..{_time(row['max_us'])}"]
  if v:
    if row["variants"] > 1: out.append(f"{row['variants']} variants, showing the largest binary")
    out.append(f"{row['active']}/{v.cores} workers  binary {len(v.image)} B  ctrl {v.ctrl} B  L1 peak {row['l1_kib']} KiB")
    if v.stats:
      out.append("  ".join(f"{k}={n}" for k,n in v.stats.items() if k != "spills"))
      out.append("spill accesses  " + "  ".join(f"{k}={n}" for k,n in v.stats["spills"].items()))
    out.extend(v.warnings)
  if m:
    out.append("  ".join(f"{k}={m[k]}%" for k in pmc.SHORT.values() if k in m))
    out.append(f"cycles  min {m['cyc_min']:,}  median {m['cyc_med']:,}  max {m['cyc_max']:,}  skew {m['skew']}x")
    if grid:
      out.append("Last sample in cycles (y down, x across, . idle or unavailable)")
      for y in range(GRID_ROWS):
        out.append("".join(f"{cycles.get(x * GRID_ROWS + y, '.'):>8}" for x in range(Grid().cols)))
    elif cycles:
      order = sorted(cycles, key=cycles.get, reverse=True)
      if show_workers:
        for i in order: out.append(f"  w{i:3} ({i//GRID_ROWS:2},{i%GRID_ROWS})  {cycles[i]:9,d} cycles")
      else: out.append(f"last sample  slowest w{order[0]}  fastest w{order[-1]}")
  if v and show_mem:
    out.append("\n[L1 & Dst]")
    limits = collections.defaultdict(int)
    for i,end in enumerate(v.limits): limits[end] |= 1 << i
    for end,mask in limits.items(): out.append(f"  L1 limit {end:#08x} on {fmt_core_mask(mask,v.cores)}")
    for b in sorted(v.bufs, key=lambda x:(x.space, x.at)):
      pos = f"L1 {b.at:#08x}..{b.at+b.size:#08x}" if b.space == "L1" else f"Dst row {b.at}"
      tag = f"{b.name} ({b.origin})" if b.origin else b.name
      extra = f" value_range={b.value_range}" if b.value_range else ""
      out.append(f"  {pos:21} {tag:20} {b.dtype}{b.shape} {b.layout}{extra} d={b.depth} [{fmt_core_mask(b.core_mask,v.cores)}, {b.scope}]")
  if v and show_ir: out.extend(("\n[Choreography]",v.ir))
  if v and show_streams and v.stages:
    st = next((s for s in v.stages if s.name.endswith("streams")), None)
    if st: out.extend(("\n[Streams & Channels]", st.text))
  if v and show_stages and v.stages:
    for i, st in enumerate(v.stages):
      out.append(f"\n[Stage {st.name}]")
      if diff_stage and i == 1:
        out.extend(difflib.unified_diff(v.stages[0].text.splitlines(), st.text.splitlines(),
                                        fromfile=v.stages[0].name, tofile=st.name, lineterm=""))
      else: out.append(st.text)
  if v and asm_filter is not None:
    for tab in disassemble(v.image):
      if asm_filter.lower() in tab["name"].lower(): out.extend((f"\n[{tab['name']}]",tab["src"]))
  return "\n".join(out)

def render_graph(graphs):
  out = []
  for i,graph in enumerate(graphs):
    out.append(f"Graph {i}   first..last (inclusive)   storage   bytes   type   producer")
    seen = set()
    for t in sorted(graph, key=lambda x:x["first"]):
      space = "L1" if t["mask"] else "DRAM"
      key = t["card"],space,t["addr"]
      addr = f"{t['addr']:#x}" if t["addr"] else "unassigned"
      reuse = " shared" if t["addr"] and key in seen else ""
      mask = f" on {fmt_core_mask(t['mask'],Grid().workers)}" if t["mask"] else ""
      out.append(f"  {t['first']:4}..{t['last']:<4} {t['card']} {space} {addr:>12} {t['size']:8} {t['dtype']} {t['name']}{mask}{reuse}")
      seen.add(key)
  return "\n".join(out) or "No graph temporaries recorded"

def compare(old,new):
  a,b = ({(r["kind"],r["name"]): r for r in _group_rows(d,True,counters=False)} for d in (old,new))
  out = ["operation                         old avg   new avg   change   old B   new B"]
  for k in sorted(a.keys() | b.keys()):
    x,y = (d.get(k,{}) for d in (a,b))
    delta = f"{y['avg_us']/x['avg_us']-1:+.1%}" if x.get("avg_us") and y.get("avg_us") else "-"
    out.append(f"{k[1]:32} {_time(x.get('avg_us',0)):>8}  {_time(y.get('avg_us',0)):>8}  {delta:>7}  {x.get('binary','-'):>6}  {y.get('binary','-'):>6}")
  return "\n".join(out)

def main(argv=None):
  p = argparse.ArgumentParser(description="Inspect a trusted Blackhole VIZ trace")
  p.add_argument("target", nargs="?", help="kernel index or name substring")
  p.add_argument("-f","--file", default=viz_path())
  p.add_argument("--asm", nargs="?", const="", metavar="RISC")
  p.add_argument("--svg", nargs="?", const="", metavar="PATH", help="write 5-swimlane SVG diagram(s) to PATH or /tmp/<name>.svg")
  p.add_argument("--interval", nargs=2, metavar=("START","END"), help="select events between profile markers")
  p.add_argument("--compare", nargs=2, metavar=("OLD","NEW"), help="compare average times and binary sizes by name")
  for flag in ("ir","streams","mem","workers","grid","graph","exec-only","merge","json","stages","diff"): p.add_argument("--"+flag,action="store_true")
  args = p.parse_args(argv)
  def load(path): return _load_trace(path,args.interval,args.exec_only)
  try:
    if args.compare: return print(compare(*map(load,args.compare)))
    data = load(args.file)
  except (OSError,ValueError) as err: p.error(str(err))
  if args.graph: return print(render_graph(data.get("graphs",[])))
  rows = _group_rows(data,args.merge,args.target)
  if args.target and not rows: p.error(f"no kernel matching {args.target!r}")
  if args.json:
    return print(json.dumps([{k:v for k,v in r.items() if k not in ("vk","events")} |
                             ({"warnings":r["vk"].warnings,"ir":r["vk"].ir} if r["vk"] else {}) for r in rows], indent=2))
  if args.svg is not None:
    if not rows: p.error("no matching kernels to draw")
    base = Path(args.svg) if args.svg else Path("/tmp")
    for row in rows:
      vk = row["vk"]
      if not vk or not vk.svg: continue
      dest = base if (len(rows) == 1 and args.svg and base.suffix == ".svg") else (base / f"{vk.name}.svg")
      dest.parent.mkdir(parents=True, exist_ok=True)
      dest.write_text(vk.svg)
      print(dest)
    return
  if not args.target: return print(render_overview(rows))
  default = not (args.ir or args.streams or args.mem or args.workers or args.grid or args.stages or args.diff or args.asm is not None)
  for row in rows:
    print(render_detail(row,show_ir=args.ir or default,show_mem=args.mem or default,asm_filter=args.asm,show_workers=args.workers,
                        grid=args.grid,show_stages=args.stages or args.diff,diff_stage=args.diff,show_streams=args.streams or default))

if __name__ == "__main__": main()
