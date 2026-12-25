"""Trace Blackhole kernels at VIZ=1, add per-worker counters at VIZ=2. Inspect with python3 -m tinybh.tools.viz."""
from __future__ import annotations
import argparse, atexit, collections, difflib, json, os, pickle, statistics, sys
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
import numpy as np
from tinybh.arch import GRID_ROWS
from tinybh.helpers import VIZ
from tinybh.runtime.abi import DATA_BASE, PROG_MAX_BYTES
from tinybh.runtime.grid import Grid, detect_grid
from tinybh.tools import pmc
from tinybh.tools.disasm import disassemble

def _fmt_mask(mask:int, cores:int) -> str:
  return Grid(cols=max(1, (cores + GRID_ROWS - 1) // GRID_ROWS), rows=GRID_ROWS, reserved=0).fmt_mask(mask)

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

  def diff(self, prev):
    return "\n".join(difflib.unified_diff(prev.text.splitlines(),self.text.splitlines(),prev.name,self.name,lineterm="")) or "  (unchanged)"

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
  explanation: str = ""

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
        f"(inspect: python3 -m tinybh.tools.viz)", file=sys.stderr)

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
  """Align the streams by choreography order. Only arrows and barriers synchronize lanes."""
  from html import escape
  from tinybh.kernel.ir import BRISC, MATH, NCRISC, PACK, UNPACK, Copy, Elw, Mvmul, Pack, Scope, Unpack, _fmt_stmt
  from tinybh.kernel.streams import NAMES
  from tinybh.kernel.sync import BankTransport, SemTransport

  roles = BRISC, UNPACK, MATH, PACK, NCRISC
  colors = "#087766", "#215fae", "#6c3bba", "#b64c12", "#b22255"
  # Leave an outside gutter for a DMA lane waiting on its own prior transfer.
  width = 1640 if any(ch.p == ch.c for ch in prog.channels) else 1496
  pitch, card = 308, 214
  center = [width//2 + (i-2)*pitch for i in range(5)]
  boxes, frames, ops = {}, [], []
  y = 128
  def layout(body, depth=0):
    nonlocal y
    for n in body:
      lanes = [i for i,t in enumerate(roles) if t in prog.riscs[n]]
      if not lanes: continue
      top = y
      if isinstance(n,Scope):
        frames.append((n,depth))
        y += 36
        layout(n.body, depth+1)
        y += 10
      else:
        ops.append(n)
        y += 48
      boxes[n] = lanes[0], lanes[-1], top, y
      y += 16
  layout(prog.lowered.body)
  height = y+30
  svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
         '<style>text{font-family:DejaVu Sans Mono,monospace}.bold{font-family:DejaVu Sans,sans-serif;font-weight:700}</style>',
         f'<rect width="{width}" height="{height}" fill="#f8fafc"/>']
  def text(x,y,label,color="#35465e",size=12,anchor="start",bold=False):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" '
               f'class="{"bold" if bold else "mono"}">{escape(label)}</text>')
  def rect(x,y,w,h,color,fill="white",extra=""):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" stroke="{color}" fill="{fill}" {extra}/>')
  def clip(s,n): return s if len(s)<=n else s[:n-1]+"…"
  def title(s): svg.append(f'<g><title>{escape(s)}</title>')
  text(25,32,prog.name,"#13283f",21,bold=True)
  text(25,54,f"{prog.cores} core{'s' if prog.cores!=1 else ''}   ·   {(prog.l1_end-DATA_BASE)/1024:.1f} KiB L1   ·   {prog.ctrl} B control   ·   {len(prog.channels)} channels")
  text(width-25,32,"──▶ handoff     ···▶ bank valid     - -▶ credit (+lag)",anchor="end")
  text(width-25,54,"Read down each lane independently. Loop boundaries do not synchronize workers.",anchor="end")
  for i,t in enumerate(roles):
    x, color = center[i], colors[i]
    svg.append(f'<marker id="arr{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
               f'<path d="M0 1 L10 5 L0 9 Z" fill="{color}"/></marker>')
    svg.append(f'<path d="M{x} 98 V{height-34}" stroke="#bac7d6" stroke-dasharray="4 4"/>')
    rect(x-card//2,72,card,30,color,color)
    text(x,92,NAMES[t].upper(),"white",14,"middle",True)
    if not prog.streams[t].body: text(x,119,"idle","#687b93",11,"middle")

  for sc,depth in frames:
    a,b,top,bot = boxes[sc]
    pad = max(5,16-3*depth)
    x,w = center[a]-card//2-pad, center[b]-center[a]+card+2*pad
    color = "#677b92" if sc.is_loop else "#036890"
    rect(x,top,w,bot-top,color,"#e8eef6" if sc.is_loop else "#dcf4fd",'fill-opacity=".45" stroke-dasharray="6 4"')
    fw = [NAMES[t] for t in roles if (sc,t) in prog.dma_streams]
    head = sc.render() + ("    FW_STREAM · "+", ".join(fw) if fw else "")
    title(head)
    text(x+12,top+21,clip(head,(w-24)//8),color,13)
    svg.append('</g>')

  # A wait on a scope runs before entry. A post runs after its last iteration.
  edges = collections.defaultdict(list)
  for ch in prog.channels:
    edges[roles.index(ch.p),roles.index(ch.c),*ch.nodes,ch.lag,ch.kind=="bank"].append(ch)
  labels, occupied = [], []
  for (a,b,src,dst,lag,bank),chs in edges.items():
    def label(ch):
      match ch.transport:
        case SemTransport(slot): return f"sem{slot}"
        case BankTransport(): return ch.name
        case ctr: return f"{ctr.addr:#x}"
    names = list(dict.fromkeys(map(label,chs)))
    if lag: names = [f"{name} +{lag}" for name in names]
    tip = "\n".join(ch.fmt() for ch in chs)
    _,_,y0,y1 = boxes[src]
    _,_,z0,z1 = boxes[dst]
    yp = y1-9 if isinstance(src,Scope) else y0+(35 if lag else 14)
    yc = z0+29 if isinstance(dst,Scope) else z0+(35 if bank and names==["SrcA"] else 14 if bank or lag else 35)
    side = 1 if b>a or a==b==4 else -1
    x1,x2 = center[a]+side*card//2, center[b]-side*card//2 if a!=b else center[b]+side*card//2
    mid = (x1+x2)//2 + (13 if lag else -13) if a!=b else x1+side*64
    dash = "2 4" if bank else "6 4" if lag else "none"
    title(tip)
    svg.append(f'<path id="edge{len(labels)}" d="M{x1} {yp} C{mid} {yp} {mid} {yc} {x2} {yc}" stroke="{colors[a]}" fill="none" '
               f'stroke-width="2" stroke-dasharray="{dash}" marker-end="url(#arr{a})"/></g>')
    # Labels stay in the gutter even for long-range dependencies.
    lx = x1+side*(pitch-card)//2
    ly = (yp+yc)//2 if bank or a==b else round(yp+(yc-yp)*(.31 if lag else .39))
    if abs(b-a)>1: ly = yp
    h = 14*len(names)+6
    while any(ox==lx and abs(oy-ly)<(oh+h)//2+3 for ox,oy,oh in occupied): ly += 16
    occupied.append((lx,ly,h))
    labels.append((lx,ly,h,names,colors[a],tip))

  for n in ops:
    a,b,top,bot = boxes[n]
    x,w,color = center[a]-card//2,center[b]-center[a]+card,colors[a]
    info = _fmt_stmt(n,prog.resolved)
    title(info)
    rect(x,top,w,bot-top,color)
    name = type(n).__name__
    if isinstance(n,Copy) and n.dma: name = "Load" if n.src.buf.dram else "Store"
    text(x+11,top+19,name,color,13,bold=True)
    if p := next((prog.bufs[v] for v in n.writes if not v.is_param and v in prog.bufs),None):
      place = f"L1 {p.at:#x}" if p.l1 else f"Dst {p.at}"
      text(x+w-10,top+18,f"{p.buf.dtype.name} {place}"+(f" ×{p.depth}" if p.depth>1 else ""),"#516580",11,"end")
    if isinstance(n,Copy):
      detail = f"{n.src.buf.tag} → {n.dst.buf.tag}" + (f" · {type(n.route).__name__}" if n.route else "")
    elif isinstance(n,Unpack):
      dest = n.dst.buf.tag if n.dst is not None else ("SrcB" if n.unit else "SrcA")
      detail = f"{n.src.buf.tag} → {dest}" + (" · transpose" if n.transpose else "")
    elif isinstance(n,Pack): detail = f"{n.src.buf.tag} → {n.dst.buf.tag}" + (" · add" if n.l1_acc is not False else "")
    elif isinstance(n,(Elw,Mvmul)): detail = info.split(" [")[0]+f" · {n.phases} phases"
    else: detail = info
    text(x+11,top+38,clip(detail,(w-22)//7),size=11)
    svg.append('</g>')
  for i,(x,y,h,names,color,tip) in enumerate(labels):
    svg.append(f'<g data-edge="edge{i}"><title>{escape(tip)}</title>')
    rect(x-37,y-h//2,74,h,color)
    for j,name in enumerate(names): text(x,y-h//2+14+j*14,name,color,11,"middle")
    svg.append('</g>')
  inits = [f"sem{i} = {n}" + ("" if cond == sym(True) else f" on {cond}") for t in prog.streams for i,n,cond in t.sem_inits]
  text(25,height-12,clip("Initial credits   "+(", ".join(inits) or "none"),190))
  return "\n".join((*svg,"</svg>"))

def record_kernel(prog, e, asms):
  from tinybh.autogen import cfg, tensix as tt
  from tinybh.kernel.asm import SP, T1, T2
  from tinybh.kernel.explain import render_explanation, stats as hardware_stats
  from tinybh.kernel.ir import RISC_NAMES, render_kernel
  from tinybh.kernel.place import _scope_tag
  from tinybh.kernel.streams import render_streams
  from tinybh.kernel.sync import CounterTransport, SemTransport
  _ensure_hook()
  bufs = tuple(VizBuf(b.tag, b.origin, "L1" if p.l1 else "Dst", b.dtype.name, b.shape, p.depth, p.at,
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
  stats = dict(**hardware_stats(e), sems=sems, counters=ctrs, demoted=e.demoted, spills=spills,
               MOP=ops[tt.TensixOp.MOP], REPLAY=ops[tt.TensixOp.REPLAY], FW_STREAM=sum(i.op == "call" and i.imm == cfg.FW_STREAM for i in ins))
  snapshots = e.stages or {"choreography":e.kernel.body}
  stages = [VizStage(name,render_kernel(e.kernel,body)) for name,body in snapshots.items()]
  stages.append(VizStage("lowered",render_kernel(e.kernel,e.lowered.body,e.resolved)))
  stages.append(VizStage("streams",render_streams(e)))
  stages = tuple(VizStage(f"{i}_{st.name}",st.text) for i,st in enumerate(stages,1))
  traced_ir = stages[0].text
  _KERNELS[prog.pid] = VizKernel(prog.pid, e.name, e.cores, e.l1_end, prog.ctrl, prog.image, traced_ir,
                                 bufs, tuple(e.warnings), active, tuple(limits), stats, stages, render_swimlane_svg(e), render_explanation(e))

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
      ncols = max((i // GRID_ROWS for i in cycles), default=detect_grid().cols - 1) + 1
      for y in range(GRID_ROWS):
        out.append("".join(f"{cycles.get(x * GRID_ROWS + y, '.'):>8}" for x in range(ncols)))
    elif cycles:
      order = sorted(cycles, key=cycles.get, reverse=True)
      if show_workers:
        for i in order: out.append(f"  w{i:3} ({i//GRID_ROWS:2},{i%GRID_ROWS})  {cycles[i]:9,d} cycles")
      else: out.append(f"last sample  slowest w{order[0]}  fastest w{order[-1]}")
  if v and show_mem:
    out.append("\n[L1 & Dst]")
    limits = collections.defaultdict(int)
    for i,end in enumerate(v.limits): limits[end] |= 1 << i
    for end,mask in limits.items(): out.append(f"  L1 limit {end:#08x} on {_fmt_mask(mask,v.cores)}")
    for b in sorted(v.bufs, key=lambda x:(x.space, x.at)):
      pos = f"L1 {b.at:#08x}..{b.at+b.size:#08x}" if b.space == "L1" else f"Dst row {b.at}"
      tag = f"{b.name} ({b.origin})" if b.origin else b.name
      extra = f" value_range={b.value_range}" if b.value_range else ""
      out.append(f"  {pos:21} {tag:20} {b.dtype}{b.shape} {b.layout}{extra} d={b.depth} [{_fmt_mask(b.core_mask,v.cores)}, {b.scope}]")
  if v and show_ir:
    if v.explanation: out.extend(("\n[Hardware]",v.explanation))
    out.extend(("\n[Choreography]",v.ir))
  if v and show_streams and v.stages:
    st = next((s for s in v.stages if s.name.endswith("streams")), None)
    if st: out.extend(("\n[Streams & Channels]", st.text))
  if v and show_stages and v.stages:
    for i, st in enumerate(v.stages):
      out.append(f"\n[Stage {st.name}]")
      if diff_stage and i and not st.name.endswith("streams"):
        out.append(st.diff(v.stages[i-1]))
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
      mask = f" on {detect_grid().fmt_mask(t['mask'])}" if t["mask"] else ""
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

def render_html(rows):
  """One portable inspector for the selected kernels. Only mount the active view."""
  kernels = []
  for row in rows:
    if not (v := row["vk"]): continue
    stages = [s for s in v.stages if not s.name.endswith("streams")]
    views = {"Schedule":v.svg, "Hardware":v.explanation, "Streams":next((s.text for s in v.stages if s.name.endswith("streams")),""),
             "Placement":render_detail(row,show_ir=False)}
    views.update((tab["name"],tab["src"]) for tab in disassemble(v.image))
    passes = {}
    for i,s in enumerate(stages):
      passes[s.name.replace("_"," ")] = [s.text,s.diff(stages[i-1]) if i else s.text]
    kernels.append([f"{v.name}  ·  {v.pid & 0xffffffff:08x}  ·  {len(v.image):,} B",views,passes])
  return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>tinybh · Kernel inspector</title><style>
*{box-sizing:border-box}body{margin:0;background:#f8fafc;color:#13283f;font:14px system-ui}
header,nav{display:flex;align-items:center;flex-wrap:wrap;gap:8px;padding:12px 2%}
header{background:#13283f;color:white;position:sticky;top:0;z-index:1}strong{font-size:18px;margin-right:14px}
button,select{font:inherit;border:1px solid #bbcbd9;background:white;color:#17324d;padding:6px 10px;border-radius:6px;cursor:pointer;max-width:100%}
button[aria-pressed=true]{background:#087766;border-color:#087766;color:white}nav{border-bottom:1px solid #ccd8e4}
main{overflow:auto}svg{display:block;width:100%;min-width:1100px;height:auto}pre{padding:0 2%;font:13px/1.6 monospace}
.add{color:#07664c;background:#def8e8}.del{color:#a21b3a;background:#ffe6e9}label{margin-left:auto}select{font-family:monospace}
</style><header><strong>tinybh</strong><select id="kernel" aria-label="Kernel variant"></select>
<button data-view="Schedule">Schedule</button><button data-view="Passes">Passes</button><button data-view="Streams">Streams</button>
<button data-view="Placement">Placement</button><button data-view="Hardware">Hardware</button><button data-view="Assembly">Assembly</button>
</header><nav></nav><main></main><script>
const kernels=DATA, select=document.querySelector("select"), nav=document.querySelector("nav"), main=document.querySelector("main");
kernels.forEach(([name],i)=>select.add(new Option(name,i)));
let view="Schedule", step=0, asm=0, diff=true;
function draw(){
  const [,views,passes]=kernels[select.selectedIndex], isPass=view==="Passes", isAsm=view==="Assembly";
  const keys=isPass?Object.keys(passes):isAsm?Object.keys(views).slice(4):[];
  nav.replaceChildren(); main.replaceChildren(); nav.style.display=keys.length?"flex":"none";
  const index=Math.min(isPass?step:asm,keys.length-1);
  keys.forEach((key,i)=>{
    const b=document.createElement("button"); b.textContent=key; b.ariaPressed=i===index;
    b.onclick=()=>{if(isPass)step=i;else asm=i;draw()}; nav.append(b);
  });
  if(isPass){
    const label=document.createElement("label"), toggle=document.createElement("input");
    toggle.type="checkbox";toggle.checked=diff;toggle.onchange=()=>{diff=toggle.checked;draw()};
    label.append(toggle," Changes only");nav.append(label);
  }
  document.querySelectorAll("header button").forEach(b=>b.ariaPressed=b.dataset.view===view);
  const val=isPass?passes[keys[index]]?.[+diff]:views[isAsm?keys[index]:view];
  if(view==="Schedule" && val){
    main.innerHTML=val;
    for(const label of main.querySelectorAll("[data-edge]")){
      const edge=document.getElementById(label.dataset.edge);
      label.onmouseenter=()=>edge.style.strokeWidth=5;
      label.onmouseleave=()=>edge.style.strokeWidth="";
    }
  }
  else{
    const pre=document.createElement("pre"); main.append(pre);
    for(const line of (val||"Not recorded in this trace").split("\\n")){
      const span=document.createElement("span");span.textContent=line+"\\n";
      if(isPass && diff)span.className=({"+":"add","-":"del"})[line[0]]||"";
      pre.append(span);
    }
  }
  window.scrollTo(0,0);main.scrollLeft=0;
}
select.onchange=draw;
document.querySelectorAll("header button").forEach(b=>b.onclick=()=>{view=b.dataset.view;draw()});
draw();
</script></html>""".replace("DATA",json.dumps(kernels).replace("<","\\u003c"),1)

def main(argv=None):
  p = argparse.ArgumentParser(description="Inspect a trusted Blackhole VIZ trace")
  p.add_argument("target", nargs="?", help="kernel index or name substring")
  p.add_argument("-f","--file", default=viz_path())
  p.add_argument("--asm", nargs="?", const="", metavar="RISC")
  p.add_argument("--html", nargs="?", const="/tmp/tinybh.html", metavar="PATH", help="write a standalone kernel inspector")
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
                             ({"warnings":r["vk"].warnings,"ir":r["vk"].ir,"hardware":r["vk"].explanation} if r["vk"] else {}) for r in rows], indent=2))
  if args.html:
    if not any(r["vk"] for r in rows): p.error("no matching kernels to inspect")
    dest = Path(args.html)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_html(rows))
    return print(dest)
  if args.svg is not None:
    if not rows: p.error("no matching kernels to draw")
    base = Path(args.svg) if args.svg else Path("/tmp")
    names = collections.Counter(r["vk"].name for r in rows if r["vk"])
    for row in rows:
      vk = row["vk"]
      if not vk or not vk.svg: continue
      name = vk.name if names[vk.name] == 1 else f"{vk.name}-{vk.pid:x}"
      dest = base if len(rows)==1 and base.suffix==".svg" else base / f"{name}.svg"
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
