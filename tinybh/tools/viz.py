"""Trace Blackhole kernels at VIZ=1, add per-worker counters at VIZ=2. Inspect with python3 -m tinybh.tools.viz."""
from __future__ import annotations
import argparse, atexit, collections, json, os, pickle, statistics, sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from tinybh.arch import GRID_ROWS
from tinybh.helpers import VIZ
from tinybh.runtime.abi import DATA_BASE, PROG_MAX_BYTES
from tinybh.runtime.grid import Grid, detect_grid
from tinybh.tools import pmc
from tinybh.tools.disasm import disassemble

DEFAULT_VIZ_PATH = "/tmp/tinybh_viz.pkl"

def _fmt_mask(mask:int, cores:int) -> str:
  cols = (cores + GRID_ROWS - 1) // GRID_ROWS
  return Grid(cols=cols, reserved=cols * GRID_ROWS - cores).fmt_mask(mask) if cores else "0c"

@dataclass(frozen=True)
class VizKernel:
  pid: int
  name: str
  cores: int
  l1_end: int
  ctrl: int
  image: bytes
  ir: str = ""
  warnings: tuple[str, ...] = ()
  active: int = -1
  limits: tuple = ()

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
_REGISTERED, _LEVEL = False, 0

def viz_path() -> str: return os.getenv("VIZ_OUT", DEFAULT_VIZ_PATH)

def _flush():
  if not (_EVENTS or _KERNELS or _GRAPHS): return
  path, lvl = viz_path(), _LEVEL or int(VIZ.value)
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  with open(path, "wb") as f:
    pickle.dump({"version": 2, "level": lvl, "kernels": _KERNELS, "events": _EVENTS, "markers": _MARKERS, "graphs": _GRAPHS}, f)
  tot_us = sum(e.elapsed_us for e in _EVENTS)
  tot_s = f"{tot_us:.1f} us" if tot_us < 1000 else f"{tot_us / 1000:.2f} ms"
  execs = sum(1 for e in _EVENTS if e.kind == "exec")
  print(f"VIZ={lvl}: {execs} kernel launch(es) ({len(_EVENTS)} ops, {tot_s}) -> {path}  (inspect: python3 -m tinybh.tools.viz)", file=sys.stderr)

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
    return dict(first=t.first, last=t.last, name=graph.launches[t.first].name if t.first < len(graph.launches) else "unused",
                addr=t.mem.addr if t.mem else t.addr, mask=x.core_mask, grid=t.device[1] if x.is_abstract else x.card.grid,
                size=x.nbytes, dtype=x.dtype.name, card=f"offline:{t.device[0]}" if x.is_abstract else x.card.name)
  _GRAPHS.append([describe(t) for t in graph._temps.values()])

def record_kernel(kernel:VizKernel):
  _ensure_hook()
  _KERNELS[kernel.pid] = kernel

def record_event(device:str, kind:str, name:str, pid:int, cores:int, elapsed_us:float,
                 pmc_names:tuple[str, ...]=(), pmc_rows:bytes=b""):
  if not VIZ: return
  _ensure_hook()
  _EVENTS.append(VizEvent(len(_EVENTS), device, kind, name, pid, cores, elapsed_us, pmc_names, pmc_rows))

def reset():
  global _LEVEL
  _KERNELS.clear(); _EVENTS.clear(); _MARKERS.clear(); _GRAPHS.clear(); _LEVEL = 0

@lru_cache(maxsize=256)
def _worker_mask(active:int, n:int): return np.fromiter((active >> i & 1 for i in range(n)), dtype=bool)

def _pmc_metrics(ev:VizEvent, vk:VizKernel|None=None) -> dict:
  if not ev.pmc_rows: return {}
  cols = {name: i for i, name in enumerate(ev.pmc_names)}
  rows = np.frombuffer(ev.pmc_rows, dtype="<u4").reshape(-1, pmc.row_bytes(ev.pmc_names) // 4)
  clock = rows[:, cols[pmc.clock_column(cols)]]
  ids = np.flatnonzero(_worker_mask(vk.active if vk else -1, len(rows)) & (clock != 0) & (rows[:, -1] != 0))
  if not ids.size: return {}
  ticks = clock[ids].tolist()
  low, high = min(ticks), max(ticks)
  out = dict(cyc_min=low, cyc_med=int(statistics.median(ticks)), cyc_max=high, skew=round(high / low, 2), cycles=dict(zip(ids.tolist(), ticks)))
  totals = rows[ids].sum(axis=0, dtype=np.uint64).tolist()
  for raw, short in pmc.SHORT.items():
    if raw in cols and (ref := pmc.reference(raw)) in cols and (denom := totals[cols[ref]]):
      out[short] = round(100 * totals[cols[raw]] / denom, 1)
  return out

def _load_trace(path, interval=None, exec_only=False):
  with open(path, "rb") as f: data = pickle.load(f)
  events = data["events"]
  data["offline"] = not events and not interval
  if interval:
    marks = iter(data.get("markers", ()))
    try: a, b = [next(i for name, i in marks if name == key) for key in interval]
    except StopIteration: raise ValueError(f"interval {interval} missing, markers {data.get('markers', [])}") from None
    events = events[a:b]
  data["events"] = [e for e in events if not exec_only or e.kind == "exec"]
  return data

def _group_rows(data, merge=False, target=None, counters=True):
  kernels, groups = data["kernels"], collections.defaultdict(list)
  for e in data["events"]: groups[e.kind, e.name, None if merge else e.pid].append(e)
  if data.get("offline"):
    for vk in kernels.values(): groups["exec", vk.name, None if merge else vk.pid].append(vk)
  rows = []
  for (kind, name, _), group in groups.items():
    events = [] if data.get("offline") else group
    pids = {e.pid for e in group}
    vk = max((kernels[i] for i in pids if i in kernels), key=lambda k: len(k.image), default=None)
    times = [e.elapsed_us for e in events]
    rows.append(dict(kind=kind, pid=vk.pid if vk else group[0].pid, variants=len(pids), name=name, runs=len(events),
                     cores=vk.cores if vk else group[0].cores, active=vk.active.bit_count() if vk and vk.active >= 0 else group[0].cores,
                     min_us=min(times, default=None), max_us=max(times, default=None), avg_us=sum(times) / len(times) if times else None,
                     tot_us=sum(times) if times else None, pmc={}, cycles={}, binary=len(vk.image) if vk else 0,
                     l1_kib=round((vk.l1_end - DATA_BASE) / 1024, 1) if vk else 0, warns=len(vk.warnings) if vk else 0, vk=vk, events=events))
  rows.sort(key=lambda r: -(r["tot_us"] or 0))
  if target:
    rows = rows[int(target):int(target) + 1] if target.isdecimal() else [r for r in rows if target.lower() in r["name"].lower()]
  if counters:
    for row in rows:
      samples, metrics = [], row["pmc"]
      for e in row["events"]:
        if m := _pmc_metrics(e, kernels.get(e.pid)):
          if not row["vk"] or e.pid == row["pid"]: row["cycles"] = m["cycles"]
          samples.append(m)
      if not samples: continue
      for k in pmc.SHORT.values():
        if vals := [m[k] for m in samples if k in m]: metrics[k] = round(statistics.mean(vals), 1)
      for k, fn in (("cyc_min", min), ("cyc_max", max), ("cyc_med", statistics.median), ("skew", max)):
        metrics[k] = fn(m[k] for m in samples)
  return rows

def _time(us): return "-" if us is None else f"{us:.1f}us" if us < 1000 else f"{us / 1000:.2f}ms"

def render_overview(rows):
  if not rows: return "VIZ trace is empty"
  tot = sum(r["tot_us"] or 0 for r in rows) or 1
  cols = [k for k in (*pmc.SHORT.values(), "skew") if any(k in r["pmc"] for r in rows)]
  width = max(6, min(32, max(len(r["name"]) for r in rows)))
  out = [f" #  {'kernel':{width}}    pid runs   c      avg      tot     %    L1  bytes W" + "".join(f" {k:>6}" for k in cols)]
  for i, r in enumerate(rows):
    tag = f"{r['pid'] & 0xfffff:05x}" if r["variants"] == 1 else f"x{r['variants']}"
    code = f"{r['binary']:6}{'!' if r['binary'] > PROG_MAX_BYTES else ' '}"
    pct = f"{100 * r['tot_us'] / tot:5.1f}" if r["runs"] else "    -"
    out.append(f"{i:2}  {r['name'][:width]:{width}}  {tag:>5} {r['runs']:4} {r['active']:3} {_time(r['avg_us']):>8} {_time(r['tot_us']):>8} "
               f"{pct} {r['l1_kib']:4.0f}K {code} {r['warns']}" + "".join(f" {r['pmc'].get(k, '-'):>6}" for k in cols))
  if not rows[0]["runs"]: out.insert(0, "Offline build · no timing samples")
  return "\n".join(out)

def render_detail(row, *, show_ir=True, asm_filter=None, show_workers=False, grid=False):
  v, m, cycles = row["vk"], row["pmc"], row["cycles"]
  out = [f"{row['name']}  offline build"] if not row["runs"] else [f"{row['name']}  {row['runs']} runs  avg {_time(row['avg_us'])}  range {_time(row['min_us'])}..{_time(row['max_us'])}"]
  if v:
    out.append(f"{row['active']}/{v.cores} workers  binary {len(v.image)} B  ctrl {v.ctrl} B  L1 peak {row['l1_kib']} KiB")
    out.extend(v.warnings)
  if m:
    out.append("  ".join(f"{k}={m[k]}%" for k in pmc.SHORT.values() if k in m))
    out.append(f"cycles  min {m['cyc_min']:,}  median {m['cyc_med']:,}  max {m['cyc_max']:,}  skew {m['skew']}x")
    if grid:
      ncols = max((i // GRID_ROWS for i in cycles), default=detect_grid().cols - 1) + 1
      for y in range(GRID_ROWS): out.append("".join(f"{cycles.get(x * GRID_ROWS + y, '.'):>8}" for x in range(ncols)))
    elif cycles:
      order = sorted(cycles, key=cycles.get, reverse=True)
      if show_workers:
        for i in order: out.append(f"  w{i:3} ({i // GRID_ROWS:2},{i % GRID_ROWS})  {cycles[i]:9,d} cycles")
      else: out.append(f"last sample  slowest w{order[0]}  fastest w{order[-1]}")
  if v and show_ir and v.ir: out.extend(("\n[IR]", v.ir))
  if v and asm_filter is not None:
    for tab in disassemble(v.image):
      if asm_filter.lower() in tab["name"].lower(): out.extend((f"\n[{tab['name']}]", tab["src"]))
  return "\n".join(out)

def render_graph(graphs):
  out = []
  for i, graph in enumerate(graphs):
    out.append(f"Graph {i}   first..last (inclusive)   storage   bytes   type   producer")
    seen = set()
    for t in sorted(graph, key=lambda x: x["first"]):
      space = "L1" if t["mask"] else "DRAM"
      key, addr = (t["card"], space, t["addr"]), (f"{t['addr']:#x}" if t["addr"] else "unassigned")
      reuse = " shared" if t["addr"] and key in seen else ""
      mask = f" on {(t.get('grid') or detect_grid()).fmt_mask(t['mask'])}" if t["mask"] else ""
      out.append(f"  {t['first']:4}..{t['last']:<4} {t['card']} {space} {addr:>12} {t['size']:8} {t['dtype']} {t['name']}{mask}{reuse}")
      seen.add(key)
  return "\n".join(out) or "No graph temporaries recorded"

def compare(old, new):
  a, b = ({(r["kind"], r["name"]): r for r in _group_rows(d, True, counters=False)} for d in (old, new))
  out = ["operation                         old avg   new avg   change   old B   new B"]
  for k in sorted(a.keys() | b.keys()):
    x, y = a.get(k, {}), b.get(k, {})
    delta = f"{y['avg_us'] / x['avg_us'] - 1:+.1%}" if x.get("avg_us") and y.get("avg_us") else "-"
    out.append(f"{k[1]:32} {_time(x.get('avg_us', 0)):>8}  {_time(y.get('avg_us', 0)):>8}  {delta:>7}  {x.get('binary', '-'):>6}  {y.get('binary', '-'):>6}")
  return "\n".join(out)

def main(argv=None):
  p = argparse.ArgumentParser(description="Inspect a Blackhole VIZ trace")
  p.add_argument("target", nargs="?", help="kernel index or name substring")
  p.add_argument("-f", "--file", default=viz_path())
  p.add_argument("--asm", nargs="?", const="", metavar="RISC")
  p.add_argument("--interval", nargs=2, metavar=("START", "END"))
  p.add_argument("--compare", nargs=2, metavar=("OLD", "NEW"))
  for flag in ("ir", "workers", "grid", "graph", "exec-only", "merge", "json"): p.add_argument("--" + flag, action="store_true")
  args = p.parse_args(argv)
  load = lambda path: _load_trace(path, args.interval, args.exec_only)
  try:
    if args.compare: return print(compare(*map(load, args.compare)))
    data = load(args.file)
  except (OSError, ValueError) as err: p.error(str(err))
  if args.graph: return print(render_graph(data.get("graphs", [])))
  rows = _group_rows(data, args.merge, args.target)
  if args.target and not rows: p.error(f"no kernel matching {args.target!r}")
  if args.json:
    return print(json.dumps([{k: v for k, v in r.items() if k not in ("vk", "events")} |
                             ({"warnings": r["vk"].warnings, "ir": r["vk"].ir} if r["vk"] else {}) for r in rows], indent=2))
  if not args.target: return print(render_overview(rows))
  default = not (args.ir or args.workers or args.grid or args.asm is not None)
  for row in rows:
    print(render_detail(row, show_ir=args.ir or default, asm_filter=args.asm, show_workers=args.workers, grid=args.grid))

if __name__ == "__main__": main()
