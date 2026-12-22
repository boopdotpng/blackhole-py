#!/usr/bin/env python3
"""The kernels of the last run with VIZ=1, PMC=1 or VIZ=2 (both), in the terminal.

  python3 -m tinybh.viz.cli                      the kernels that took longest
  python3 -m tinybh.viz.cli KERNEL               its steps, from the UOps you wrote to machine code
  python3 -m tinybh.viz.cli KERNEL STEP          what a step made: its UOps, with -v every rewrite as a diff
  python3 -m tinybh.viz.cli --asm KERNEL         its disassembly, --tab math for one RISC
  python3 -m tinybh.viz.cli --pmc [KERNEL] [--grid]  hardware counters and worker maps
  python3 -m tinybh.viz.cli --compare OLD NEW    compare two profile files

KERNEL, STEP and --tab are regexes, a kernel's whole name is only that kernel."""
import argparse, pathlib, signal, struct, json, os, heapq, re
os.environ["VIZ"] = os.environ["PMC"] = "0"
if hasattr(signal, "SIGPIPE"): signal.signal(signal.SIGPIPE, signal.SIG_DFL)
from typing import Iterator
from tinybh.viz import serve as viz
from tinybh.viz.serve import fmt_colored
from tinybh.ir.ops import RewriteTrace
from tinybh.helpers import temp, ansistrip, colored, time_to_str, ansilen, Context
from tinybh.hw import pmc

# profile decoder used in CLI and tests
def decode_profile(data:bytes) -> dict:
  ret, off = data, 0
  def u(fmt:str) -> tuple:
    nonlocal off
    vals = struct.unpack_from(fmt, ret, off)
    off += struct.calcsize(fmt)
    return vals
  total_dur, global_peak, index_len, layout_len = u("<IQII")
  index = json.loads(ret[off:off+index_len])
  strings, markers = index["strings"], index["markers"]
  off += index_len
  layout:dict[str, dict] = {}
  # 0 means None, otherwise it's an enum value
  def option(i:int) -> int|None: return None if i == 0 else i-1
  for _ in range(layout_len):
    klen = u("<B")[0]
    k = ret[off:off+klen].decode()
    off += klen
    event_type, event_count = u("<BI")
    layout[k] = v = {"event_type":event_type, "events":[]}
    if event_type == 0:
      for _ in range(event_count):
        name, ref, key, st, dur, fmt = u("<IIIIfI")
        v["events"].append({"name":strings[name], "ref":option(ref), "key":option(key), "st":st, "dur":dur, "fmt":json.loads(strings[fmt])})
    else:
      v["peak"] = u("<Q")[0]
      for _ in range(event_count):
        alloc, ts, key = u("<BII")
        if alloc: v["events"].append({"event":"alloc", "ts":ts, "key":key, "arg": {"nbytes":u("<Q")[0]}})
        else: v["events"].append({"event":"free", "ts":ts, "key":key, "arg": {"users":[(k, strings[rep], num, mode) \
            for k,rep,num,mode in [u("<IIIB") for _ in range(u("<I")[0])]]}})
  return {"dur":total_dur, "peak":global_peak, "layout":layout, "markers":markers, "summary":index.get("summary", []), "ordinals":index.get("ordinals", {})}

def to_str(k:str, v) -> str:
  if isinstance(v, str): return f"{k} {v}"
  if k == "FLOPS" or k.startswith("B/s"): return f"{v*1e-9:.0f} G{k}" if v < 1e13 else f"{v*1e-12:.0f} T{k}"
  if k == "B": return next((f"{v/s:.0f} {u}" for s,u in ((1e9,"GB"),(1e6,"MB"),(1e3,"KB")) if v>=s), f"{v:.0f} B")
  return f"{k}={v}"
def fmt_data(data:dict) -> str: return "  ".join((p:=to_str(k, v))+" "*max(0, 14-ansilen(p)) for k,v in data.items())

def marker_st(markers:list[dict], name:str) -> int:
  try: return next(e["ts"] for e in markers if e["name"] == name)
  except StopIteration: raise RuntimeError(f"marker not found: {name}") from None

def matches(name:str, query:str) -> bool: return re.search(query, ansistrip(name), re.IGNORECASE) is not None
def select(ctxs:list[dict], query:str) -> list[dict]:
  if not (ret:=[c for c in ctxs if c["name"] == query] or [c for c in ctxs if matches(c["name"], query)]):
    raise RuntimeError(f"no kernel like {query!r}, there " + (f"are {', '.join(c['name'] for c in ctxs)}" if ctxs else "are none"))
  return ret

def fmt_row(k:dict) -> str:
  return f"{fmt_colored(k['name'])}{' ' * max(0, 46-ansilen(k['name']))} {time_to_str(k['dur_ms']*1e-3, w=9)} {k['count']:7d} {k['pct']:6.2f}%"+\
      (" "*4+fmt_data(k['fmt']) if k['fmt'] else "")
def fmt_launch(k:dict) -> str:
  if k["device"] == "MARKER": return f"--- {k['name']} /{k['st_ms']:9.2f}ms"
  return f"*** {k['device']:12s} {fmt_colored(k['name'])}{' '*(46-ansilen(k['name']))} tm {time_to_str(k['dur_ms']*1e-3, w=9)}/{k['st_ms']:9.2f}ms"+\
      (f" ({fmt_data(k['fmt'])})" if k["fmt"] else "")

def fmt_layout(layout:dict) -> str:
  l1, dst = layout["l1"], layout["dst"]
  out = [f"L1   {l1['used']:,} / {l1['size']:,} B ({l1['pct']:.2f}%)   {l1['free']:,} B free",
         "base       end          bytes  depth  slot  aliases   region"]
  def details(r): return f"{r.get('depth','-'):>5}  {r.get('slot','-'):>4}  {','.join(map(str,r.get('aliases',[]))) or '-':8}  {r['name']}"
  for r in l1["regions"]:
    out.append(f"{r['base']:#08x}   {r['base']+r['size']:#08x}  {r['size']:>9,}  "+details(r))
  out += ["", f"Dst  {dst['used_rows']} / {dst['rows']} physical rows ({dst['pct']:.2f}%)"]
  for bits,half in ((32,16),(16,32)):
    bufs = [r for r in dst["buffers"] if r["bits"] == bits]
    def cell(i): return "/".join(str(r["slot"]) for r in bufs if any(a <= i < a+r["tiles"] for a in r["starts"])) or "."
    for start in (0,half):
      out.append(f"{bits}b {start:2}..{start+half-1:2}  "+" ".join(cell(i) for i in range(start,start+half)))
  if dst["buffers"]: out.append("tile starts                 depth  slot  aliases   buffer")
  for r in dst["buffers"]: out.append(f"{str(r['starts']):<26}  "+details(r))
  return "\n".join(out)

def fmt_grid(row:dict) -> str:
  g = row["grid"]
  out = [f"{row['device']} {row['kernel']}  launch {row['launch']}   . inactive   - no reference"]
  # One cycles grid and the first available utilization metric. JSON retains every metric.
  metrics = g["metrics"]
  names = ["cycles", *[n for n in metrics if n.endswith(" %")][:1]]
  for name in names:
    values = metrics[name]
    width = max(4, *(len(str(round(v))) if v is not None else 0 for v in values))
    out.append(f"{name}\ny/x "+" ".join(f"{x:{width}}" for x in range(g["width"])))
    valid = [v for v in values if v is not None] or [0]
    low, high = min(valid), max(valid)
    def cell(i):
      if i >= len(values): return ".".rjust(width)
      if (v:=values[i]) is None: return "-".rjust(width)
      return colored(f"{v:{width}.0f}", ("blue","cyan","green","yellow","red")[int(4*(v-low)/(high-low or 1))])
    for y in range(g["height"]): out.append(f"{y:3} "+" ".join(cell(x*g["height"]+y) for x in range(g["width"])))
  return "\n".join(out)

def run_metrics(events:list) -> dict:
  names = {e.profile_key:ansistrip(e.name) for e in events if isinstance(e, viz.ProfileProgramEvent)}
  rows, counters = {}, {}
  for st,en,e in viz.flatten_events(events):
    if not isinstance(e, viz.ProfileGraphEntry) or not viz.is_device(e.device) or e.profile_key is None: continue
    name = names.get(e.profile_key, ansistrip(e.name))
    row = rows.setdefault(name, {"us":0., "launches":0})
    row["us"] += float(en-st)
    row["launches"] += 1
    row["avg_us"] = row["us"]/row["launches"]
  for e in events:
    if isinstance(e, pmc.ProfileTTCounters): counters.setdefault(names.get(e.profile_key, ansistrip(e.name)), []).append(e)
  for name,es in counters.items():
    stats = pmc.aggregate(es)
    row = rows.setdefault(name, {"launches":len(es), "us":stats["total"]/1350, "avg_us":stats["total"]/1350/len(es)})
    row.update({k:v for k,v in stats.items() if k == "cycles" or k.endswith(" %")})
  return rows

def compare(old:list, new:list):
  a,b = run_metrics(old),run_metrics(new)
  for name in sorted(a.keys() | b.keys(), key=lambda n:(-max(a.get(n,{}).get("us",0), b.get(n,{}).get("us",0)), n)):
    x,y = a.get(name,{}),b.get(name,{})
    delta = {k:y[k]-x[k] for k in x if x[k] is not None and y.get(k) is not None}
    yield {"kernel":name, "old":x, "new":y, "delta":delta, "pct":100*delta["us"]/x["us"] if x.get("us") and y else None}

def fmt_compare(row:dict) -> str:
  a,b,d = row["old"],row["new"],row["delta"]
  status = "added" if not a else "removed" if not b else f"{row['pct']:+.2f}%" if row["pct"] is not None else "n/a"
  def fmt(v): return "-" if v is None else f"{v:.2f}"
  return f"{row['kernel']}  {status}\n"+"\n".join(
    f"  {k:>14}  {fmt(a.get(k)):>10} -> {fmt(b.get(k)):>10}"+(f"  {d[k]:+.2f}" if k in d else "") for k in {**a,**b})

@Context(ALLOW_DEVICE_USAGE=0)
def main(args) -> None:
  def emit(val, to_str=str) -> None: print(json.dumps(val if isinstance(val, dict) else {"value":val}) if args.json else to_str(val))
  if args.compare:
    for path in args.compare:
      if not pathlib.Path(path).is_file(): raise RuntimeError(f"profile not found: {path}")
    for row in compare(*(viz.load_pickle(p, []) for p in args.compare)): emit(row, fmt_compare)
    return
  if args.grid and args.pmc is None: raise RuntimeError("--grid requires --pmc")
  events = viz.load_pickle(args.paths[0], default=[])

  if args.pmc is not None:
    if not (rows:=pmc.summarize(events, args.pmc)): raise RuntimeError(f"no counters{f' of a kernel like {args.pmc!r}' if args.pmc else ''}, record them with PMC=1")
    if not args.json: print(pmc.table(rows, timing=True))
    else:
      for r in rows: emit({**r, "avg_us":r["cycles"]/1350.0})
    if args.grid:
      for es in viz.load(RewriteTrace([], {}), events).samples.values():
        for i,e in enumerate(es):
          if matches(e.name, args.pmc): emit({"kernel":ansistrip(e.name), "device":e.device, "launch":i+1, "grid":pmc.grid(e)}, fmt_grid)
    return

  data = viz.load(viz.load_pickle(args.paths[1] if len(args.paths) > 1 else None, default=RewriteTrace([], {})), events)
  if not events and not data.ctxs: raise RuntimeError("nothing recorded, run with VIZ=1, PMC=1 or VIZ=2 (both)")

  def print_step(c:dict, step:dict) -> None:
    if step.get("view") == "layout": return emit(viz.step_view(data, step)["layout"], fmt_layout)
    if step.get("view") == "instructions":
      view = viz.step_view(data, step)
      return emit(view, lambda v:"\n".join(v["pass_diff"] if args.verbose and "pass_diff" in v else v["instructions"]))
    ret = viz.get_render(data, step["query"], update_sink=False)
    if step["name"] == "hardware counters":
      return emit({"kernel":c["name"], **ret}, lambda _: "\n".join("  ".join(f"{x:>12}" for x in r if not isinstance(x, dict)) for r in (ret["cols"], *ret["rows"])))
    for tab in ret.get("tabs", []):
      if not args.tab or matches(tab["name"], args.tab): emit({"kernel":c["name"], **tab}, lambda t: t["src"]+"\n")
    for i,m in enumerate(ret.get("value", ())):
      if i == 0: emit("".join(t["st"] for t in m["uop"]), fmt_colored)
      elif not args.verbose: break
      else:
        loc = pathlib.Path(m["upat"][0][0])
        emit(f"{loc.parent.name}/{loc.name}:{m['upat'][0][1]}\n{m['upat'][1]}")
        for line in m["diff"]: emit(line, lambda l: colored(l, "red" if l.startswith("-") else "green" if l.startswith("+") else None))

  kernel, step = ((args.asm or None), "^machine code$") if args.asm is not None else (args.kernel, args.step)
  if kernel is not None:
    for c in select(data.ctxs, kernel):
      steps = [s for s in c["steps"] if step is None or s["name"] == step] or [s for s in c["steps"] if matches(s["name"], step)]
      if not steps: raise RuntimeError(f"{c['name']} has no step like {step!r}, but: {', '.join(s['name'] for s in c['steps'])}")
      if not args.json: print(colored(f"# {c['name']}", "green"))
      for s in steps:
        if step is None: emit({"kernel":c["name"], "step":s["name"], "matches":s.get("match_count", 0)},
                              lambda _: "  "*(s["depth"]+1) + s["name"] + (f" - {n}" if (n:=s.get("match_count", 0)) else ""))
        else:
          if len(steps) > 1 and not args.json: print(colored(f"## {s['name']}", "green"))
          print_step(c, s)
    return
  if args.asm is not None: return emit("--asm which?\n" + "\n".join(f"  {c['name']}" for c in data.ctxs))

  if (profile_bytes:=viz.get_profile(data, events)) is None: raise RuntimeError(f"nothing ran on the card in {args.paths[0]}")
  profile = decode_profile(profile_bytes)
  if args.memory:
    for n,l in profile["layout"].items():
      if l["event_type"] != 1: continue
      emit({"device":n, "peak":l["peak"]}, lambda x: f"{x['device']}, peak {x['peak']}\n{'TS':<10}  {'Event':<6}  {'Key':>8}  Info")
      for e in l["events"]:
        info = str(arg:=e.pop("arg", {}))
        if e["event"] == "free": info = ', '.join([f"{fmt_colored(k)} {['read','write','write+read'][m]}@data{num}" for _,k,num,m in arg["users"]])
        emit({**e, "info":info}, lambda e: f"{e['ts']:<10}  {e['event']:<6}  {e['key']:>8}  {e['info']}")
    return

  timelines, markers = [(n,l) for n,l in profile["layout"].items() if l["event_type"] == 0], profile["markers"]
  st, et = 0, profile["dur"]
  if (rng:=args.interval): st, et = marker_st(markers, rng[0]), marker_st(markers, rng[1]) if len(rng) > 1 else et
  launches = heapq.merge(*([(e["st"], n, e) for e in l["events"]] for n,l in timelines), [(m["ts"], "MARKER", m) for m in markers], key=lambda t:t[0])
  if args.timeline:
    for ts,dev,e in launches:
      if st <= ts <= et: emit({"device":dev, "name":e["name"], "dur_ms":e.get("dur", 0)*1e-3, "st_ms":ts*1e-3, "fmt":e.get("fmt")}, fmt_launch)
    return
  agg:dict[str, tuple[float, int, dict[str, float]]] = {}  # name to (total time, count, work done)
  copied, copies = 0.0, 0
  for ts,dev,e in launches:
    if dev == "MARKER" or not st <= ts <= et: continue
    if dev.endswith(" COPY"):
      copied, copies = copied+e["dur"]*1e-3, copies+1
      continue
    t, c, work = agg.get(name:=e["name"] if len(timelines) == 1 else f"{dev} {e['name']}", (0.0, 0, {}))
    agg[name] = (t+e["dur"]*1e-3, c+1, {k:work.get(k, 0.0)+v*e["dur"]*1e-6 for k,v in e["fmt"].items()})
  total, items = sum(t for t,_,_ in agg.values()), sorted(agg.items(), key=lambda kv:kv[1][0], reverse=True)
  shown = items if args.t < 0 else items[:args.t]
  def rows() -> Iterator[dict]:
    for name,(t,c,work) in shown: yield {"name":name, "dur_ms":t, "count":c, "pct":t/total*100, "fmt":{k:int(v/(t*1e-3)) for k,v in work.items()}}
    if (rest:=items[len(shown):]): yield {"name":f"{len(rest)} more", "dur_ms":(t:=sum(x[0] for _,x in rest)), "count":sum(x[1] for _,x in rest), "pct":t/total*100, "fmt":None}
  for r in rows(): emit(r, fmt_row)
  if copies and not args.json: print(f"and {copies} copies in {copied:.2f} ms (--timeline)")

def get_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(prog="python3 -m tinybh.viz.cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("kernel", nargs="?", metavar="KERNEL")
  parser.add_argument("step", nargs="?", metavar="STEP")
  parser.add_argument("-v", "--verbose", action="store_true", help="every rewrite of a step")
  parser.add_argument("-t", nargs="?", type=int, const=20, default=20, metavar="COUNT", help="how many kernels (default 20, -1 for all)")
  parser.add_argument("--asm", nargs="?", const="", metavar="KERNEL", help="disassemble a kernel")
  parser.add_argument("--tab", metavar="REGEX", help="only this part of a disassembly: overview, brisc, ncrisc, unpack, math or pack")
  parser.add_argument("--pmc", nargs="?", const="", metavar="KERNEL", help="the hardware counters of all kernels, or some")
  parser.add_argument("--grid", action="store_true", help="with --pmc, print 14x10 worker maps for each launch")
  parser.add_argument("--compare", nargs=2, metavar=("OLD_PROFILE", "NEW_PROFILE"), help="compare per-kernel times and counters")
  parser.add_argument("--timeline", action="store_true", help="every launch and copy, in order")
  parser.add_argument("--memory", action="store_true", help="every buffer, and the kernels that used it")
  parser.add_argument("--interval", nargs="+", metavar=("START", "END"), help="only between these profile_marker()s")
  parser.add_argument("--json", action="store_true", help="JSON, a line each")
  parser.add_argument("--paths", nargs="+", metavar=("PROFILE", "REWRITES"), help="other files than the last run's",
                      default=[temp("tinybh_profile.pkl", append_user=True), temp("tinybh_rewrites.pkl", append_user=True)])
  return parser

if __name__ == "__main__":
  try: main(get_arg_parser().parse_args())
  except KeyboardInterrupt: pass
  except RuntimeError as e: raise SystemExit(f"error: {e}") from None
