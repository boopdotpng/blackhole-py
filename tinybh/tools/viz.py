"""Trace Blackhole kernels at VIZ=1, add per-worker counters at VIZ=2. Inspect with python3 -m tinybh.tools.viz."""
from __future__ import annotations
import argparse, atexit, collections, os, pickle, statistics, sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from tinybh.arch import GRID_ROWS
from tinybh.helpers import VIZ
from tinybh.runtime.abi import DATA_BASE, PROG_MAX_BYTES
from tinybh.runtime.grid import detect_grid
from tinybh.tools import pmc
from tinybh.tools.disasm import disassemble

DEFAULT_VIZ_PATH = "/tmp/tinybh_viz.pkl"

@dataclass(frozen=True, slots=True)
class VizKernel:
  pid: int
  name: str
  cores: int
  l1_end: int
  ctrl: int
  image: bytes
  ir: str = ""
  active: int = -1

@dataclass(frozen=True, slots=True)
class VizEvent:
  idx: int
  device: str
  kind: str
  name: str
  pid: int
  cores: int
  elapsed_us: float
  pmc_names: tuple[str, ...] = ()
  pmc_rows: bytes = b""

_KERNELS: dict[int, VizKernel] = {}
_EVENTS: list[VizEvent] = []
_REGISTERED, _LEVEL = False, 0

def viz_path() -> str: return os.getenv("VIZ_OUT", DEFAULT_VIZ_PATH)

def _flush():
  if not (_EVENTS or _KERNELS): return
  path, lvl = viz_path(), _LEVEL or int(VIZ.value)
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  with open(path, "wb") as f: pickle.dump({"version": 2, "level": lvl, "kernels": _KERNELS, "events": _EVENTS}, f)
  tot = sum(e.elapsed_us for e in _EVENTS)
  print(f"VIZ={lvl}: {sum(e.kind == 'exec' for e in _EVENTS)} kernel(s) ({len(_EVENTS)} ops, {_time(tot)}) -> {path}", file=sys.stderr)

def _ensure_hook():
  global _REGISTERED, _LEVEL
  _LEVEL = max(_LEVEL, int(VIZ.value))
  if not _REGISTERED:
    _REGISTERED = True
    atexit.register(_flush)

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
  _KERNELS.clear(); _EVENTS.clear(); _LEVEL = 0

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

def _time(us): return "-" if us is None else f"{us:.1f}us" if us < 1000 else f"{us / 1000:.2f}ms"

def _group_rows(data, target=None):
  kernels, groups = data["kernels"], collections.defaultdict(list)
  for e in data["events"]: groups[e.kind, e.name, e.pid].append(e)
  rows = []
  for (kind, name, pid), events in groups.items():
    vk, times = kernels.get(pid), [e.elapsed_us for e in events]
    samples = [m for e in events if (m := _pmc_metrics(e, vk))]
    metrics = {k: round(statistics.mean(v), 1) for k in pmc.SHORT.values() if (v := [m[k] for m in samples if k in m])}
    if samples:
      for k, fn in (("cyc_min", min), ("cyc_max", max), ("cyc_med", statistics.median), ("skew", max)):
        metrics[k] = fn(m[k] for m in samples)
    rows.append(dict(kind=kind, pid=pid, name=name, runs=len(events), cores=vk.cores if vk else events[0].cores,
                     active=vk.active.bit_count() if vk and vk.active >= 0 else events[0].cores,
                     min_us=min(times), max_us=max(times), avg_us=sum(times) / len(times), tot_us=sum(times),
                     pmc=metrics, cycles=samples[-1]["cycles"] if samples else {}, binary=len(vk.image) if vk else 0,
                     l1_kib=round((vk.l1_end - DATA_BASE) / 1024, 1) if vk else 0, vk=vk))
  rows.sort(key=lambda r: -r["tot_us"])
  if target:
    return rows[int(target):int(target) + 1] if target.isdecimal() else [r for r in rows if target.lower() in r["name"].lower()]
  return rows

def render_overview(rows):
  if not rows: return "VIZ trace is empty"
  tot, cols = sum(r["tot_us"] for r in rows) or 1, [k for k in (*pmc.SHORT.values(), "skew") if any(k in r["pmc"] for r in rows)]
  w = max(6, min(32, max(len(r["name"]) for r in rows)))
  out = [f" #  {'kernel':{w}}    pid runs   c      avg      tot     %    L1  bytes" + "".join(f" {k:>6}" for k in cols)]
  for i, r in enumerate(rows):
    code = f"{r['binary']:6}{'!' if r['binary'] > PROG_MAX_BYTES else ' '}"
    out.append(f"{i:2}  {r['name'][:w]:{w}}  {r['pid'] & 0xfffff:05x} {r['runs']:4} {r['active']:3} {_time(r['avg_us']):>8} "
               f"{_time(r['tot_us']):>8} {100 * r['tot_us'] / tot:5.1f} {r['l1_kib']:4.0f}K {code}" +
               "".join(f" {r['pmc'].get(k, '-'):>6}" for k in cols))
  return "\n".join(out)

def render_detail(row, *, asm_filter=None, show_workers=False, grid=False):
  v, m, cycles = row["vk"], row["pmc"], row["cycles"]
  out = [f"{row['name']}  {row['runs']} runs  avg {_time(row['avg_us'])}  range {_time(row['min_us'])}..{_time(row['max_us'])}"]
  if v: out.append(f"{row['active']}/{v.cores} workers  binary {len(v.image)} B  ctrl {v.ctrl} B  L1 peak {row['l1_kib']} KiB")
  if m:
    out.append("  ".join(f"{k}={m[k]}%" for k in pmc.SHORT.values() if k in m))
    out.append(f"cycles  min {m['cyc_min']:,}  median {m['cyc_med']:,}  max {m['cyc_max']:,}  skew {m['skew']}x")
    if grid:
      ncols = max((i // GRID_ROWS for i in cycles), default=detect_grid().cols - 1) + 1
      for y in range(GRID_ROWS): out.append("".join(f"{cycles.get(x * GRID_ROWS + y, '.'):>8}" for x in range(ncols)))
    elif show_workers and cycles:
      for i in sorted(cycles, key=cycles.get, reverse=True): out.append(f"  w{i:3} ({i // GRID_ROWS:2},{i % GRID_ROWS})  {cycles[i]:9,d} cycles")
  if v and v.ir: out.extend(("\n[IR]", v.ir))
  if v and asm_filter is not None:
    for tab in disassemble(v.image):
      if asm_filter.lower() in tab["name"].lower(): out.extend((f"\n[{tab['name']}]", tab["src"]))
  return "\n".join(out)

def main(argv=None):
  p = argparse.ArgumentParser(description="Inspect a Blackhole VIZ trace")
  p.add_argument("target", nargs="?", help="kernel index or name substring")
  p.add_argument("-f", "--file", default=viz_path())
  p.add_argument("--asm", nargs="?", const="", metavar="RISC")
  for flag in ("workers", "grid"): p.add_argument("--" + flag, action="store_true")
  args = p.parse_args(argv)
  with open(args.file, "rb") as f: data = pickle.load(f)
  rows = _group_rows(data, args.target)
  if not args.target: return print(render_overview(rows))
  for row in rows: print(render_detail(row, asm_filter=args.asm, show_workers=args.workers, grid=args.grid))

if __name__ == "__main__": main()
