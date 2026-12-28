"""Offline and on-device Blackhole VIZ (lowering stages, RISC-V disasm, kernel times, VIZ=2 PMCs)."""
from __future__ import annotations
import argparse, atexit, collections, difflib, hashlib, json, os, pickle, statistics, sys
from dataclasses import dataclass, field
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import numpy as np
from tinybh.runtime.abi import GRID_ROWS
from tinybh.helpers import VIZ
from tinybh.runtime.abi import DATA_BASE, PROG_MAX_BYTES
from tinybh.runtime.grid import detect_grid
from tinybh.tools import pmc
from tinybh.tools.disasm import disassemble

DEFAULT_VIZ_PATH = "/tmp/tinybh_viz.pkl"
ROLES = ("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2")

@dataclass(frozen=True, slots=True)
class VizKernel:
  pid: int
  name: str
  cores: int
  l1_end: int
  ctrl: int
  image: bytes
  active: int = -1
  grid_cols: int = 14
  grid_rows: int = GRID_ROWS
  stages: tuple[dict[str, Any], ...] = ()
  stats: dict[str, Any] = field(default_factory=dict)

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
  start_us: float = 0.0
  queue: str = "compute"

_KERNELS: dict[int, VizKernel] = {}
_EVENTS: list[VizEvent] = []
_X280: dict[str, dict[str, Any]] = {}
_REGISTERED, _LEVEL = False, 0

def viz_path() -> str: return os.getenv("VIZ_OUT", DEFAULT_VIZ_PATH)
def _time(us: float | None) -> str: return "-" if us is None else f"{us:.1f}us" if us < 1000 else f"{us / 1000:.2f}ms"

def _flush():
  if not (_EVENTS or _KERNELS or _X280): return
  path, lvl = viz_path(), _LEVEL or int(VIZ.value)
  save(path, level=lvl)
  info = f"{sum(e.kind == 'exec' for e in _EVENTS)} launch(es), {_time(sum(e.elapsed_us for e in _EVENTS))}" if _EVENTS else f"{len(_KERNELS)} offline kernel(s)"
  print(f"VIZ={lvl}: {info} -> {path}  (python3 -m tinybh.tools.viz --serve)", file=sys.stderr)

def save(path: str | Path, *, level: int | None = None):
  p = Path(path)
  p.parent.mkdir(parents=True, exist_ok=True)
  with open(p, "wb") as f:
    pickle.dump({"version": 4, "level": level or _LEVEL or int(VIZ.value) or 1,
                 "kernels": dict(_KERNELS), "events": list(_EVENTS), "x280": dict(_X280)}, f)

def load(path: str | Path | None = None) -> dict[str, Any]:
  with open(path or viz_path(), "rb") as f: return pickle.load(f)

def _ensure_hook():
  global _REGISTERED, _LEVEL
  _LEVEL = max(_LEVEL, int(VIZ.value))
  if not _REGISTERED:
    _REGISTERED = True
    atexit.register(_flush)

def reset():
  global _LEVEL
  _KERNELS.clear(); _EVENTS.clear(); _X280.clear(); _LEVEL = 0

def record_x280(device: str, stats: dict[str, Any], ring: list[dict[str, Any]], *, oob: dict[str, Any] | None = None):
  if not VIZ: return
  _ensure_hook()
  entry = _X280.setdefault(device, {"stats": {}, "ring": [], "oob": []})
  entry["stats"] = dict(stats)
  entry["ring"] = list(ring)
  if oob is not None:
    entry["oob"].append(oob)

def _format_streams(p) -> str:
  if p.streams is None: return p.summary()
  return "\n".join(x for r, s in enumerate(p.streams) for x in (f"=== {ROLES[r]} ({len(s)} ops) ===", *([f"  {o}" for o in s] or ["  (idle)"])))

def _offline_pid(p) -> int:
  return int.from_bytes(hashlib.blake2b(f"{p.name}:{p.stage}:{p.cores}:{len(p.ops)}:{p.summary()}".encode(), digest_size=8).digest(), "little") & 0x7FFFFFFFFFFFFFFF

def record_program(snaps: list, timings_ms: dict[str, float] | None = None) -> VizKernel:
  _ensure_hook()
  timings_ms = timings_ms or {}
  final = snaps[-1]
  stages = tuple(dict(name=p.stage, ms=round(timings_ms.get(p.stage, 0.0), 3), ops=len(p.ops),
                      text=_format_streams(p) if p.stage == "streams" else p.summary()) for p in snaps)
  binary = final.binary
  pid = binary.pid if binary is not None else _offline_pid(final)
  image = binary.image if binary is not None else b""
  p_sel = next((p for p in snaps if p.stage == "select"), None)
  prec = None
  if p_sel is not None:
    from tinybh import precision
    prec = precision._analyze_kernel(p_sel).to_dict()
  stats = dict(stage_ms={k: round(v, 3) for k, v in timings_ms.items()}, compile_ms=round(sum(timings_ms.values()), 3), precision=prec)
  vk = VizKernel(pid, final.name, final.cores, binary.l1_end if binary else DATA_BASE, binary.ctrl if binary else 0, image,
                 (1 << final.cores) - 1 if final.cores > 0 else -1, getattr(final.grid, "cols", 14), getattr(final.grid, "rows", GRID_ROWS), stages, stats)
  _KERNELS[pid] = vk
  return vk

def record_raw_program(prog, *, grid=None, assembly=None, if_missing: bool = False) -> VizKernel | None:
  if if_missing and prog.pid in _KERNELS: return _KERNELS[prog.pid]
  _ensure_hook()
  g = grid or detect_grid()
  vk = VizKernel(prog.pid, prog.name or f"raw_{prog.pid & 0xfffff:05x}", prog.cores or g.workers, prog.l1_end, prog.ctrl, prog.image,
                 (1 << prog.cores) - 1 if prog.cores > 0 else -1, g.cols, g.rows, (), dict(compile_ms=0.0, stage_ms={}))
  _KERNELS[prog.pid] = vk
  return vk

def record_graph_precision(graph) -> None:
  if not VIZ or not getattr(graph, "_kernels", None): return
  from tinybh import precision
  _ensure_hook()
  inter_map = precision.graph_intermediate_outputs(graph)
  for pid, kp in graph._kernels.items():
    inter = inter_map.get(pid, ())
    vk = _KERNELS.get(pid) or (record_raw_program(kp.binary, grid=getattr(kp, "grid", None), if_missing=True) if getattr(kp, "binary", None) else None)
    if vk is None or (vk.stats.get("precision") is not None and not inter): continue
    pdict = precision._analyze_kernel(kp, intermediate_outputs=inter).to_dict()
    if inter: pdict["graph_intermediate_outputs"] = sorted(inter)
    prev = vk.stats.get("precision")
    if prev is None or (pdict["bits_off"], pdict["hazard_count"]) >= (prev.get("bits_off", 0.0), prev.get("hazard_count", 0)):
      vk.stats["precision"] = pdict

def record_event(device: str, kind: str, name: str, pid: int, cores: int, elapsed_us: float,
                 pmc_names: tuple[str, ...] = (), pmc_rows: bytes = b"", *, start_us: float = 0.0, queue: str = "compute"):
  if not VIZ: return
  _ensure_hook()
  _EVENTS.append(VizEvent(len(_EVENTS), device, kind, name, pid, cores, elapsed_us, pmc_names, pmc_rows, start_us, queue))

def capture(kernel_or_prog, *args, to="emit", **kwargs) -> VizKernel | None:
  from tinybh.helpers import Context
  with Context(VIZ=max(1, int(VIZ.value))):
    p = kernel_or_prog.lower(*args, to=to, **kwargs) if hasattr(kernel_or_prog, "lower") else kernel_or_prog
  return _KERNELS.get(p.binary.pid if getattr(p, "binary", None) is not None else _offline_pid(p))

@lru_cache(maxsize=256)
def _worker_mask(active: int, n: int): return np.fromiter((active >> i & 1 for i in range(n)), dtype=bool)

def _pmc_metrics(ev: VizEvent, vk: VizKernel | None = None, *, per_worker: bool = False) -> dict[str, Any]:
  if not ev.pmc_rows or not ev.pmc_names: return {}
  cols = {name: i for i, name in enumerate(ev.pmc_names)}
  rows = np.frombuffer(ev.pmc_rows, dtype="<u4").reshape(-1, pmc.row_bytes(ev.pmc_names) // 4)
  clock_col = pmc.clock_column(cols)
  clock = rows[:, cols[clock_col]]
  ids = np.flatnonzero(_worker_mask(vk.active if vk else -1, len(rows)) & (clock != 0) & (rows[:, -1] != 0))
  if not ids.size: return {}
  ticks = clock[ids].tolist()
  low, high = min(ticks), max(ticks)
  out: dict[str, Any] = dict(cyc_min=low, cyc_med=int(statistics.median(ticks)), cyc_max=high,
                             skew=round(high / low, 2) if low else 1.0, cycles=dict(zip(ids.tolist(), ticks)))
  totals = rows[ids].sum(axis=0, dtype=np.uint64).tolist()
  for name, cidx in cols.items():
    if not name.endswith("_CYCLES") and (ref := pmc.reference(name)) in cols and (denom := totals[cols[ref]]):
      if short := pmc.SHORT.get(name): out[short] = round(100.0 * totals[cidx] / denom, 1)
  if per_worker:
    out["workers"] = {
      wid: {"cycles": int(rows[wid, cols[clock_col]]),
            **{pmc.SHORT.get(n, n): round(100.0 * int(rows[wid, ci]) / d, 1)
               for n, ci in cols.items() if not n.endswith("_CYCLES") and (r := pmc.reference(n)) in cols and (d := int(rows[wid, cols[r]]))}}
      for wid in ids.tolist()
    }
  return out

def _diagnose(m: dict[str, Any]) -> str:
  if not m: return ""
  fpu, sfpu, pack, unp, wait = m.get("FPU", 0), m.get("SFPU", 0), m.get("pack", 0), max(m.get("unpackA", 0), m.get("unpackB", 0)), max(m.get("waitA", 0), m.get("waitB", 0))
  notes = []
  if fpu >= 70: notes.append(f"FPU-bound ({fpu}%)")
  elif sfpu >= 65: notes.append(f"SFPU-bound ({sfpu}%)")
  elif wait >= 25: notes.append(f"Src wait stall ({wait}%)")
  elif pack >= 60 and max(fpu, sfpu) < 40: notes.append(f"Pack-bound ({pack}%)")
  elif unp >= 60 and max(fpu, sfpu) < 40: notes.append(f"Unpack-bound ({unp}%)")
  elif max(fpu, sfpu, unp, pack) < 25: notes.append("DMA/sync/launch-bound")
  if m.get("skew", 1.0) >= 1.25: notes.append(f"worker skew {m['skew']}x")
  return " · ".join(notes) or "balanced"

def _group_rows(data: dict[str, Any], target: str | None = None, *, per_worker: bool = False) -> list[dict[str, Any]]:
  kernels, events = data.get("kernels", {}), data.get("events", [])
  groups: dict[tuple[str, str, int], list[VizEvent]] = collections.defaultdict(list)
  for e in events: groups[e.kind, e.name, e.pid].append(e)
  for pid, vk in kernels.items():
    groups.setdefault(("exec", vk.name, pid), [])
  rows = []
  for (kind, name, pid), evs in groups.items():
    vk = kernels.get(pid)
    times = [e.elapsed_us for e in evs]
    samples = [m for e in evs if (m := _pmc_metrics(e, vk, per_worker=per_worker))]
    metrics: dict[str, Any] = {}
    if samples:
      for k in pmc.SHORT.values():
        if vals := [m[k] for m in samples if k in m]: metrics[k] = round(statistics.mean(vals), 1)
      for k, fn in (("cyc_min", min), ("cyc_max", max), ("cyc_med", statistics.median), ("skew", max)):
        metrics[k] = fn(m[k] for m in samples)
      metrics["diagnosis"] = _diagnose(metrics)
    rows.append(dict(
      kind=kind, pid=pid, name=name, runs=len(evs), cores=vk.cores if vk else (evs[0].cores if evs else 0),
      active=vk.active.bit_count() if vk and vk.active >= 0 else (evs[0].cores if evs else 0),
      min_us=min(times) if times else None, max_us=max(times) if times else None,
      avg_us=(sum(times) / len(times)) if times else None, tot_us=sum(times) if times else 0.0,
      compile_ms=vk.stats.get("compile_ms") if vk and vk.stats else None, pmc=metrics,
      cycles=samples[-1]["cycles"] if samples else {}, workers=samples[-1].get("workers", {}) if samples else {},
      binary=len(vk.image) if vk else 0, l1_kib=round((vk.l1_end - DATA_BASE) / 1024, 1) if vk else 0.0, vk=vk,
    ))
  rows.sort(key=lambda r: (-r["tot_us"], -(r["compile_ms"] or 0.0), r["name"]))
  if target: return rows[int(target) : int(target) + 1] if target.isdecimal() else [r for r in rows if target.lower() in r["name"].lower()]
  return rows

def render_overview(rows: list[dict[str, Any]]) -> str:
  if not rows: return "VIZ trace is empty"
  tot = sum(r["tot_us"] for r in rows) or 1.0
  cols = [k for k in (*pmc.SHORT.values(), "skew") if any(k in r["pmc"] for r in rows)]
  w = max(6, min(32, max(len(r["name"]) for r in rows)))
  hdr = f" #  {'kernel':{w}}    pid runs   c    comp      avg      tot     %    L1  bytes   prec" + "".join(f" {k:>6}" for k in cols)
  out = [hdr] if any(r["runs"] for r in rows) else ["Offline compiler trace (no silicon runs)", hdr]
  for i, r in enumerate(rows):
    p = r["vk"].stats.get("precision") if (r["vk"] and r["vk"].stats) else None
    prec = f"{p['bits_off']:.1f}b{'!' if p.get('hazard_count', 0) > 0 else ''}" if p else "-"
    comp = f"{r['compile_ms']:5.1f}ms" if r["compile_ms"] is not None else "      -"
    pct = f"{100 * r['tot_us'] / tot:5.1f}" if r["runs"] else "    -"
    code = f"{r['binary']:6}{'!' if r['binary'] > PROG_MAX_BYTES else ' '}"
    out.append(f"{i:2}  {r['name'][:w]:{w}}  {r['pid'] & 0xfffff:05x} {r['runs']:4} {r['active']:3} {comp} {_time(r['avg_us']):>8} {_time(r['tot_us'] if r['runs'] else None):>8} {pct} {r['l1_kib']:4.0f}K {code} {prec:>6}" + "".join(f" {r['pmc'].get(k, '-'):>6}" for k in cols))
  return "\n".join(out)

def render_detail(row: dict[str, Any], *, stage: str | None = None, diff: bool = False, show_precision: bool = False,
                  asm_filter: str | None = None, show_workers: bool = False, grid: bool = False) -> str:
  v, m, cycles = row["vk"], row["pmc"], row["cycles"]
  out = [f"{row['name']}  {row['runs']} runs  avg {_time(row['avg_us'])}  range {_time(row['min_us'])}..{_time(row['max_us'])}" if row["runs"] else f"{row['name']}  offline build"]
  if v:
    out.append(f"{row['active']}/{v.cores} workers  binary {len(v.image)} B  ctrl {v.ctrl} B  L1 peak {row['l1_kib']} KiB" + (f"  compile {v.stats.get('compile_ms', 0):.2f} ms" if v.stats else ""))
    if v.stats and v.stats.get("stage_ms"): out.append("passes  " + "  ".join(f"{k}={ms:.2f}ms" for k, ms in v.stats["stage_ms"].items()))
    if v.stats and (prec := v.stats.get("precision")):
      out.append(f"precision  bits_off={prec['bits_off']:.2f}b  avoidable_err={prec['avoidable_err']:.3e}  hazards={prec['hazard_count']}")
      for o in prec.get("ops", ()):
        if show_precision or o["bits_off"] > 0 or any(q["severity"] == "hazard" for q in o.get("quirks", ())):
          qstr = f" [{', '.join(q['code'] for q in o['quirks'])}]" if o.get("quirks") else ""
          tag = f"{o['bits_off']:.2f}b off" if o["bits_off"] > 0 else "hw-max"
          out.append(f"  #{o['op_id']:<3d} {o['unit']:<6s} {o['kind']:<34s} {tag:<10s}{qstr} @ {o.get('short_origin') or o.get('origin', '')}")
  if m:
    out.append("  ".join(f"{k}={m[k]}%" for k in pmc.SHORT.values() if k in m))
    out.append(f"cycles  min {m['cyc_min']:,}  median {m['cyc_med']:,}  max {m['cyc_max']:,}  skew {m['skew']}x  ({m.get('diagnosis', '')})")
    nrows = v.grid_rows if v else GRID_ROWS
    if grid:
      ncols = v.grid_cols if v else (max((i // nrows for i in cycles), default=detect_grid().cols - 1) + 1)
      out.extend("".join(f"{cycles.get(x * nrows + y, '.'):>8}" for x in range(ncols)) for y in range(nrows))
    elif show_workers and cycles:
      out.extend(f"  w{i:3} ({i // nrows:2},{i % nrows})  {cycles[i]:9,d} cycles" for i in sorted(cycles, key=cycles.get, reverse=True))
  if v and v.stages:
    chosen = v.stages if stage == "all" else [s for s in v.stages if s["name"] == stage] if stage else [v.stages[0]]
    prev = None
    for s in chosen:
      out.append(f"\n[Stage: {s['name']} ({s['ms']:.2f} ms, {s['ops']} ops)]")
      out.append(("\n".join(difflib.unified_diff(prev.splitlines(), s["text"].splitlines(), "prev", s["name"], lineterm="")) or "  (unchanged)") if diff and prev is not None else s["text"])
      prev = s["text"]
  if v and v.image and asm_filter is not None:
    for tab in disassemble(v.image):
      if asm_filter.lower() in tab["name"].lower(): out.extend((f"\n[{tab['name']}]", tab["src"]))
  return "\n".join(out)

def build_payload(data: dict[str, Any]) -> dict[str, Any]:
  rows, events, kernels_map = _group_rows(data, per_worker=True), data.get("events", []), data.get("kernels", {})
  base_us = min((e.start_us for e in events if e.start_us > 0), default=0.0)
  out_events, cursor = [], 0.0
  for e in events:
    st = (e.start_us - base_us) if e.start_us > 0 else cursor
    cursor = max(cursor, st + e.elapsed_us)
    out_events.append(dict(idx=e.idx, device=e.device, kind=e.kind, queue=getattr(e, "queue", "compute"), name=e.name,
                           pid=f"{e.pid:x}", cores=e.cores, start_us=round(st, 3), elapsed_us=round(e.elapsed_us, 3),
                           pmc=_pmc_metrics(e, kernels_map.get(e.pid)) if e.pmc_rows else {}))
  out_kernels = [
    dict(pid=f"{r['pid']:x}", pid_short=f"{r['pid'] & 0xfffff:05x}", name=r["name"], kind=r["kind"], runs=r["runs"], cores=r["cores"],
         active=r["active"], grid_cols=vk.grid_cols if (vk := r["vk"]) else 14, grid_rows=vk.grid_rows if vk else GRID_ROWS,
         min_us=round(r["min_us"], 3) if r["min_us"] is not None else None, avg_us=round(r["avg_us"], 3) if r["avg_us"] is not None else None,
         max_us=round(r["max_us"], 3) if r["max_us"] is not None else None, tot_us=round(r["tot_us"], 3), binary=r["binary"],
         ctrl=vk.ctrl if vk else 0, l1_kib=r["l1_kib"], compile_ms=r["compile_ms"], stages=list(vk.stages) if vk else [],
         precision=vk.stats.get("precision") if vk and vk.stats else None, pmc=r["pmc"],
         cycles={str(k): v for k, v in r["cycles"].items()}, workers={str(k): v for k, v in r["workers"].items()},
         disasm=disassemble(vk.image) if (vk and vk.image) else [])
    for r in rows
  ]
  return dict(
    meta=dict(level=data.get("level", 1), offline=not events, has_pmc=any(bool(r["pmc"]) for r in rows),
              has_x280=bool(data.get("x280")),
              total_us=round(sum(e.elapsed_us for e in events), 3), total_compile_ms=round(sum((r["compile_ms"] or 0.0) for r in rows), 3),
              kernel_count=len(out_kernels), event_count=len(out_events), pmc_short=list(pmc.SHORT.values())),
    kernels=out_kernels, events=out_events, x280=data.get("x280", {}),
  )

def render_x280(data: dict[str, Any]) -> str:
  x280 = data.get("x280") or {}
  if not x280: return "No X280 hardware profile data in trace (run with VIZ=1..3 on X280)"
  lines: list[str] = []
  for dev, info in x280.items():
    st = info.get("stats") or {}
    lines.append(f"=== X280 Hardware Profile ({dev}) ===")
    if st:
      lines.append(f"  clock={st.get('khz', 0)/1000:.1f} MHz  workers={st.get('n_workers', 0)}  "
                   f"exec={st.get('cp_exec_count', 0)} ({st.get('cp_launch_us', 0):.1f}us launch, {st.get('cp_code_us', 0):.1f}us code, {st.get('cp_wait_us', 0):.1f}us wait)  "
                   f"dma={st.get('dma_copy_count', 0)} ({st.get('dma_bytes', 0)/1e6:.2f} MB)  "
                   f"cpu_calls={st.get('cpu_call_count', 0)} ({st.get('cpu_call_us', 0):.1f}us)")
    for oob in info.get("oob") or ():
      sm = oob.get("summary") or {}
      lines.append(f"\n  [OOB Trace: {oob.get('name', 'run')}] mode={sm.get('mode')}  tiles={sm.get('n_tiles')}  "
                   f"{sm.get('rate_khz', 0):.1f} kSamp/s ({sm.get('per_tile_khz', 0):.1f} kHz/tile, {sm.get('samples_total', 0)} samples in {sm.get('duration_us', 0):.1f}us)")
      if "fpu_pct" in sm:
        lines.append(f"    live FPU={sm['fpu_pct']:.1f}%  stall={sm.get('stall_pct', 0):.1f}%  "
                     f"NoC0 rd={sm.get('noc0_rd_kib', 0):.1f} KiB ({sm.get('noc0_rd_gbps', 0):.2f} GB/s)  "
                     f"NoC1 wr={sm.get('noc1_wr_kib', 0):.1f} KiB ({sm.get('noc1_wr_gbps', 0):.2f} GB/s)")
      for rname, hs in (oob.get("hotspots") or {}).items():
        if hs:
          top_s = "  |  ".join(f"{h['pct']:4.1f}% {h['asm']}" for h in hs[:3])
          lines.append(f"    {rname:6s}: {top_s}")
      for b in (oob.get("timeseries") or ()):
        lines.append(f"    [{b['t0_us']:6.1f}..{b['t1_us']:6.1f}us] FPU={b['fpu_pct']:5.1f}% stall={b['stall_pct']:5.1f}% "
                     f"NoC0_rd={b['noc0_rd_kib']:6.1f}K NoC1_wr={b['noc1_wr_kib']:5.1f}K T1={b['trisc1_pc']}")
  return "\n".join(lines)

def _ui_html() -> str: return Path(__file__).with_name("viz_ui.html").read_text(encoding="utf-8")

def render_html(data: dict[str, Any]) -> str:
  return _ui_html().replace("__TINYBH_VIZ_DATA__", json.dumps(build_payload(data), separators=(",", ":")).replace("</", "<\\/"))

def serve(trace_path: str | Path | None = None, *, host: str = "127.0.0.1", port: int = 8000):
  path = Path(trace_path or viz_path())
  class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): pass
    def _send(self, body: bytes, ctype: str, code: int = 200):
      self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
      self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
      if self.path in ("/", "/index.html"): self._send(_ui_html().replace("__TINYBH_VIZ_DATA__", "null").encode(), "text/html; charset=utf-8")
      elif self.path.startswith("/api/trace"):
        if not path.exists(): return self._send(json.dumps({"error": f"trace not found: {path}"}).encode(), "application/json", 404)
        self._send(json.dumps(build_payload(load(path)), separators=(",", ":")).encode(), "application/json; charset=utf-8")
      else: self._send(b"not found", "text/plain", 404)
  srv = ThreadingHTTPServer((host, port), Handler)
  print(f"Blackhole VIZ listening on http://{host}:{port}  (trace: {path})", file=sys.stderr)
  try: srv.serve_forever()
  except KeyboardInterrupt: pass
  finally: srv.server_close()

def main(argv=None):
  p = argparse.ArgumentParser(description="Inspect a Blackhole VIZ trace")
  p.add_argument("target", nargs="?")
  p.add_argument("-f", "--file", default=viz_path())
  p.add_argument("--stage", choices=("trace", "select", "place", "streams", "emit", "all"))
  p.add_argument("--diff", action="store_true")
  p.add_argument("--precision", action="store_true")
  p.add_argument("--asm", nargs="?", const="", metavar="RISC")
  p.add_argument("--workers", action="store_true")
  p.add_argument("--grid", action="store_true")
  p.add_argument("--x280", action="store_true")
  p.add_argument("--serve", action="store_true")
  p.add_argument("--host", default="127.0.0.1")
  p.add_argument("--port", type=int, default=8000)
  p.add_argument("--html", metavar="PATH")
  a = p.parse_args(argv)
  if a.serve: return serve(a.file, host=a.host, port=a.port)
  data = load(a.file)
  if a.html: Path(a.html).write_text(render_html(data), encoding="utf-8"); return print(f"wrote {a.html}")
  if a.x280: return print(render_x280(data))
  rows = _group_rows(data, a.target)
  if not a.target: return print(render_overview(rows))
  for r in rows: print(render_detail(r, stage=a.stage, diff=a.diff, show_precision=a.precision, asm_filter=a.asm, show_workers=a.workers, grid=a.grid))

if __name__ == "__main__": main()
