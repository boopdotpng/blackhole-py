"""Offline and on-device Blackhole VIZ (lowering stages, RISC-V disasm, precision, and zero-impact X280 OOB profiling)."""
from __future__ import annotations
import argparse, atexit, collections, difflib, errno, hashlib, json, os, pickle, statistics, sys
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from tinybh.helpers import VIZ
from tinybh.runtime.abi import DATA_BASE, GRID_ROWS, PROG_MAX_BYTES
from tinybh.runtime.grid import detect_grid
from tinybh.tools.disasm import PC_CATEGORIES, annotate_listing, disassemble, disassemble_folded

DEFAULT_VIZ_PATH = "/tmp/tinybh_viz.pkl"
ROLES = ("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2")


@dataclass(frozen=True, slots=True)
class VizKernel:
  """Recorded metadata, IR lowering stages, binary image, and precision/compile stats for one kernel."""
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
  """Single timed device launch or transfer event recorded in a VIZ trace."""
  idx: int
  device: str
  kind: str
  name: str
  pid: int
  cores: int
  elapsed_us: float
  oob: dict[str, Any] | None = None
  start_us: float = 0.0
  queue: str = "x280"


_KERNELS: dict[int, VizKernel] = {}
_EVENTS: list[VizEvent] = []
_X280: dict[str, dict[str, Any]] = {}
_REGISTERED = False


def viz_path() -> str:
  """Return the active VIZ trace output path from `VIZ_OUT` or `DEFAULT_VIZ_PATH`."""
  return os.getenv("VIZ_OUT", DEFAULT_VIZ_PATH)
def _time(us: float | None) -> str: return "-" if us is None else f"{us:.1f}us" if us < 1000 else f"{us / 1000:.2f}ms"


def _flush():
  if not (_EVENTS or _KERNELS or _X280): return
  path = viz_path()
  save(path)
  if not VIZ.value: return
  info = f"{sum(e.kind == 'exec' for e in _EVENTS)} launch(es), {_time(sum(e.elapsed_us for e in _EVENTS))}" if _EVENTS else f"{len(_KERNELS)} offline kernel(s)"
  if VIZ.value > 0 and (sys.stdout.isatty() or sys.stderr.isatty()):
    from tinybh.runtime.cluster import _cleanup
    _cleanup()
    host = os.getenv("VIZ_HOST", os.getenv("HOST", "0.0.0.0"))
    port = int(os.getenv("VIZ_PORT", os.getenv("PORT", "8000")))
    print(f"VIZ=1: {info} -> {path}", file=sys.stderr)
    serve(path, host=host, port=port)
  else:
    hint = "  (non-interactive; python3 -m tinybh.tools.viz --serve)" if VIZ.value > 0 else ""
    print(f"VIZ={VIZ.value}: {info} -> {path}{hint}", file=sys.stderr)


def save(path: str | Path):
  """Serialize the current in-memory VIZ kernels, events, and X280 stats to pickle file `path`."""
  p = Path(path)
  p.parent.mkdir(parents=True, exist_ok=True)
  with open(p, "wb") as f:
    pickle.dump({"version": 5, "kernels": dict(_KERNELS), "events": list(_EVENTS), "x280": dict(_X280)}, f)


def load(path: str | Path | None = None) -> dict[str, Any]:
  """Load a pickled VIZ trace from `path` (defaults to `viz_path()`)."""
  with open(path or viz_path(), "rb") as f: return pickle.load(f)


def _ensure_hook():
  global _REGISTERED
  if not _REGISTERED:
    _REGISTERED = True
    atexit.register(_flush)


def reset():
  """Clear all in-memory recorded VIZ kernels, events, and X280 snapshots."""
  _KERNELS.clear()
  _EVENTS.clear()
  _X280.clear()


def _format_streams(p) -> str:
  if p.streams is None: return p.summary(color=False)
  return "\n".join(x for r, s in enumerate(p.streams) for x in (f"=== {ROLES[r]} ({len(s)} ops) ===", *([f"  {o}" for o in s] or ["  (idle)"])))


def _offline_pid(p) -> int:
  return int.from_bytes(hashlib.blake2b(f"{p.name}:{p.stage}:{p.cores}:{len(p.ops)}:{p.summary(color=False)}".encode(), digest_size=8).digest(), "little") & 0x7FFFFFFFFFFFFFFF


def record_program(snaps: list, timings_ms: dict[str, float] | None = None) -> VizKernel:
  """Record lowering stage snapshots, pass timings, and precision audit for a compiled `KernelProgram`."""
  _ensure_hook()
  timings_ms = timings_ms or {}
  final = snaps[-1]
  stages = tuple(dict(name=p.stage, ms=round(timings_ms.get(p.stage, 0.0), 3), ops=len(p.ops), text=p.summary(color=False)) for p in snaps)
  binary = final.binary
  pid = binary.pid if binary is not None else _offline_pid(final)
  image = binary.image if binary is not None else b""
  p_sel = next((p for p in snaps if p.stage == "select"), None)
  prec = None
  if p_sel is not None:
    from tinybh.verify import precision
    prec = precision._analyze_kernel(p_sel).to_dict()
  stats = dict(stage_ms={k: round(v, 3) for k, v in timings_ms.items()}, compile_ms=round(sum(timings_ms.values()), 3), precision=prec)
  vk = VizKernel(pid, final.name, final.cores, binary.l1_end if binary else DATA_BASE, binary.ctrl if binary else 0, image,
                 (1 << final.cores) - 1 if final.cores > 0 else -1, getattr(final.grid, "cols", 14), getattr(final.grid, "rows", GRID_ROWS), stages, stats)
  _KERNELS[pid] = vk
  return vk


def record_raw_program(prog, *, grid=None, assembly=None, if_missing: bool = False) -> VizKernel | None:
  """Record a pre-packed raw `Program` binary in the VIZ kernel table."""
  if if_missing and prog.pid in _KERNELS: return _KERNELS[prog.pid]
  _ensure_hook()
  g = grid or detect_grid()
  vk = VizKernel(prog.pid, prog.name or f"raw_{prog.pid & 0xfffff:05x}", prog.cores or g.workers, prog.l1_end, prog.ctrl, prog.image,
                 (1 << prog.cores) - 1 if prog.cores > 0 else -1, g.cols, g.rows, (), dict(compile_ms=0.0, stage_ms={}))
  _KERNELS[prog.pid] = vk
  return vk


def record_graph_precision(graph) -> None:
  """Analyze cross-kernel intermediate outputs in `graph` and attach worst-case precision reports to VIZ kernels."""
  if not VIZ or not getattr(graph, "_kernels", None): return
  from tinybh.verify import precision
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
                 *, oob: dict[str, Any] | None = None, start_us: float = 0.0, queue: str = "x280"):
  """Append a timed execution or transfer `VizEvent` (with optional OOB profile) when `VIZ=1`."""
  if not VIZ: return
  _ensure_hook()
  _EVENTS.append(VizEvent(len(_EVENTS), device, kind, name, pid, cores, elapsed_us, oob, start_us, queue))


def record_x280(device: str, stats: dict[str, Any], ring: list[dict[str, Any]]):
  """Store the latest X280 dispatch statistics and profiler ring events for `device` when `VIZ=1`."""
  if not VIZ: return
  _ensure_hook()
  _X280[device] = {"stats": dict(stats), "ring": list(ring)}


def _fmt_op(p, o, *, color: bool = False, show_role: bool = True) -> str | None:
  from tinybh.compiler.ir import ROLES
  from tinybh.helpers import colored
  c = (lambda s, col: colored(s, col) if color and col else s)
  role_col = ("CYAN", "MAGENTA", "BLUE", "GREEN", "YELLOW")
  ind = "  " * len(o.scope)
  if o.kind == "SYNC":
    s = o.arg
    meta = [x for x in (f"sem{s.slot}" if s.via == "sem" else "L1 counter" if s.via else "", f"credits={s.credits}" if s.credits else "") if x]
    rsn = "" if s.reason == "dataflow" else f" {s.reason}"
    txt = f"{ROLES[s.src]} -> {ROLES[s.dst]}{rsn}" + (f" ({', '.join(meta)})" if meta else "")
    return f"      {c('SYNC  ', 'YELLOW')}  {ind}{c(txt, 'YELLOW')}" if show_role else f"  {ind}{c(f'SYNC {txt}', 'YELLOW')}"
  if o.kind == "RANGE":
    a = o.arg
    carry = f"  carry ({', '.join(f'{y}={x}' for x, y in zip(o.src, o.dst))})" if o.dst else ""
    test = f" while {a.test}" if a.test is not None else ""
    hdr = c(f"for {a.index} in {a.bound}{test}:", "MAGENTA")
    return f"  {c(f'{o.id:2}', 'BLACK')}  {c('LOOP  ', 'MAGENTA')}  {ind}{hdr}{carry}" if show_role else f"  {ind}{hdr}{carry}"
  if o.kind == "IF":
    hdr = c(f"if {o.arg.bound}:", "MAGENTA")
    return f"  {c(f'{o.id:2}', 'BLACK')}  {c('IF    ', 'MAGENTA')}  {ind}{hdr}" if show_role else f"  {ind}{hdr}"
  if o.kind == "ELSE":
    yld = f"  yield {', '.join(map(str, o.src))}" if o.src else ""
    return f"      {c('ELSE  ', 'MAGENTA')}  {ind}{c('else:', 'MAGENTA')}{yld}" if show_role else f"  {ind}{c('else:', 'MAGENTA')}{yld}"
  if o.kind == "END":
    if not (o.dst or o.src): return None
    rhs = f" ({', '.join(map(str, o.src))})" if o.src else ""
    lhs = f" -> {', '.join(map(str, o.dst))}" if o.dst else ""
    return f"      {c('END   ', 'BLACK')}  {ind}{c(f'end{rhs}{lhs}', 'BLACK')}" if show_role else f"  {ind}{c(f'end{rhs}{lhs}', 'BLACK')}"
  rtag = c(f"{ROLES[o.role]:6}", role_col[o.role]) if o.role is not None else "      "
  lhs = (", ".join(map(str, o.dst)) + " = ") if o.dst else ""
  args = ", ".join(map(str, o.src))
  arg = "" if o.arg is None else f" {o.arg}"
  if o.kind == "UNPACK":
    if arg.startswith(" unpack "): arg = arg[7:]
    if o.dst and o.dst[0].space in ("A", "B"): arg += f" -> Src{o.dst[0].space}"
    elif o.dst and o.dst[0].space == "Dst": arg += " -> Dst"
  elif o.kind == "PACK" and arg.startswith(" pack "): arg = arg[5:]
  if o.kind == "SFPU" and " SFPU instructions)" in arg: arg = arg.replace(" SFPU instructions)", " ops)")
  ring = ""
  if p.placement and o.dst and (slot := p.placement.get(o.dst[0].id)) is not None and ((o.dma and o.dst[0].space == "L1") or slot.depth > 1):
    ring = "  " + c(f"[{o.dst[0].space} depth={slot.depth}]", "BLACK")
  kind_col = "CYAN" if o.kind in ("DMA", "COMM") else "GREEN" if o.kind in ("FPU", "SFPU") else "BLUE" if o.kind == "UNPACK" else "YELLOW" if o.kind == "PACK" else None
  body = f"{lhs}{c(o.kind, kind_col)}({args}){c(arg, 'BLACK') if o.kind == 'DMA' else arg}{ring}"
  return f"  {c(f'{o.id:2}', 'BLACK')}  {rtag}  {ind}{body}" if show_role else f"  {ind}{body}"


def format_program(p, *, color: bool = True) -> str:
  """Format a compact summary of a `KernelProgram`'s ops, streams, ring depths, syncs, and loop notes."""
  from tinybh.compiler.ir import ROLES
  from tinybh.helpers import colored
  c = (lambda s, col: colored(s, col) if color and col else s)
  role_col = ("CYAN", "MAGENTA", "BLUE", "GREEN", "YELLOW")
  lines = [f"{c(p.name, 'WHITE')} ({p.cores}c, {p.stage})"]
  if p.stage == "streams" and p.streams is not None:
    for r, stream in enumerate(p.streams):
      lines.append(f"{c(f'[{ROLES[r]}]', role_col[r])} {c(f'({len(stream)} ops)', 'BLACK')}")
      if not stream: lines.append(c("  (idle)", "BLACK"))
      else:
        for o in stream:
          if (line := _fmt_op(p, o, color=color, show_role=False)) is not None: lines.append(line)
    return "\n".join(lines)
  for o in p.ops:
    if (line := _fmt_op(p, o, color=color, show_role=True)) is not None: lines.append(line)
  if p.lowering_notes:
    for n in p.lowering_notes: lines.append(c(f"  note: {n}", "YELLOW"))
  if p.notes:
    for o in p.ops:
      if o.kind != "RANGE": continue
      parts = [(ROLES[role], "; ".join(notes[o.id])) for role, notes in enumerate(p.notes) if o.id in notes]
      if parts:
        bound = o.arg.bound if o.arg.test is None else f"<= {o.arg.bound} while {o.arg.test}"
        lines.append(c(f"  loop #{o.id} ({bound}):", "BLACK"))
        for rname, txt in parts: lines.append(c(f"    {rname:6}  {txt}", "BLACK"))
  if p.binary and not color:
    lines.append(f"{len(p.binary.image)} B image, {p.binary.ctrl} B control, L1 through {p.binary.l1_end:#x}")
  return "\n".join(lines)


def dispatch_label(name: str, cores: int, p=None) -> str:
  """Format kernel name with dispatch suffix (`name_1`, `name_140`, or `name_14x10` for 2D `core.x`/`core.y` kernels)."""
  if cores <= 0: return name
  if p is not None and cores > 1:
    from tinybh.compiler.ir import _iter_vals
    found, seen = set(), set()
    def walk(v):
      if id(v) in seen: return
      seen.add(id(v))
      if v.op == "special" and isinstance(v.arg, str): found.add(v.arg)
      for s in v.src: walk(s)
    for o in (p.trace or p).ops:
      for r in (*o.src, *o.dst): walk(r.offset)
      for v in _iter_vals(o.arg): walk(v)
    if {"x", "y"} <= found:
      rows = min(cores, p.grid.rows)
      return f"{name}_{(cores + rows - 1) // rows}x{rows}"
  return f"{name}_{cores}"


def format_precision(p) -> str:
  """Format a colorized precision tag (`precision: 0.00b` / `precision: 16.00b off`) for `DEBUG` output."""
  from tinybh.helpers import colored
  prec = p.precision()
  if prec.hazards: return colored(f"precision: {prec.bits_off:.2f}b off ({len(prec.hazards)} hazard)", "RED")
  if prec.bits_off > 0: return colored(f"precision: {prec.bits_off:.2f}b off", "YELLOW")
  return colored(f"precision: {prec.bits_off:.2f}b", "GREEN")


def debug_print(p, *, runtime: bool = False) -> None:
  from tinybh.helpers import DEBUG, colored
  lvl, b = int(DEBUG.value), p.binary
  if b is None or (lvl == 1 and runtime): return
  print(f"{colored(f'{dispatch_label(p.name, p.cores, p):<22}', 'WHITE')}  {format_precision(p)}")
  if lvl == 2: print("\n".join(format_program(p, color=True).splitlines()[1:]))
  if lvl >= 3:
    from tinybh.tools.disasm import format_disasm
    print(format_disasm(b.image, color=True, fold_cfg=lvl < 4))


def trace_queue_start(queue) -> dict[Any, Any]:
  from tinybh.tools.oob import OobProfiler
  profs = {}
  for c in queue.cards:
    if c._x280_win is not None and any(op.card is c and op.kind == "exec" for op in queue.ops):
      if (prof := c._viz_oob) is None:
        c._viz_oob = prof = OobProfiler(c, mode="full", n_harts=3, noc_mode=2, live_pmc=True)
      prof.start()
      profs[c] = prof
  return profs


def trace_queue_finish(queue, oob_profs: dict[Any, Any]) -> None:
  from tinybh.helpers import colored
  from tinybh.runtime.abi import WALL_CLOCK_HZ
  oob_traces = {c: prof.stop() for c, prof in oob_profs.items()}
  if not queue._stamps: return
  for op, c, qidx in queue._stamps:
    mv = queue.slots[c].host.view(fmt="Q").mv
    t0, t1 = int(mv[qidx]), int(mv[qidx + 1])
    us = (t1 - t0) / WALL_CLOCK_HZ
    prog = op.payload[0] if op.kind == "exec" else None
    cores = (prog.cores or len(c.workers)) if prog is not None else 0
    if queue.debug:
      tstr = colored("    NULL", "BLACK") if c.name.startswith("NULL") else colored(
        f"{us / 1000:6.2f} ms" if us >= 1000 else f"{us:6.1f} us", "RED" if us >= 10_000 else "YELLOW" if us >= 1000 else "GREEN")
      if prog is not None:
        if (meta := queue._debug_meta.get(prog.pid)) is None:
          kp = queue._kernels.get(prog.pid)
          meta = queue._debug_meta[prog.pid] = (dispatch_label(op.name, cores, kp), format_precision(kp) if kp is not None else "")
        lbl, prec_s = meta
        print(f"{colored('***', 'BLACK')} {colored(f'{c.name:<4}', 'CYAN')}  {colored(f'{lbl:<22}', 'WHITE')}  {tstr}{f'  {prec_s}' if prec_s else ''}")
      else: print(f"{colored('***', 'BLACK')} {colored(f'{c.name:<4}', 'CYAN')}  {colored(f'{op.name:<22}', 'BLACK')}  {tstr}")
    if queue.viz:
      if prog is not None: record_raw_program(prog, grid=c.grid, if_missing=True)
      oob_dict = None
      if prog is not None and c in oob_traces:
        tr = oob_traces[c]
        sub = tr.slice_time(t0 // 27, t1 // 27)
        oob_dict = (tr if sub.n_samples < 2 else sub).to_dict(prog=prog, per_worker=True)
      record_event(c.name, op.kind, op.name, prog.pid if prog else 0, cores, us, oob=oob_dict, start_us=t0 / WALL_CLOCK_HZ, queue="x280")
  if queue.viz:
    for c in queue.cards:
      if c._x280_win is not None: record_x280(c.name, c.x280_stats(), c.x280_profile(256))


def capture(kernel_or_prog, *args, to="emit", **kwargs) -> VizKernel | None:
  """Lower a kernel or `KernelProgram` under `Context(VIZ=1)` and return its recorded `VizKernel`."""
  from tinybh.helpers import Context
  with Context(VIZ=1):
    p = kernel_or_prog.lower(*args, to=to, **kwargs) if hasattr(kernel_or_prog, "lower") else kernel_or_prog
  return _KERNELS.get(p.binary.pid if getattr(p, "binary", None) is not None else _offline_pid(p))


def _aggregate_oob(evs: list[VizEvent]) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], list[dict[str, Any]], dict[int, int], dict[int, dict[str, Any]]]:
  oobs = [e.oob for e in evs if e.oob and e.oob.get("summary")]
  if not oobs: return {}, {}, {}, [], {}, {}
  sums = [o["summary"] for o in oobs]
  last_o, last_s = oobs[-1], sums[-1]
  agg: dict[str, Any] = {}
  for k in ("fpu_pct", "sfpu_pct", "unpack_pct", "pack_pct", "stall_pct", "l1_grant_pct",
            "noc0_rd_gbps", "noc1_wr_gbps", "noc0_rd_kib", "noc0_wr_kib",
            "noc1_rd_kib", "noc1_wr_kib", "rate_khz", "per_tile_khz"):
    vals = [s[k] for s in sums if k in s and s[k] is not None]
    if vals: agg[k] = round(statistics.mean(vals), 2 if k.endswith(("gbps", "per_tile_khz")) else 1)
  for k, fn in (("cyc_min", min), ("cyc_max", max), ("cyc_med", statistics.median), ("skew", max)):
    vals = [s[k] for s in sums if k in s]
    if vals: agg[k] = round(fn(vals), 2) if k == "skew" else int(fn(vals))
  for k in ("mode", "n_tiles", "samples_total", "samples_retained", "duration_us", "active_us", "diagnosis"):
    if k in last_s: agg[k] = last_s[k]
  cycles = {int(k): int(v) for k, v in (last_s.get("cycles") or {}).items()}
  workers = {int(k): v for k, v in (last_s.get("workers") or {}).items()}
  return agg, dict(last_o.get("hotspots") or {}), dict(last_o.get("pc_profile") or {}), list(last_o.get("timeseries") or []), cycles, workers


def _group_rows(data: dict[str, Any], target: str | None = None) -> list[dict[str, Any]]:
  kernels, events = data.get("kernels", {}), data.get("events", [])
  groups: dict[tuple[str, str, int], list[VizEvent]] = collections.defaultdict(list)
  for e in events: groups[e.kind, e.name, e.pid].append(e)
  for pid, vk in kernels.items():
    groups.setdefault(("exec", vk.name, pid), [])
  rows = []
  for (kind, name, pid), evs in groups.items():
    vk = kernels.get(pid)
    times = [e.elapsed_us for e in evs]
    prof, hotspots, pc_profile, timeseries, cycles, workers = _aggregate_oob(evs)
    rows.append(dict(
      kind=kind, pid=pid, name=name, runs=len(evs), cores=vk.cores if vk else (evs[0].cores if evs else 0),
      active=vk.active.bit_count() if vk and vk.active >= 0 else (evs[0].cores if evs else 0),
      min_us=min(times) if times else None, max_us=max(times) if times else None,
      avg_us=(sum(times) / len(times)) if times else None, tot_us=sum(times) if times else 0.0,
      compile_ms=vk.stats.get("compile_ms") if vk and vk.stats else None,
      profile=prof, hotspots=hotspots, pc_profile=pc_profile, timeseries=timeseries, cycles=cycles, workers=workers,
      binary=len(vk.image) if vk else 0, l1_kib=round((vk.l1_end - DATA_BASE) / 1024, 1) if vk else 0.0, vk=vk,
    ))
  rows.sort(key=lambda r: (-r["tot_us"], -(r["compile_ms"] or 0.0), r["name"]))
  if target: return rows[int(target) : int(target) + 1] if target.isdecimal() else [r for r in rows if target.lower() in r["name"].lower()]
  return rows


def render_overview(rows: list[dict[str, Any]], x280: dict[str, Any] | None = None) -> str:
  """Format a tabular CLI summary of grouped kernel runs, timings, L1/binary sizes, precision, and OOB metrics."""
  if not rows: return "VIZ trace is empty"
  tot = sum(r["tot_us"] for r in rows) or 1.0
  has_prof = any(r["profile"] for r in rows)
  w = max(6, min(32, max(len(r["name"]) for r in rows)))
  pcols = "   FPU%  SFPU%   UNP%  PACK%  NoC0R  NoC1W  skew" if has_prof else ""
  hdr = f" #  {'kernel':{w}}    pid runs   c    comp      avg      tot     %    L1  bytes   prec" + pcols
  out = [hdr] if any(r["runs"] for r in rows) else ["Offline compiler trace (no silicon runs)", hdr]
  for i, r in enumerate(rows):
    p = r["vk"].stats.get("precision") if (r["vk"] and r["vk"].stats) else None
    prec = f"{p['bits_off']:.1f}b{'!' if p.get('hazard_count', 0) > 0 else ''}" if p else "-"
    comp = f"{r['compile_ms']:5.1f}ms" if r["compile_ms"] is not None else "      -"
    pct = f"{100 * r['tot_us'] / tot:5.1f}" if r["runs"] else "    -"
    code = f"{r['binary']:6}{'!' if r['binary'] > PROG_MAX_BYTES else ' '}"
    pstr = ""
    if has_prof:
      pr = r["profile"]
      if pr:
        fpu = f"{pr['fpu_pct']:5.1f}%" if "fpu_pct" in pr else "     -"
        sfp = f"{pr['sfpu_pct']:5.1f}%" if "sfpu_pct" in pr else "     -"
        unp = f"{pr['unpack_pct']:5.1f}%" if "unpack_pct" in pr else "     -"
        pck = f"{pr['pack_pct']:5.1f}%" if "pack_pct" in pr else "     -"
        n0 = f"{pr.get('noc0_rd_gbps', 0):5.1f}G" if "noc0_rd_gbps" in pr else "     -"
        n1 = f"{pr.get('noc1_wr_gbps', 0):5.1f}G" if "noc1_wr_gbps" in pr else "     -"
        sk = f"{pr['skew']:4.2f}x" if "skew" in pr else "    -"
        pstr = f" {fpu} {sfp} {unp} {pck} {n0} {n1} {sk}"
      else:
        pstr = "      -      -      -      -      -      -     -"
    out.append(f"{i:2}  {r['name'][:w]:{w}}  {r['pid'] & 0xfffff:05x} {r['runs']:4} {r['active']:3} {comp} {_time(r['avg_us']):>8} {_time(r['tot_us'] if r['runs'] else None):>8} {pct} {r['l1_kib']:4.0f}K {code} {prec:>6}{pstr}")
  if x280:
    for dev, info in x280.items():
      st = info.get("stats") or {}
      if st:
        out.append(f"\nX280 ({dev}): {st.get('khz', 0) / 1000:.0f} MHz · {st.get('n_workers', 0)}w · "
                   f"exec={st.get('cp_exec_count', 0)} (launch {_time(st.get('cp_launch_us'))}, code {_time(st.get('cp_code_us'))}, wait {_time(st.get('cp_wait_us'))}) · "
                   f"dma={st.get('dma_copy_count', 0)} ({st.get('dma_bytes', 0) / 1e6:.1f} MB) · "
                   f"cpu_calls={st.get('cpu_call_count', 0)} ({_time(st.get('cpu_call_us'))})")
  return "\n".join(out)


def render_detail(row: dict[str, Any], *, stage: str | None = None, diff: bool = False, show_precision: bool = False,
                  asm_filter: str | None = None, hot_only: bool = False, show_workers: bool = False, grid: bool = False) -> str:
  """Format detailed CLI inspection output for one kernel row (stages, precision, OOB hotspots, workers, and disasm)."""
  v, pr, workers = row["vk"], row["profile"], row["workers"]
  pc_prof = row.get("pc_profile") or {}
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
  if pr:
    sfp_s = f"  SFPU={pr['sfpu_pct']:.1f}%" if "sfpu_pct" in pr else ""
    fpu_s = (f"FPU={pr['fpu_pct']:.1f}%{sfp_s}  UNP={pr.get('unpack_pct', 0):.1f}%  "
             f"PACK={pr.get('pack_pct', 0):.1f}%  stall={pr.get('stall_pct', 0):.1f}%") if "fpu_pct" in pr else ""
    noc_s = f"NoC0_rd={pr.get('noc0_rd_kib', 0):.1f}KiB ({pr.get('noc0_rd_gbps', 0):.1f}GB/s)  NoC1_wr={pr.get('noc1_wr_kib', 0):.1f}KiB ({pr.get('noc1_wr_gbps', 0):.1f}GB/s)"
    out.append(f"OOB profile  {fpu_s}  {noc_s}  [{pr.get('rate_khz', 0):.0f} kSamp/s, {pr.get('per_tile_khz', 0):.1f} kHz/tile]")
    if "cyc_max" in pr:
      out.append(f"cycles  min {pr['cyc_min']:,}  median {pr['cyc_med']:,}  max {pr['cyc_max']:,}  skew {pr['skew']}x  ({pr.get('diagnosis', '')})")
    if pc_prof:
      out.append("\n[Per-RISC Activity Breakdown]")
      for rname in ROLES:
        rp = pc_prof.get(rname)
        if not rp or not rp.get("total"): continue
        cats = rp.get("cats") or {}
        cat_s = "  ".join(f"{c}={cats[c]:.1f}%" for c in PC_CATEGORIES if cats.get(c, 0) > 0)
        extra = ""
        top_lp = rp["loops"][0] if rp.get("loops") else None
        top_fw = rp["fw"][0] if rp.get("fw") else None
        if top_lp and (not top_fw or top_lp["pct"] >= top_fw["pct"]):
          extra = f"  |  hot loop: {top_lp['range']} {top_lp['pct']:.1f}% ({top_lp['desc']})"
        elif rp.get("fw"):
          fws = ", ".join(f"{f['sym']} {f['pct']:.1f}%" for f in rp["fw"][:2])
          extra = f"  |  fw: {fws}"
        out.append(f"  {rname:6s}: {cat_s}{extra}")
    if hs := row["hotspots"]:
      out.append("\n[Live 5-RISC PC Hotspots]")
      for rname in ROLES:
        if entries := hs.get(rname):
          top_s = "  |  ".join(f"{h['pct']:4.1f}% {h['asm']}" for h in entries[:3])
          out.append(f"  {rname:6s}: {top_s}")
    if ts := row["timeseries"]:
      out.append("\n[Phase Time-Series (Tile 0)]")
      for b in ts:
        out.append(f"  [{b['t0_us']:6.1f}..{b['t1_us']:6.1f}us]  FPU={b['fpu_pct']:5.1f}%  UNP={b.get('unpack_pct', 0):5.1f}%  PACK={b.get('pack_pct', 0):4.1f}%  stall={b.get('stall_pct', 0):5.1f}%  NoC0_rd={b['noc0_rd_kib']:6.1f}K  NoC1_wr={b['noc1_wr_kib']:5.1f}K  TRISC1={b['trisc1_pc']}")
    nrows = v.grid_rows if v else GRID_ROWS
    if grid and workers:
      ncols = v.grid_cols if v else (max((i // nrows for i in workers), default=detect_grid().cols - 1) + 1)
      out.append(f"\n[Worker FPU% Grid ({ncols}x{nrows})]")
      out.extend("".join(f"{workers[i]['fpu_pct']:6.1f}%" if (i := x * nrows + y) in workers else "      ." for x in range(ncols)) for y in range(nrows))
    elif show_workers and workers:
      out.append("\n[Per-Worker Live Metrics]")
      for wid in sorted(workers, key=lambda i: workers[i]["cycles"], reverse=True):
        wm = workers[wid]
        sfp_w = f"  SFPU={wm['sfpu_pct']:5.1f}%" if "sfpu_pct" in wm else ""
        out.append(f"  w{wid:3} ({wid // nrows:2},{wid % nrows})  {wm['cycles']:9,d} cyc  FPU={wm['fpu_pct']:5.1f}%{sfp_w}  UNP={wm.get('unpack_pct', 0):5.1f}%  PACK={wm.get('pack_pct', 0):4.1f}%  NoC0_rd={wm['noc0_rd_kib']:6.1f}K  NoC1_wr={wm['noc1_wr_kib']:5.1f}K")
  if v and v.stages:
    chosen = v.stages if stage == "all" else [s for s in v.stages if s["name"] == stage] if stage else [v.stages[0]]
    prev = None
    for s in chosen:
      out.append(f"\n[Stage: {s['name']} ({s['ms']:.2f} ms, {s['ops']} ops)]")
      out.append(("\n".join(difflib.unified_diff(prev.splitlines(), s["text"].splitlines(), "prev", s["name"], lineterm="")) or "  (unchanged)") if diff and prev is not None else s["text"])
      prev = s["text"]
  if v and v.image and asm_filter is not None:
    for tab in disassemble(v.image):
      if asm_filter.lower() in tab["name"].lower():
        rkey = tab["name"].split()[0]
        src = annotate_listing(tab["src"], pc_prof.get(rkey), hot_only=hot_only) if rkey in ROLES else tab["src"]
        out.extend((f"\n[{tab['name']}]", src))
  return "\n".join(out)


def build_payload(data: dict[str, Any]) -> dict[str, Any]:
  """Convert a loaded VIZ trace dictionary into the JSON-serializable payload consumed by the web UI."""
  rows, events = _group_rows(data), data.get("events", [])
  base_us = min((e.start_us for e in events if e.start_us > 0), default=0.0)
  out_events, cursor = [], 0.0
  for e in events:
    st = (e.start_us - base_us) if e.start_us > 0 else cursor
    cursor = max(cursor, st + e.elapsed_us)
    out_events.append(dict(
      idx=e.idx, device=e.device, kind=e.kind, queue=getattr(e, "queue", "compute"), name=e.name,
      pid=f"{e.pid:x}", cores=e.cores, start_us=round(st, 3), elapsed_us=round(e.elapsed_us, 3),
      profile=(e.oob or {}).get("summary", {}),
    ))
  out_kernels = [
    dict(
      pid=f"{r['pid']:x}", pid_short=f"{r['pid'] & 0xfffff:05x}", name=r["name"], kind=r["kind"], runs=r["runs"], cores=r["cores"],
      active=r["active"], grid_cols=vk.grid_cols if (vk := r["vk"]) else 14, grid_rows=vk.grid_rows if vk else GRID_ROWS,
      min_us=round(r["min_us"], 3) if r["min_us"] is not None else None, avg_us=round(r["avg_us"], 3) if r["avg_us"] is not None else None,
      max_us=round(r["max_us"], 3) if r["max_us"] is not None else None, tot_us=round(r["tot_us"], 3), binary=r["binary"],
      ctrl=vk.ctrl if vk else 0, l1_kib=r["l1_kib"], compile_ms=r["compile_ms"], stages=list(vk.stages) if vk else [],
      precision=vk.stats.get("precision") if vk and vk.stats else None,
      profile=r["profile"], hotspots=r["hotspots"], pc_profile=r["pc_profile"], timeseries=r["timeseries"],
      cycles={str(k): v for k, v in r["cycles"].items()}, workers={str(k): v for k, v in r["workers"].items()},
      disasm=disassemble_folded(vk.image) if (vk and vk.image) else [],
    )
    for r in rows
  ]
  return dict(
    meta=dict(
      offline=not events, has_profile=any(bool(r["profile"]) for r in rows), has_x280=bool(data.get("x280")),
      total_us=round(sum(e.elapsed_us for e in events), 3), total_compile_ms=round(sum((r["compile_ms"] or 0.0) for r in rows), 3),
      kernel_count=len(out_kernels), event_count=len(out_events),
    ),
    kernels=out_kernels, events=out_events, x280=data.get("x280", {}),
  )


def _ui_html() -> str: return Path(__file__).with_name("viz_ui.html").read_text(encoding="utf-8")


def render_html(data: dict[str, Any]) -> str:
  """Embed a loaded VIZ trace into a self-contained single-file HTML report."""
  return _ui_html().replace("__TINYBH_VIZ_DATA__", json.dumps(build_payload(data), separators=(",", ":")).replace("</", "<\\/"))


class _VizServer(ThreadingHTTPServer):
  allow_reuse_address = True
  daemon_threads = True


def serve(trace_path: str | Path | None = None, *, host: str = "0.0.0.0", port: int = 8000):
  """Start a local HTTP server serving the interactive VIZ UI and `/api/trace` JSON endpoint."""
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
  try: srv = _VizServer((host, port), Handler)
  except OSError as e:
    if e.errno == errno.EADDRINUSE:
      print(f"Blackhole VIZ: http://{host}:{port} is already in use (set PORT=<port> or VIZ_PORT=<port> to change)", file=sys.stderr)
      return
    raise
  print(f"Blackhole VIZ listening on http://{host}:{port}  (Ctrl-C to exit)", file=sys.stderr)
  try: srv.serve_forever()
  except KeyboardInterrupt: pass
  finally: srv.server_close()


def main(argv=None):
  """CLI entry point for inspecting, exporting HTML from, or serving a Blackhole VIZ trace."""
  p = argparse.ArgumentParser(description="Inspect a Blackhole VIZ trace")
  p.add_argument("target", nargs="?")
  p.add_argument("-f", "--file", default=viz_path())
  p.add_argument("--stage", choices=("trace", "select", "place", "streams", "emit", "all"))
  p.add_argument("--diff", action="store_true")
  p.add_argument("--precision", action="store_true")
  p.add_argument("--asm", nargs="?", const="", metavar="RISC")
  p.add_argument("--hot", action="store_true", help="with --asm, show only instructions with sampled hits")
  p.add_argument("--workers", action="store_true")
  p.add_argument("--grid", action="store_true")
  p.add_argument("--serve", action="store_true")
  p.add_argument("--host", default="0.0.0.0")
  p.add_argument("--port", type=int, default=8000)
  p.add_argument("--html", metavar="PATH")
  a = p.parse_args(argv)
  if a.serve: return serve(a.file, host=a.host, port=a.port)
  data = load(a.file)
  if a.html: Path(a.html).write_text(render_html(data), encoding="utf-8"); return print(f"wrote {a.html}")
  rows = _group_rows(data, a.target)
  if not a.target: return print(render_overview(rows, data.get("x280")))
  for r in rows: print(render_detail(r, stage=a.stage, diff=a.diff, show_precision=a.precision, asm_filter=a.asm, hot_only=a.hot, show_workers=a.workers, grid=a.grid))


if __name__ == "__main__": main()
