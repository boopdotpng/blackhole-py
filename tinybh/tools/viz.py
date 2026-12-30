"""Offline and on-device Blackhole VIZ (lowering stages, RISC-V disasm, precision, and zero-impact X280 OOB profiling)."""
from __future__ import annotations
import argparse, atexit, collections, difflib, errno, hashlib, json, os, pickle, statistics, sys
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from tinybh.helpers import DEBUG, VIZ, colored
from tinybh.runtime.abi import DATA_BASE, GRID_ROWS, PROG_MAX_BYTES, WALL_CLOCK_HZ
from tinybh.runtime.grid import P150
from tinybh.tools.disasm import PC_CATEGORIES, annotate_listing, disassemble, disassemble_folded, format_disasm

DEFAULT_VIZ_PATH = "/tmp/tinybh_viz.pkl"
ROLES = ("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2")
_ROLE_COL = ("CYAN", "MAGENTA", "BLUE", "GREEN", "YELLOW")


@dataclass(frozen=True, slots=True)
class VizKernel:
  pid: int; name: str; cores: int; l1_end: int; ctrl: int; image: bytes
  active: int = -1; grid_cols: int = 14; grid_rows: int = GRID_ROWS
  stages: tuple[dict[str, Any], ...] = (); stats: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VizEvent:
  idx: int; device: str; kind: str; name: str; pid: int; cores: int; elapsed_us: float
  oob: dict[str, Any] | None = None; start_us: float = 0.0; queue: str = "x280"


_KERNELS: dict[int, VizKernel] = {}
_EVENTS: list[VizEvent] = []
_X280: dict[str, dict[str, Any]] = {}
_REGISTERED = False

def viz_path() -> str: return os.getenv("VIZ_OUT", DEFAULT_VIZ_PATH)
def _time(us: float | None) -> str: return "-" if us is None else f"{us:.1f}us" if us < 1000 else f"{us / 1000:.2f}ms"
def _ensure_hook():
  global _REGISTERED
  if not _REGISTERED: _REGISTERED = True; atexit.register(_flush)

def reset(): _KERNELS.clear(); _EVENTS.clear(); _X280.clear()

def save(path: str | Path):
  p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
  with open(p, "wb") as f: pickle.dump({"version": 5, "kernels": dict(_KERNELS), "events": list(_EVENTS), "x280": dict(_X280)}, f)

def load(path: str | Path | None = None) -> dict[str, Any]:
  with open(path or viz_path(), "rb") as f: return pickle.load(f)

def _flush():
  if not (_EVENTS or _KERNELS or _X280): return
  path = viz_path(); save(path)
  if not VIZ.value: return
  info = f"{sum(e.kind == 'exec' for e in _EVENTS)} launch(es), {_time(sum(e.elapsed_us for e in _EVENTS))}" if _EVENTS else f"{len(_KERNELS)} offline kernel(s)"
  if VIZ.value > 0 and (sys.stdout.isatty() or sys.stderr.isatty()):
    from tinybh.runtime.card import _cleanup
    _cleanup()
    host, port = os.getenv("VIZ_HOST", os.getenv("HOST", "0.0.0.0")), int(os.getenv("VIZ_PORT", os.getenv("PORT", "8000")))
    print(f"VIZ=1: {info} -> {path}", file=sys.stderr)
    serve(path, host=host, port=port)
  else:
    print(f"VIZ={VIZ.value}: {info} -> {path}{'  (non-interactive; python3 -m tinybh.tools.viz --serve)' if VIZ.value > 0 else ''}", file=sys.stderr)

def _offline_pid(p) -> int:
  return int.from_bytes(hashlib.blake2b(f"{p.name}:{p.stage}:{p.cores}:{len(p.ops)}:{p.summary(color=False)}".encode(), digest_size=8).digest(), "little") & 0x7FFFFFFFFFFFFFFF

def record_program(snaps: list, timings_ms: dict[str, float] | None = None) -> VizKernel:
  _ensure_hook()
  timings_ms, final = timings_ms or {}, snaps[-1]
  stages = tuple(dict(name=p.stage, ms=round(timings_ms.get(p.stage, 0.0), 3), ops=len(p.ops), text=p.summary(color=False)) for p in snaps)
  binary = final.binary
  pid = binary.pid if binary is not None else _offline_pid(final)
  prec = None
  if (p_sel := next((p for p in snaps if p.stage == "select"), None)) is not None:
    from tinybh.verify import precision
    prec = precision._analyze_kernel(p_sel).to_dict()
  stats = dict(stage_ms={k: round(v, 3) for k, v in timings_ms.items()}, compile_ms=round(sum(timings_ms.values()), 3), precision=prec)
  vk = VizKernel(pid, final.name, final.cores, binary.l1_end if binary else DATA_BASE, binary.ctrl if binary else 0,
                 binary.image if binary else b"", (1 << final.cores) - 1 if final.cores > 0 else -1,
                 getattr(final.grid, "cols", 14), getattr(final.grid, "rows", GRID_ROWS), stages, stats)
  _KERNELS[pid] = vk
  return vk

def record_raw_program(prog, *, grid=None, if_missing: bool = False) -> VizKernel | None:
  if if_missing and prog.pid in _KERNELS: return _KERNELS[prog.pid]
  _ensure_hook()
  g = grid or P150
  vk = VizKernel(prog.pid, prog.name or f"raw_{prog.pid & 0xfffff:05x}", prog.cores or g.workers, prog.l1_end, prog.ctrl, prog.image,
                 (1 << prog.cores) - 1 if prog.cores > 0 else -1, g.cols, g.rows, (), dict(compile_ms=0.0, stage_ms={}))
  _KERNELS[prog.pid] = vk
  return vk

def record_graph_precision(graph) -> None:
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
  if VIZ: _ensure_hook(); _EVENTS.append(VizEvent(len(_EVENTS), device, kind, name, pid, cores, elapsed_us, oob, start_us, queue))

def record_x280(device: str, stats: dict[str, Any], ring: list[dict[str, Any]]):
  if VIZ: _ensure_hook(); _X280[device] = {"stats": dict(stats), "ring": list(ring)}

def _fmt_op(p, o, *, color: bool = False, show_role: bool = True) -> str | None:
  c = lambda s, col: colored(s, col) if color and col else s
  ind = "  " * len(o.scope)
  id_s, rtag = "", ""
  if o.kind == "SYNC":
    s = o.arg
    meta = [x for x in (f"sem{s.slot}" if s.via == "sem" else "L1 counter" if s.via else "", f"credits={s.credits}" if s.credits else "") if x]
    txt = f"{ROLES[s.src]} -> {ROLES[s.dst]}{'' if s.reason == 'dataflow' else ' ' + s.reason}" + (f" ({', '.join(meta)})" if meta else "")
    rtag, body = c("SYNC  ", "YELLOW"), c(txt if show_role else f"SYNC {txt}", "YELLOW")
  elif o.kind == "RANGE":
    a = o.arg
    carry = f"  carry ({', '.join(f'{y}={x}' for x, y in zip(o.src, o.dst))})" if o.dst else ""
    id_s, rtag = c(f"{o.id:2}", "BLACK"), c("LOOP  ", "MAGENTA")
    body = c(f"for {a.index} in {a.bound}{f' while {a.test}' if a.test is not None else ''}:", "MAGENTA") + carry
  elif o.kind == "IF": id_s, rtag, body = c(f"{o.id:2}", "BLACK"), c("IF    ", "MAGENTA"), c(f"if {o.arg.bound}:", "MAGENTA")
  elif o.kind == "ELSE": rtag, body = c("ELSE  ", "MAGENTA"), c("else:", "MAGENTA") + (f"  yield {', '.join(map(str, o.src))}" if o.src else "")
  elif o.kind == "END":
    if not (o.dst or o.src): return None
    rhs, lhs = (f" ({', '.join(map(str, o.src))})" if o.src else ""), (f" -> {', '.join(map(str, o.dst))}" if o.dst else "")
    rtag, body = c("END   ", "BLACK"), c(f"end{rhs}{lhs}", "BLACK")
  else:
    id_s, rtag = c(f"{o.id:2}", "BLACK"), (c(f"{ROLES[o.role]:6}", _ROLE_COL[o.role]) if o.role is not None else "      ")
    lhs, args, arg = (", ".join(map(str, o.dst)) + " = ") if o.dst else "", ", ".join(map(str, o.src)), "" if o.arg is None else f" {o.arg}"
    if o.kind == "UNPACK":
      arg = arg[7:] if arg.startswith(" unpack ") else arg
      if o.dst and o.dst[0].space in ("A", "B", "Dst"): arg += f" -> {'Src' if o.dst[0].space != 'Dst' else ''}{o.dst[0].space}"
    elif o.kind == "PACK" and arg.startswith(" pack "): arg = arg[5:]
    if o.kind == "SFPU": arg = arg.replace(" SFPU instructions)", " ops)")
    ring = ("  " + c(f"[{o.dst[0].space} depth={slot.depth}]", "BLACK")) if (
      p.placement and o.dst and (slot := p.placement.get(o.dst[0].id)) is not None and ((o.dma and o.dst[0].space == "L1") or slot.depth > 1)) else ""
    kcol = "CYAN" if o.kind in ("DMA", "COMM") else "GREEN" if o.kind in ("FPU", "SFPU") else "BLUE" if o.kind == "UNPACK" else "YELLOW" if o.kind == "PACK" else None
    body = f"{lhs}{c(o.kind, kcol)}({args}){c(arg, 'BLACK') if o.kind == 'DMA' else arg}{ring}"
  return f"  {id_s or '  '}  {rtag}  {ind}{body}" if show_role else f"  {ind}{body}"

def format_program(p, *, color: bool = True) -> str:
  c = lambda s, col: colored(s, col) if color and col else s
  lines = [f"{c(p.name, 'WHITE')} ({p.cores}c, {p.stage})"]
  if p.stage == "streams" and p.streams is not None:
    for r, stream in enumerate(p.streams):
      lines.append(f"{c(f'[{ROLES[r]}]', _ROLE_COL[r])} {c(f'({len(stream)} ops)', 'BLACK')}")
      lines.extend([l for o in stream if (l := _fmt_op(p, o, color=color, show_role=False)) is not None] or [c("  (idle)", "BLACK")])
    return "\n".join(lines)
  lines.extend(l for o in p.ops if (l := _fmt_op(p, o, color=color, show_role=True)) is not None)
  lines.extend(c(f"  note: {n}", "YELLOW") for n in p.lowering_notes)
  if p.notes:
    for o in p.ops:
      if o.kind == "RANGE" and (parts := [(ROLES[r], "; ".join(ns[o.id])) for r, ns in enumerate(p.notes) if o.id in ns]):
        bound = o.arg.bound if o.arg.test is None else f"<= {o.arg.bound} while {o.arg.test}"
        lines.extend([c(f"  loop #{o.id} ({bound}):", "BLACK"), *(c(f"    {rn:6}  {txt}", "BLACK") for rn, txt in parts)])
  if p.binary and not color: lines.append(f"{len(p.binary.image)} B image, {p.binary.ctrl} B control, L1 through {p.binary.l1_end:#x}")
  return "\n".join(lines)

def dispatch_label(name: str, cores: int, p=None) -> str:
  if cores <= 0: return name
  if p is not None and cores > 1:
    from tinybh.compiler.ir import _iter_vals
    vals = (v for o in (p.trace or p).ops for v in (*(r.offset for r in (*o.src, *o.dst)), *_iter_vals(o.arg)))
    if {"x", "y"} <= {u.arg for v in vals for u in v.walk() if u.op == "special" and isinstance(u.arg, str)}:
      rows = min(cores, p.grid.rows)
      return f"{name}_{(cores + rows - 1) // rows}x{rows}"
  return f"{name}_{cores}"

def format_precision(p) -> str:
  prec = p.precision()
  if prec.hazards: return colored(f"precision: {prec.bits_off:.2f}b off ({len(prec.hazards)} hazard)", "RED")
  return colored(f"precision: {prec.bits_off:.2f}b" + (" off" if prec.bits_off > 0 else ""), "YELLOW" if prec.bits_off > 0 else "GREEN")

def debug_print(p, *, runtime: bool = False) -> None:
  lvl, b = int(DEBUG.value), p.binary
  if b is None or (lvl == 1 and runtime): return
  print(f"{colored(f'{dispatch_label(p.name, p.cores, p):<22}', 'WHITE')}  {format_precision(p)}")
  if lvl == 2: print("\n".join(format_program(p, color=True).splitlines()[1:]))
  if lvl >= 3: print(format_disasm(b.image, color=True, fold_cfg=lvl < 4))

def trace_queue_start(queue) -> dict[Any, Any]:
  from tinybh.tools.oob import OobProfiler
  profs = {}
  for c in queue.cards:
    if c._x280_win is not None and any(op.card is c and op.kind == "exec" for op in queue.ops):
      if (prof := c._viz_oob) is None: c._viz_oob = prof = OobProfiler(c)
      profs[c] = prof.start()
  return profs

def trace_queue_finish(queue, oob_profs: dict[Any, Any]) -> None:
  oob_traces = {c: prof.stop() for c, prof in oob_profs.items()}
  for op, c, qidx in queue._stamps:
    mv = queue.slots[c].host.view(fmt="Q").mv
    t0, t1 = int(mv[qidx]), int(mv[qidx + 1])
    us, prog = (t1 - t0) / WALL_CLOCK_HZ, (op.payload[0] if op.kind == "exec" else None)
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
    from tinybh.tools.oob import x280_profile, x280_stats
    for c in queue.cards:
      if c._x280_win is not None: record_x280(c.name, x280_stats(c), x280_profile(c, 256))

def _aggregate_oob(evs: list[VizEvent]):
  oobs = [e.oob for e in evs if e.oob and e.oob.get("summary")]
  if not oobs: return {}, {}, {}, [], {}, {}
  sums, last_o = [o["summary"] for o in oobs], oobs[-1]
  last_s, agg = last_o["summary"], {}
  for k in ("fpu_pct", "sfpu_pct", "unpack_pct", "pack_pct", "stall_pct", "l1_grant_pct", "noc0_rd_gbps", "noc1_wr_gbps",
            "noc0_rd_kib", "noc0_wr_kib", "noc1_rd_kib", "noc1_wr_kib", "rate_khz", "per_tile_khz"):
    if vals := [s[k] for s in sums if s.get(k) is not None]: agg[k] = round(statistics.mean(vals), 2 if k.endswith(("gbps", "per_tile_khz")) else 1)
  for k, fn in (("cyc_min", min), ("cyc_max", max), ("cyc_med", statistics.median), ("skew", max)):
    if vals := [s[k] for s in sums if k in s]: agg[k] = round(fn(vals), 2) if k == "skew" else int(fn(vals))
  for k in ("mode", "n_tiles", "samples_total", "samples_retained", "duration_us", "active_us", "diagnosis"):
    if k in last_s: agg[k] = last_s[k]
  return (agg, dict(last_o.get("hotspots") or {}), dict(last_o.get("pc_profile") or {}), list(last_o.get("timeseries") or []),
          {int(k): int(v) for k, v in (last_s.get("cycles") or {}).items()}, {int(k): v for k, v in (last_s.get("workers") or {}).items()})

def _group_rows(data: dict[str, Any], target: str | None = None) -> list[dict[str, Any]]:
  kernels, groups = data.get("kernels", {}), collections.defaultdict(list)
  for e in data.get("events", []): groups[e.kind, e.name, e.pid].append(e)
  for pid, vk in kernels.items(): groups.setdefault(("exec", vk.name, pid), [])
  rows = []
  for (kind, name, pid), evs in groups.items():
    vk, times = kernels.get(pid), [e.elapsed_us for e in evs]
    prof, hotspots, pc_profile, timeseries, cycles, workers = _aggregate_oob(evs)
    rows.append(dict(
      kind=kind, pid=pid, name=name, runs=len(evs), cores=vk.cores if vk else (evs[0].cores if evs else 0),
      active=vk.active.bit_count() if vk and vk.active >= 0 else (evs[0].cores if evs else 0),
      min_us=min(times) if times else None, max_us=max(times) if times else None, avg_us=(sum(times) / len(times)) if times else None,
      tot_us=sum(times), compile_ms=vk.stats.get("compile_ms") if vk and vk.stats else None, profile=prof, hotspots=hotspots,
      pc_profile=pc_profile, timeseries=timeseries, cycles=cycles, workers=workers, binary=len(vk.image) if vk else 0,
      l1_kib=round((vk.l1_end - DATA_BASE) / 1024, 1) if vk else 0.0, vk=vk,
    ))
  rows.sort(key=lambda r: (-r["tot_us"], -(r["compile_ms"] or 0.0), r["name"]))
  if target: return rows[int(target):int(target) + 1] if target.isdecimal() else [r for r in rows if target.lower() in r["name"].lower()]
  return rows

def render_overview(rows: list[dict[str, Any]], x280: dict[str, Any] | None = None) -> str:
  if not rows: return "VIZ trace is empty"
  tot, has_prof, w = sum(r["tot_us"] for r in rows) or 1.0, any(r["profile"] for r in rows), max(6, min(32, max(len(r["name"]) for r in rows)))
  hdr = f" #  {'kernel':{w}}    pid runs   c    comp      avg      tot     %    L1  bytes   prec" + ("   FPU%  SFPU%   UNP%  PACK%  NoC0R  NoC1W  skew" if has_prof else "")
  out = [hdr] if any(r["runs"] for r in rows) else ["Offline compiler trace (no silicon runs)", hdr]
  pf = lambda pr, k, f, s: f"{pr[k]:{f}}{s}" if k in pr else f"{'-':>{len(f'{0:{f}}{s}')}}"
  for i, r in enumerate(rows):
    p = r["vk"].stats.get("precision") if (r["vk"] and r["vk"].stats) else None
    prec = f"{p['bits_off']:.1f}b{'!' if p.get('hazard_count', 0) > 0 else ''}" if p else "-"
    comp = f"{r['compile_ms']:5.1f}ms" if r["compile_ms"] is not None else "      -"
    pct, code = (f"{100 * r['tot_us'] / tot:5.1f}" if r["runs"] else "    -"), f"{r['binary']:6}{'!' if r['binary'] > PROG_MAX_BYTES else ' '}"
    pstr = ""
    if has_prof:
      pr = r["profile"]
      pstr = (" " + " ".join((pf(pr, "fpu_pct", "5.1f", "%"), pf(pr, "sfpu_pct", "5.1f", "%"), pf(pr, "unpack_pct", "5.1f", "%"),
                              pf(pr, "pack_pct", "5.1f", "%"), pf(pr, "noc0_rd_gbps", "5.1f", "G"), pf(pr, "noc1_wr_gbps", "5.1f", "G"),
                              pf(pr, "skew", "4.2f", "x")))) if pr else "      -      -      -      -      -      -     -"
    out.append(f"{i:2}  {r['name'][:w]:{w}}  {r['pid'] & 0xfffff:05x} {r['runs']:4} {r['active']:3} {comp} {_time(r['avg_us']):>8} {_time(r['tot_us'] if r['runs'] else None):>8} {pct} {r['l1_kib']:4.0f}K {code} {prec:>6}{pstr}")
  for dev, info in (x280 or {}).items():
    if st := info.get("stats"):
      out.append(f"\nX280 ({dev}): {st.get('khz', 0) / 1000:.0f} MHz · {st.get('n_workers', 0)}w · exec={st.get('cp_exec_count', 0)} "
                 f"(launch {_time(st.get('cp_launch_us'))}, code {_time(st.get('cp_code_us'))}, wait {_time(st.get('cp_wait_us'))}) · "
                 f"dma={st.get('dma_copy_count', 0)} ({st.get('dma_bytes', 0) / 1e6:.1f} MB) · cpu_calls={st.get('cpu_call_count', 0)} ({_time(st.get('cpu_call_us'))})")
  return "\n".join(out)

def render_detail(row: dict[str, Any], *, stage: str | None = None, diff: bool = False, show_precision: bool = False,
                  asm_filter: str | None = None, hot_only: bool = False, show_workers: bool = False, grid: bool = False) -> str:
  v, pr, workers, pc_prof = row["vk"], row["profile"], row["workers"], row.get("pc_profile") or {}
  out = [f"{row['name']}  {row['runs']} runs  avg {_time(row['avg_us'])}  range {_time(row['min_us'])}..{_time(row['max_us'])}" if row["runs"] else f"{row['name']}  offline build"]
  if v:
    out.append(f"{row['active']}/{v.cores} workers  binary {len(v.image)} B  ctrl {v.ctrl} B  L1 peak {row['l1_kib']} KiB" + (f"  compile {v.stats.get('compile_ms', 0):.2f} ms" if v.stats else ""))
    if v.stats and v.stats.get("stage_ms"): out.append("passes  " + "  ".join(f"{k}={ms:.2f}ms" for k, ms in v.stats["stage_ms"].items()))
    if v.stats and (prec := v.stats.get("precision")):
      out.append(f"precision  bits_off={prec['bits_off']:.2f}b  avoidable_err={prec['avoidable_err']:.3e}  hazards={prec['hazard_count']}")
      for o in prec.get("ops", ()):
        if show_precision or o["bits_off"] > 0 or any(q["severity"] == "hazard" for q in o.get("quirks", ())):
          qstr = f" [{', '.join(q['code'] for q in o['quirks'])}]" if o.get("quirks") else ""
          out.append(f"  #{o['op_id']:<3d} {o['unit']:<6s} {o['kind']:<34s} {f'{o['bits_off']:.2f}b off' if o['bits_off'] > 0 else 'hw-max':<10s}{qstr} @ {o.get('short_origin') or o.get('origin', '')}")
  if pr:
    fpu_s = (f"FPU={pr['fpu_pct']:.1f}%{f'  SFPU={pr['sfpu_pct']:.1f}%' if 'sfpu_pct' in pr else ''}  UNP={pr.get('unpack_pct', 0):.1f}%  PACK={pr.get('pack_pct', 0):.1f}%  stall={pr.get('stall_pct', 0):.1f}%") if "fpu_pct" in pr else ""
    out.append(f"OOB profile  {fpu_s}  NoC0_rd={pr.get('noc0_rd_kib', 0):.1f}KiB ({pr.get('noc0_rd_gbps', 0):.1f}GB/s)  NoC1_wr={pr.get('noc1_wr_kib', 0):.1f}KiB ({pr.get('noc1_wr_gbps', 0):.1f}GB/s)  [{pr.get('rate_khz', 0):.0f} kSamp/s, {pr.get('per_tile_khz', 0):.1f} kHz/tile]")
    if "cyc_max" in pr: out.append(f"cycles  min {pr['cyc_min']:,}  median {pr['cyc_med']:,}  max {pr['cyc_max']:,}  skew {pr['skew']}x  ({pr.get('diagnosis', '')})")
    if pc_prof:
      out.append("\n[Per-RISC Activity Breakdown]")
      for rname in ROLES:
        if not (rp := pc_prof.get(rname)) or not rp.get("total"): continue
        cat_s = "  ".join(f"{c}={rp['cats'][c]:.1f}%" for c in PC_CATEGORIES if (rp.get("cats") or {}).get(c, 0) > 0)
        lp, fw = (rp["loops"][0] if rp.get("loops") else None), (rp["fw"][0] if rp.get("fw") else None)
        extra = f"  |  hot loop: {lp['range']} {lp['pct']:.1f}% ({lp['desc']})" if lp and (not fw or lp["pct"] >= fw["pct"]) else (f"  |  fw: {', '.join(f'{f['sym']} {f['pct']:.1f}%' for f in rp['fw'][:2])}" if rp.get("fw") else "")
        out.append(f"  {rname:6s}: {cat_s}{extra}")
    if hs := row["hotspots"]:
      out.extend(["\n[Live 5-RISC PC Hotspots]", *(f"  {r:6s}: {'  |  '.join(f'{h['pct']:4.1f}% {h['asm']}' for h in hs[r][:3])}" for r in ROLES if hs.get(r))])
    if ts := row["timeseries"]:
      out.extend(["\n[Phase Time-Series (Tile 0)]", *(f"  [{b['t0_us']:6.1f}..{b['t1_us']:6.1f}us]  FPU={b['fpu_pct']:5.1f}%  UNP={b.get('unpack_pct', 0):5.1f}%  PACK={b.get('pack_pct', 0):4.1f}%  stall={b.get('stall_pct', 0):5.1f}%  NoC0_rd={b['noc0_rd_kib']:6.1f}K  NoC1_wr={b['noc1_wr_kib']:6.1f}K  TRISC1={b['trisc1_pc']}" for b in ts)])
    nrows = v.grid_rows if v else GRID_ROWS
    if grid and workers:
      ncols = v.grid_cols if v else (max((i // nrows for i in workers), default=P150.cols - 1) + 1)
      out.extend([f"\n[Worker FPU% Grid ({ncols}x{nrows})]", *("".join(f"{workers[i]['fpu_pct']:6.1f}%" if (i := x * nrows + y) in workers else "      ." for x in range(ncols)) for y in range(nrows))])
    elif show_workers and workers:
      out.extend(["\n[Per-Worker Live Metrics]", *(f"  w{wid:3} ({wid // nrows:2},{wid % nrows})  {wm['cycles']:9,d} cyc  FPU={wm['fpu_pct']:5.1f}%{f'  SFPU={wm['sfpu_pct']:5.1f}%' if 'sfpu_pct' in wm else ''}  UNP={wm.get('unpack_pct', 0):5.1f}%  PACK={wm.get('pack_pct', 0):4.1f}%  NoC0_rd={wm['noc0_rd_kib']:6.1f}K  NoC1_wr={wm['noc1_wr_kib']:6.1f}K" for wid in sorted(workers, key=lambda i: workers[i]["cycles"], reverse=True) for wm in (workers[wid],))])
  if v and v.stages:
    prev = None
    for s in (v.stages if stage == "all" else [s for s in v.stages if s["name"] == stage] if stage else [v.stages[0]]):
      out.extend([f"\n[Stage: {s['name']} ({s['ms']:.2f} ms, {s['ops']} ops)]",
                  ("\n".join(difflib.unified_diff(prev.splitlines(), s["text"].splitlines(), "prev", s["name"], lineterm="")) or "  (unchanged)") if diff and prev is not None else s["text"]])
      prev = s["text"]
  if v and v.image and asm_filter is not None:
    for tab in disassemble(v.image):
      if asm_filter.lower() in tab["name"].lower():
        rkey = tab["name"].split()[0]
        out.extend((f"\n[{tab['name']}]", annotate_listing(tab["src"], pc_prof.get(rkey), hot_only=hot_only) if rkey in ROLES else tab["src"]))
  return "\n".join(out)

def build_payload(data: dict[str, Any]) -> dict[str, Any]:
  rows, events = _group_rows(data), data.get("events", [])
  base_us, out_events, cursor = min((e.start_us for e in events if e.start_us > 0), default=0.0), [], 0.0
  for e in events:
    st = (e.start_us - base_us) if e.start_us > 0 else cursor
    cursor = max(cursor, st + e.elapsed_us)
    out_events.append(dict(idx=e.idx, device=e.device, kind=e.kind, queue=getattr(e, "queue", "compute"), name=e.name, pid=f"{e.pid:x}",
                           cores=e.cores, start_us=round(st, 3), elapsed_us=round(e.elapsed_us, 3), profile=(e.oob or {}).get("summary", {})))
  out_kernels = [
    dict(pid=f"{r['pid']:x}", pid_short=f"{r['pid'] & 0xfffff:05x}", name=r["name"], kind=r["kind"], runs=r["runs"], cores=r["cores"], active=r["active"],
         grid_cols=vk.grid_cols if (vk := r["vk"]) else 14, grid_rows=vk.grid_rows if vk else GRID_ROWS,
         min_us=round(r["min_us"], 3) if r["min_us"] is not None else None, avg_us=round(r["avg_us"], 3) if r["avg_us"] is not None else None,
         max_us=round(r["max_us"], 3) if r["max_us"] is not None else None, tot_us=round(r["tot_us"], 3), binary=r["binary"],
         ctrl=vk.ctrl if vk else 0, l1_kib=r["l1_kib"], compile_ms=r["compile_ms"], stages=list(vk.stages) if vk else [],
         precision=vk.stats.get("precision") if vk and vk.stats else None, profile=r["profile"], hotspots=r["hotspots"], pc_profile=r["pc_profile"],
         timeseries=r["timeseries"], cycles={str(k): v for k, v in r["cycles"].items()}, workers={str(k): v for k, v in r["workers"].items()},
         disasm=disassemble_folded(vk.image) if (vk and vk.image) else [])
    for r in rows
  ]
  return dict(meta=dict(offline=not events, has_profile=any(bool(r["profile"]) for r in rows), has_x280=bool(data.get("x280")),
                        total_us=round(sum(e.elapsed_us for e in events), 3), total_compile_ms=round(sum((r["compile_ms"] or 0.0) for r in rows), 3),
                        kernel_count=len(out_kernels), event_count=len(out_events)),
              kernels=out_kernels, events=out_events, x280=data.get("x280", {}))

def _ui_html() -> str: return Path(__file__).with_name("viz_ui.html").read_text(encoding="utf-8")

def render_html(data: dict[str, Any]) -> str:
  return _ui_html().replace("__TINYBH_VIZ_DATA__", json.dumps(build_payload(data), separators=(",", ":")).replace("</", "<\\/"))

class _VizServer(ThreadingHTTPServer): allow_reuse_address = daemon_threads = True

def serve(trace_path: str | Path | None = None, *, host: str = "0.0.0.0", port: int = 8000):
  path = Path(trace_path or viz_path())
  class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_a): pass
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
    if e.errno == errno.EADDRINUSE: return print(f"Blackhole VIZ: http://{host}:{port} is already in use", file=sys.stderr)
    raise
  print(f"Blackhole VIZ listening on http://{host}:{port}  (Ctrl-C to exit)", file=sys.stderr)
  try: srv.serve_forever()
  except KeyboardInterrupt: pass
  finally: srv.server_close()

def main(argv=None):
  p = argparse.ArgumentParser(description="Inspect a Blackhole VIZ trace")
  p.add_argument("target", nargs="?"); p.add_argument("-f", "--file", default=viz_path())
  p.add_argument("--stage", choices=("trace", "select", "place", "streams", "emit", "all"))
  for flag in ("--diff", "--precision", "--hot", "--workers", "--grid", "--serve"): p.add_argument(flag, action="store_true")
  p.add_argument("--asm", nargs="?", const="", metavar="RISC"); p.add_argument("--host", default="0.0.0.0")
  p.add_argument("--port", type=int, default=8000); p.add_argument("--html", metavar="PATH")
  a = p.parse_args(argv)
  if a.serve: return serve(a.file, host=a.host, port=a.port)
  data = load(a.file)
  if a.html: Path(a.html).write_text(render_html(data), encoding="utf-8"); return print(f"wrote {a.html}")
  rows = _group_rows(data, a.target)
  if not a.target: return print(render_overview(rows, data.get("x280")))
  for r in rows: print(render_detail(r, stage=a.stage, diff=a.diff, show_precision=a.precision, asm_filter=a.asm, hot_only=a.hot, show_workers=a.workers, grid=a.grid))

if __name__ == "__main__": main()
