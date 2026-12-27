"""Offline and on-device Blackhole trace viewer (`VIZ=1` for IR/L1/Dst/precision/disasm; `VIZ=2` adds hardware PMCs).

Run `VIZ=1 python3 ...` to record `/tmp/tinybh_viz.pkl` (override via `VIZ_OUT`), then inspect with
`python3 -m tinybh.tools.viz [target] [--stage ...] [--mem] [--kpn] [--precision] [--asm] [--workers] [--grid] [--serve]`.
"""
from __future__ import annotations

import argparse
import atexit
import collections
import difflib
import hashlib
import json
import os
import pickle
import statistics
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from tinybh.arch import DST_F32_FACES, GRID_ROWS
from tinybh.helpers import VIZ
from tinybh.runtime.abi import CTRL_MAX, DATA_BASE, KERNEL_CTRL, L1_END, PROG_MAX_BYTES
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
  ir: str = ""
  active: int = -1
  grid_cols: int = 14
  grid_rows: int = GRID_ROWS
  stages: tuple[dict[str, Any], ...] = ()
  slots: tuple[dict[str, Any], ...] = ()
  channels: tuple[dict[str, Any], ...] = ()
  streams: tuple[tuple[dict[str, Any], ...], ...] = ()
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
_MARKERS: list[tuple[str, int]] = []
_REGISTERED, _LEVEL = False, 0


def viz_path() -> str:
  return os.getenv("VIZ_OUT", DEFAULT_VIZ_PATH)


def _flush():
  if not (_EVENTS or _KERNELS):
    return
  path, lvl = viz_path(), _LEVEL or int(VIZ.value)
  save(path, level=lvl)
  tot = sum(e.elapsed_us for e in _EVENTS)
  n_exec = sum(e.kind == "exec" for e in _EVENTS)
  info = f"{n_exec} launch(es), {_time(tot)}" if _EVENTS else f"{len(_KERNELS)} offline kernel(s)"
  print(f"VIZ={lvl}: {info} -> {path}  (python3 -m tinybh.tools.viz --serve)", file=sys.stderr)


def save(path: str | Path, *, level: int | None = None):
  p = Path(path)
  p.parent.mkdir(parents=True, exist_ok=True)
  lvl = level if level is not None else (_LEVEL or int(VIZ.value) or 1)
  with open(p, "wb") as f:
    pickle.dump({"version": 3, "level": lvl, "kernels": dict(_KERNELS), "events": list(_EVENTS), "markers": list(_MARKERS)}, f)


def load(path: str | Path | None = None) -> dict[str, Any]:
  with open(path or viz_path(), "rb") as f:
    return pickle.load(f)


def _ensure_hook():
  global _REGISTERED, _LEVEL
  _LEVEL = max(_LEVEL, int(VIZ.value))
  if not _REGISTERED:
    _REGISTERED = True
    atexit.register(_flush)


def profile_marker(name: str):
  if VIZ:
    _ensure_hook()
    _MARKERS.append((name, len(_EVENTS)))


def reset():
  global _LEVEL
  _KERNELS.clear()
  _EVENTS.clear()
  _MARKERS.clear()
  _LEVEL = 0


def _short_origin(origin: str) -> str:
  if not origin:
    return ""
  path, sep, line = origin.rpartition(":")
  return f"{Path(path).name}:{line}" if sep else origin


def _fmt_ref(x) -> dict[str, Any]:
  return dict(
    id=x.id,
    text=repr(x),
    space=x.space,
    dtype=x.dtype.name,
    shape=tuple(x.shape),
    rows=x.rows,
    nbytes=x.nbytes,
    depth=x.depth,
  )


def _op_dict(o) -> dict[str, Any]:
  arg = ""
  if o.arg is not None:
    if hasattr(o.arg, "opener"):
      if o.kind in ("RANGE", "IF"):
        arg = str(o.arg.bound)
      elif o.kind in ("END", "ELSE"):
        arg = f"#{o.arg.opener}"
    else:
      arg = repr(o.arg)
  return dict(
    id=o.id,
    kind=o.kind,
    role=o.role,
    role_name=ROLES[o.role] if o.role is not None else "",
    scope=tuple(o.scope),
    dst=tuple(repr(x) for x in o.dst),
    dst_ids=tuple(x.id for x in o.dst),
    src=tuple(repr(x) for x in o.src),
    src_ids=tuple(x.id for x in o.src),
    arg=arg,
    text=str(o),
    origin=_short_origin(o.origin),
  )


def _format_streams_text(p) -> str:
  if p.streams is None:
    return ""
  parts = []
  for role, stream in enumerate(p.streams):
    parts.append(f"=== {ROLES[role]} ({len(stream)} ops) ===")
    if not stream:
      parts.append("  (idle)")
    else:
      parts.extend(f"  {o}" for o in stream)
  return "\n".join(parts)


def _precision_to_viz(rep) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
  pdict = rep.to_dict()
  notes = []
  for o in rep.ops:
    if o.hazards:
      qstr = ", ".join(q.code for q in o.hazards)
      tag = f"{o.bits_off:.2f}b off: {qstr}" if o.bits_off > 0 else qstr
      notes.append(dict(op=o.op_id, kind="hazard", msg=f"{o.kind} ({tag})", origin=o.short_origin))
    elif o.bits_off > 0:
      kind = "approx" if o.unit == "sfpu" else "fidelity" if o.unit == "fpu" else "truncation"
      notes.append(dict(op=o.op_id, kind=kind, msg=f"{o.kind} ({o.bits_off:.2f}b off)", origin=o.short_origin))
    elif any(q.code == "unpack_f32_to_tf32_trunc" for q in o.quirks):
      notes.append(dict(op=o.op_id, kind="info", msg=f"{o.kind} (Src HW 19b format)", origin=o.short_origin))
  return pdict, tuple(notes)


def _extract_precision(p_select, p_trace=None, *, intermediate_outputs=()) -> tuple[dict[str, Any] | None, tuple[dict[str, Any], ...]]:
  if p_select is None:
    return None, ()
  from tinybh import precision

  rep = precision.analyze_kernel(p_select, intermediate_outputs=intermediate_outputs, _cache_trace=p_trace)
  return _precision_to_viz(rep)


def _extract_slots(p_place) -> tuple[dict[str, Any], ...]:
  if p_place is None or not p_place.placement:
    return ()
  by_slot: dict[tuple[str, int, int, int], dict[str, Any]] = {}
  for idx, o in enumerate(p_place.ops):
    for x in (*o.dst, *o.src):
      if (s := p_place.placement.get(x.id)) is None or s.output is not None:
        continue
      key = (x.space, s.at, s.size, s.depth)
      rec = by_slot.get(key)
      if rec is None:
        rec = by_slot[key] = dict(
          id=x.id,
          ids=[x.id],
          space=x.space,
          at=s.at,
          end=s.end,
          size=s.size,
          depth=s.depth,
          dtype=x.dtype.name,
          shape=tuple(x.shape),
          rows=x.rows,
          first_op=idx,
          last_op=idx,
          origin=_short_origin(o.origin),
        )
      else:
        if x.id not in rec["ids"]:
          rec["ids"].append(x.id)
        rec["last_op"] = max(rec["last_op"], idx)
  for rec in by_slot.values():
    rec["ids"] = tuple(sorted(rec["ids"]))
  return tuple(sorted(by_slot.values(), key=lambda r: (r["space"], r["at"], r["first_op"])))


def _extract_channels(p_place, p_streams) -> tuple[dict[str, Any], ...]:
  if p_place is None:
    return ()
  ch_map = {}
  if p_streams is not None and p_streams.streams is not None:
    for stream in p_streams.streams:
      for o in stream:
        if o.kind == "SYNC":
          ch_map[o.id] = o.arg
  out = []
  for idx, o in enumerate(p_place.ops):
    if o.kind == "SYNC":
      s = o.arg
      ch = ch_map.get(o.id)
      out.append(
        dict(
          id=o.id,
          order=idx,
          src=s.src,
          dst=s.dst,
          src_name=ROLES[s.src],
          dst_name=ROLES[s.dst],
          reason=s.reason,
          credits=s.credits,
          transport=ch.via if ch else "sync",
          slot=ch.slot if ch else None,
          scope=tuple(o.scope),
          origin=_short_origin(o.origin),
        )
      )
    elif o.kind == "UNPACK" and o.dst[0].space in ("A", "B"):
      out.append(
        dict(
          id=o.id,
          order=idx,
          src=2,
          dst=3,
          src_name=ROLES[2],
          dst_name=ROLES[3],
          reason=f"Src{o.dst[0].space} DValid",
          credits=0,
          transport="dvalid",
          slot=o.dst[0].space,
          scope=tuple(o.scope),
          origin=_short_origin(o.origin),
        )
      )
  return tuple(out)


def _asm_stats(image: bytes, assembly: tuple | None) -> dict[str, Any]:
  from tinybh.asm import SP, T1, T2
  from tinybh.autogen import tensix as tt
  from tinybh.runtime import abi

  spills = {r: 0 for r in ROLES}
  tx_counts: collections.Counter[str] = collections.Counter()
  if assembly:
    for role, code in enumerate(assembly):
      for ins in code:
        if ins.op in ("lw", "sw") and ins.rs1 == SP and (ins.rd in (T1, T2) or ins.rs2 in (T1, T2)):
          spills[ROLES[role]] += 1
        if ins.op == "call" and ins.imm == abi.FW_STREAM:
          tx_counts["FW_STREAM"] += 1
        elif ins.op == "call" and ins.imm == abi.FW_WAIT:
          tx_counts["FW_WAIT"] += 1
        elif ins.op == "words":
          for w in ins.words:
            if (w & 3) == 3:
              continue
            op_id = tt.outline(w) >> 24
            op = tt.TensixOp(op_id) if op_id in tt.TensixOp._value2member_map_ else None
            if op is None:
              continue
            name = op.name
            if name.startswith("SFP"):
              tx_counts["SFPU"] += 1
            elif name.startswith("RMWCIB"):
              tx_counts["RMWCIB"] += 1
            elif name.startswith("SEM"):
              tx_counts["SEM"] += 1
            elif name in ("MVMUL", "ELWADD", "ELWSUB", "ELWMUL", "UNPACR", "PACR", "REPLAY", "MOP", "STALLWAIT", "SETC16", "WRCFG", "ZEROACC"):
              tx_counts[name] += 1
  risc_bytes = {}
  if image:
    tabs = disassemble(image)
    for tab in tabs:
      head = tab["name"].split()[0]
      if head in ROLES:
        risc_bytes[head] = tab.get("size", 0)
  return dict(spills=spills, tx_counts=dict(tx_counts), risc_bytes=risc_bytes)


def _offline_pid(p) -> int:
  h = hashlib.blake2b(f"{p.name}:{p.stage}:{p.cores}:{len(p.ops)}:{p.summary()}".encode(), digest_size=8).digest()
  return int.from_bytes(h, "little") & 0x7FFFFFFFFFFFFFFF


def record_program(snaps: list, timings_ms: dict[str, float] | None = None) -> VizKernel:
  _ensure_hook()
  timings_ms = timings_ms or {}
  by_stage = {p.stage: p for p in snaps}
  final = snaps[-1]
  p_select = by_stage.get("select")
  p_place = by_stage.get("place") or by_stage.get("streams") or by_stage.get("emit")
  p_streams = by_stage.get("streams") or by_stage.get("emit")

  stages = []
  for p in snaps:
    text = _format_streams_text(p) if p.stage == "streams" else p.summary()
    stages.append(
      dict(
        name=p.stage,
        ms=round(timings_ms.get(p.stage, 0.0), 3),
        op_count=len(p.ops),
        text=text,
        ops=tuple(_op_dict(o) for o in p.ops),
      )
    )

  slots = _extract_slots(p_place)
  channels = _extract_channels(p_place, p_streams)
  streams_ops = (
    tuple(tuple(_op_dict(o) for o in stream) for stream in p_streams.streams)
    if p_streams is not None and p_streams.streams is not None
    else ()
  )

  binary = final.binary
  pid = binary.pid if binary is not None else _offline_pid(final)
  image = binary.image if binary is not None else b""
  l1_end = binary.l1_end if binary is not None else max((s["end"] for s in slots if s["space"] == "L1"), default=DATA_BASE)
  ctrl = binary.ctrl if binary is not None else 0
  asm_info = _asm_stats(image, final.assembly)
  prec_dict, prec_notes = _extract_precision(p_select, by_stage.get("trace"))
  stats = dict(
    stage_ms={k: round(v, 3) for k, v in timings_ms.items()},
    compile_ms=round(sum(timings_ms.values()), 3),
    sems=len({c["slot"] for c in channels if c["transport"] == "sem"}),
    counters=len({c["slot"] for c in channels if c["transport"] == "counter"}),
    dvalids=sum(1 for c in channels if c["transport"] == "dvalid"),
    dst_rows=max((s["end"] for s in slots if s["space"] == "Dst"), default=0),
    dst_max_rows=DST_F32_FACES * 16,
    inputs=tuple(_fmt_ref(x) for x in final.inputs),
    outputs=tuple(_fmt_ref(x) for x in final.outputs),
    precision=prec_dict,
    precisions=prec_notes,
    **asm_info,
  )
  grid_cols = getattr(final.grid, "cols", 14)
  grid_rows = getattr(final.grid, "rows", GRID_ROWS)
  vk = VizKernel(
    pid=pid,
    name=final.name,
    cores=final.cores,
    l1_end=l1_end,
    ctrl=ctrl,
    image=image,
    ir=stages[0]["text"] if stages else final.summary(),
    active=(1 << final.cores) - 1 if final.cores > 0 else -1,
    grid_cols=grid_cols,
    grid_rows=grid_rows,
    stages=tuple(stages),
    slots=slots,
    channels=channels,
    streams=streams_ops,
    stats=stats,
  )
  _KERNELS[pid] = vk
  return vk


def record_raw_program(prog, *, grid=None, assembly=None, if_missing: bool = False) -> VizKernel | None:
  if if_missing and prog.pid in _KERNELS:
    return _KERNELS[prog.pid]
  _ensure_hook()
  g = grid or detect_grid()
  asm_info = _asm_stats(prog.image, assembly)
  vk = VizKernel(
    pid=prog.pid,
    name=prog.name or f"raw_{prog.pid & 0xfffff:05x}",
    cores=prog.cores or g.workers,
    l1_end=prog.l1_end,
    ctrl=prog.ctrl,
    image=prog.image,
    ir="(raw_kernel / binary program)",
    active=(1 << prog.cores) - 1 if prog.cores > 0 else -1,
    grid_cols=g.cols,
    grid_rows=g.rows,
    stats=dict(compile_ms=0.0, stage_ms={}, sems=0, counters=0, dvalids=0, dst_rows=0, dst_max_rows=DST_F32_FACES * 16,
               inputs=(), outputs=(), precisions=(), **asm_info),
  )
  _KERNELS[prog.pid] = vk
  return vk


def record_kernel(kernel: VizKernel):
  _ensure_hook()
  _KERNELS[kernel.pid] = kernel


def record_graph_precision(graph) -> None:
  if not VIZ or not getattr(graph, "_kernels", None):
    return
  from tinybh import precision

  _ensure_hook()
  inter_map = precision.graph_intermediate_outputs(graph)
  for pid, kp in graph._kernels.items():
    inter = inter_map.get(pid, ())
    vk = _KERNELS.get(pid)
    if vk is None:
      prog = getattr(kp, "binary", None)
      if prog is not None:
        vk = record_raw_program(prog, grid=getattr(kp, "grid", None), if_missing=True)
    if vk is None:
      continue
    if vk.stats.get("precision") is not None and not inter:
      continue
    rep = precision.analyze_kernel(kp, intermediate_outputs=inter)
    pdict, pnotes = _precision_to_viz(rep)
    if inter:
      pdict["graph_intermediate_outputs"] = sorted(inter)
    prev = vk.stats.get("precision")
    if prev is None or (pdict["bits_off"], pdict["hazard_count"]) >= (prev.get("bits_off", 0.0), prev.get("hazard_count", 0)):
      vk.stats["precision"] = pdict
      vk.stats["precisions"] = pnotes


def record_event(
  device: str,
  kind: str,
  name: str,
  pid: int,
  cores: int,
  elapsed_us: float,
  pmc_names: tuple[str, ...] = (),
  pmc_rows: bytes = b"",
  *,
  start_us: float = 0.0,
  queue: str = "compute",
):
  if not VIZ:
    return
  _ensure_hook()
  _EVENTS.append(VizEvent(len(_EVENTS), device, kind, name, pid, cores, elapsed_us, pmc_names, pmc_rows, start_us, queue))


def capture(kernel_or_prog, *args, to="emit", **kwargs) -> VizKernel:
  from tinybh.helpers import Context

  with Context(VIZ=max(1, int(VIZ.value))):
    p = kernel_or_prog.lower(*args, to=to, **kwargs) if hasattr(kernel_or_prog, "lower") else kernel_or_prog
  return _KERNELS.get(p.binary.pid if getattr(p, "binary", None) is not None else _offline_pid(p))


@lru_cache(maxsize=256)
def _worker_mask(active: int, n: int):
  return np.fromiter((active >> i & 1 for i in range(n)), dtype=bool)


def _pmc_metrics(ev: VizEvent, vk: VizKernel | None = None, *, per_worker: bool = False) -> dict[str, Any]:
  if not ev.pmc_rows or not ev.pmc_names:
    return {}
  cols = {name: i for i, name in enumerate(ev.pmc_names)}
  rows = np.frombuffer(ev.pmc_rows, dtype="<u4").reshape(-1, pmc.row_bytes(ev.pmc_names) // 4)
  clock_col = pmc.clock_column(cols)
  clock = rows[:, cols[clock_col]]
  ids = np.flatnonzero(_worker_mask(vk.active if vk else -1, len(rows)) & (clock != 0) & (rows[:, -1] != 0))
  if not ids.size:
    return {}
  ticks = clock[ids].tolist()
  low, high = min(ticks), max(ticks)
  out: dict[str, Any] = dict(
    cyc_min=low,
    cyc_med=int(statistics.median(ticks)),
    cyc_max=high,
    skew=round(high / low, 2) if low else 1.0,
    cycles=dict(zip(ids.tolist(), ticks)),
    raw_pct={},
  )
  totals = rows[ids].sum(axis=0, dtype=np.uint64).tolist()
  for name, cidx in cols.items():
    if name.endswith("_CYCLES"):
      continue
    if (ref := pmc.reference(name)) in cols and (denom := totals[cols[ref]]):
      pct = round(100.0 * totals[cidx] / denom, 1)
      out["raw_pct"][name] = pct
      if short := pmc.SHORT.get(name):
        out[short] = pct
  if per_worker:
    wmap: dict[int, dict[str, float]] = {}
    for wid in ids.tolist():
      r = rows[wid]
      wrec: dict[str, float] = {"cycles": int(r[cols[clock_col]])}
      for name, cidx in cols.items():
        if name.endswith("_CYCLES"):
          continue
        if (ref := pmc.reference(name)) in cols and (denom := int(r[cols[ref]])):
          pct = round(100.0 * int(r[cidx]) / denom, 1)
          wrec[pmc.SHORT.get(name, name)] = pct
      wmap[wid] = wrec
    out["workers"] = wmap
  return out


def _diagnose(m: dict[str, Any]) -> str:
  if not m:
    return ""
  notes = []
  fpu, sfpu, pack = m.get("FPU", 0), m.get("SFPU", 0), m.get("pack", 0)
  unp = max(m.get("unpackA", 0), m.get("unpackB", 0))
  wait = max(m.get("waitA", 0), m.get("waitB", 0))
  if fpu >= 70:
    notes.append(f"FPU-bound ({fpu}%)")
  elif sfpu >= 65:
    notes.append(f"SFPU-bound ({sfpu}%)")
  elif wait >= 25:
    notes.append(f"Src wait stall ({wait}%)")
  elif pack >= 60 and max(fpu, sfpu) < 40:
    notes.append(f"Pack-bound ({pack}%)")
  elif unp >= 60 and max(fpu, sfpu) < 40:
    notes.append(f"Unpack-bound ({unp}%)")
  elif max(fpu, sfpu, unp, pack) < 25:
    notes.append("DMA/sync/launch-bound (low Tensix occupancy)")
  if m.get("skew", 1.0) >= 1.25:
    notes.append(f"worker skew {m['skew']}x")
  return " · ".join(notes) or "balanced"


def _time(us: float | None) -> str:
  return "-" if us is None else f"{us:.1f}us" if us < 1000 else f"{us / 1000:.2f}ms"


def _group_rows(data: dict[str, Any], target: str | None = None, *, per_worker: bool = False) -> list[dict[str, Any]]:
  kernels, events = data.get("kernels", {}), data.get("events", [])
  groups: dict[tuple[str, str, int], list[VizEvent]] = collections.defaultdict(list)
  for e in events:
    groups[e.kind, e.name, e.pid].append(e)
  for pid, vk in kernels.items():
    if ("exec", vk.name, pid) not in groups:
      groups["exec", vk.name, pid] = []

  rows = []
  for (kind, name, pid), evs in groups.items():
    vk = kernels.get(pid)
    times = [e.elapsed_us for e in evs]
    samples = [m for e in evs if (m := _pmc_metrics(e, vk, per_worker=per_worker))]
    metrics: dict[str, Any] = {}
    if samples:
      all_short = [k for k in pmc.SHORT.values() if any(k in m for m in samples)]
      for k in all_short:
        vals = [m[k] for m in samples if k in m]
        metrics[k] = round(statistics.mean(vals), 1)
      raw_keys = sorted({k for m in samples for k in m.get("raw_pct", {})})
      metrics["raw_pct"] = {k: round(statistics.mean(m["raw_pct"][k] for m in samples if k in m.get("raw_pct", {})), 1) for k in raw_keys}
      for k, fn in (("cyc_min", min), ("cyc_max", max), ("cyc_med", statistics.median), ("skew", max)):
        metrics[k] = fn(m[k] for m in samples)
      metrics["diagnosis"] = _diagnose(metrics)
    rows.append(
      dict(
        kind=kind,
        pid=pid,
        name=name,
        runs=len(evs),
        cores=vk.cores if vk else (evs[0].cores if evs else 0),
        active=vk.active.bit_count() if vk and vk.active >= 0 else (evs[0].cores if evs else 0),
        min_us=min(times) if times else None,
        max_us=max(times) if times else None,
        avg_us=(sum(times) / len(times)) if times else None,
        tot_us=sum(times) if times else 0.0,
        compile_ms=(vk.stats.get("compile_ms") if vk and vk.stats else None),
        pmc=metrics,
        cycles=samples[-1]["cycles"] if samples else {},
        workers=samples[-1].get("workers", {}) if samples else {},
        binary=len(vk.image) if vk else 0,
        l1_kib=round((vk.l1_end - DATA_BASE) / 1024, 1) if vk else 0.0,
        vk=vk,
      )
    )
  rows.sort(key=lambda r: (-r["tot_us"], -(r["compile_ms"] or 0.0), r["name"]))
  if target:
    return rows[int(target) : int(target) + 1] if target.isdecimal() else [r for r in rows if target.lower() in r["name"].lower()]
  return rows


def _fmt_prec_cell(vk: VizKernel | None) -> str:
  p = vk.stats.get("precision") if (vk and vk.stats) else None
  if not p:
    return "-"
  mark = "!" if p.get("hazard_count", 0) > 0 else ""
  return f"{p.get('bits_off', 0.0):.1f}b{mark}"


def render_overview(rows: list[dict[str, Any]]) -> str:
  if not rows:
    return "VIZ trace is empty"
  tot = sum(r["tot_us"] for r in rows) or 1.0
  has_runs = any(r["runs"] for r in rows)
  cols = [k for k in (*pmc.SHORT.values(), "skew") if any(k in r["pmc"] for r in rows)]
  w = max(6, min(32, max(len(r["name"]) for r in rows)))
  hdr = f" #  {'kernel':{w}}    pid runs   c    comp      avg      tot     %    L1  bytes   prec" + "".join(f" {k:>6}" for k in cols)
  out = [hdr] if has_runs else ["Offline compiler trace (no silicon runs)", hdr]
  for i, r in enumerate(rows):
    code = f"{r['binary']:6}{'!' if r['binary'] > PROG_MAX_BYTES else ' '}"
    comp = f"{r['compile_ms']:5.1f}ms" if r["compile_ms"] is not None else "      -"
    pct = f"{100 * r['tot_us'] / tot:5.1f}" if r["runs"] else "    -"
    prec = _fmt_prec_cell(r["vk"])
    out.append(
      f"{i:2}  {r['name'][:w]:{w}}  {r['pid'] & 0xfffff:05x} {r['runs']:4} {r['active']:3} {comp} "
      f"{_time(r['avg_us']):>8} {_time(r['tot_us'] if r['runs'] else None):>8} {pct} {r['l1_kib']:4.0f}K {code} {prec:>6}"
      + "".join(f" {r['pmc'].get(k, '-'):>6}" for k in cols)
    )
  return "\n".join(out)


def render_detail(
  row: dict[str, Any],
  *,
  stage: str | None = None,
  diff: bool = False,
  show_mem: bool = False,
  show_kpn: bool = False,
  show_precision: bool = False,
  asm_filter: str | None = None,
  show_workers: bool = False,
  grid: bool = False,
) -> str:
  v, m, cycles = row["vk"], row["pmc"], row["cycles"]
  hdr = (
    f"{row['name']}  {row['runs']} runs  avg {_time(row['avg_us'])}  range {_time(row['min_us'])}..{_time(row['max_us'])}"
    if row["runs"]
    else f"{row['name']}  offline build"
  )
  out = [hdr]
  if v:
    comp = f"  compile {v.stats.get('compile_ms', 0):.2f} ms" if v.stats else ""
    out.append(f"{row['active']}/{v.cores} workers  binary {len(v.image)} B  ctrl {v.ctrl} B  L1 peak {row['l1_kib']} KiB{comp}")
    if v.stats and v.stats.get("stage_ms"):
      out.append("passes  " + "  ".join(f"{k}={ms:.2f}ms" for k, ms in v.stats["stage_ms"].items()))
    if v.stats and (prec := v.stats.get("precision")):
      units = " ".join(f"{u}={val:.2f}b" for u, val in prec.get("by_unit", {}).items())
      ustr = f"  ({units})" if units else ""
      out.append(
        f"precision  bits_off={prec['bits_off']:.2f}b  avoidable_err={prec['avoidable_err']:.3e}  "
        f"hazards={prec['hazard_count']}{ustr}"
      )
      for o in prec.get("ops", ()):
        has_haz = any(q["severity"] == "hazard" for q in o.get("quirks", ()))
        if show_precision or o["bits_off"] > 0 or has_haz:
          tag = f"{o['bits_off']:.2f}b off" if o["bits_off"] > 0 else "hw-max"
          qcodes = ", ".join(q["code"] for q in o.get("quirks", ()))
          qstr = f" [{qcodes}]" if qcodes else ""
          out.append(f"  #{o['op_id']:<3d} {o['unit']:<6s} {o['kind']:<34s} {tag:<10s}{qstr} @ {o.get('short_origin') or o.get('origin', '')}")
    elif v.stats and v.stats.get("precisions"):
      out.append("precision  " + "; ".join(f"#{n['op']} {n['msg']}" for n in v.stats["precisions"]))
  if m:
    out.append("  ".join(f"{k}={m[k]}%" for k in pmc.SHORT.values() if k in m))
    out.append(f"cycles  min {m['cyc_min']:,}  median {m['cyc_med']:,}  max {m['cyc_max']:,}  skew {m['skew']}x  ({m.get('diagnosis', '')})")
    if grid:
      ncols = v.grid_cols if v else (max((i // GRID_ROWS for i in cycles), default=detect_grid().cols - 1) + 1)
      nrows = v.grid_rows if v else GRID_ROWS
      for y in range(nrows):
        out.append("".join(f"{cycles.get(x * nrows + y, '.'):>8}" for x in range(ncols)))
    elif show_workers and cycles:
      nrows = v.grid_rows if v else GRID_ROWS
      for i in sorted(cycles, key=cycles.get, reverse=True):
        out.append(f"  w{i:3} ({i // nrows:2},{i % nrows})  {cycles[i]:9,d} cycles")
  if v and show_mem and v.slots:
    out.append("\n[L1 & Dst Slots]")
    for s in v.slots:
      loc = f"L1 {s['at']:#08x}..{s['end']:#08x} ({s['size']} B)" if s["space"] == "L1" else f"Dst rows {s['at']:3}..{s['end']:3}"
      ids = ",".join(f"%{i}" for i in s["ids"])
      out.append(f"  {loc:32} {ids:12} {s['dtype']}{s['shape']} x{s['depth']} ops {s['first_op']}..{s['last_op']}  {s['origin']}")
  if v and show_kpn and v.channels:
    out.append("\n[5-RISC KPN Channels]")
    for c in v.channels:
      tr = (
        f"sem {c['slot']}"
        if c["transport"] == "sem"
        else f"L1 {c['slot']:#x}"
        if c["transport"] == "counter"
        else f"Src{c['slot']} DValid"
        if c["transport"] == "dvalid"
        else c["transport"]
      )
      out.append(f"  #{c['id']:<4} {c['src_name']:6} -> {c['dst_name']:6}  {tr:12}  credits={c['credits']}  {c['reason']}")
  if v and v.stages:
    chosen = v.stages if stage == "all" else [s for s in v.stages if s["name"] == stage] if stage else [v.stages[0]]
    prev_text = None
    for s in chosen:
      out.append(f"\n[Stage: {s['name']} ({s['ms']:.2f} ms, {s['op_count']} ops)]")
      if diff and prev_text is not None:
        d = "\n".join(difflib.unified_diff(prev_text.splitlines(), s["text"].splitlines(), "prev", s["name"], lineterm=""))
        out.append(d or "  (unchanged)")
      else:
        out.append(s["text"])
      prev_text = s["text"]
  elif v and v.ir:
    out.extend(("\n[IR]", v.ir))
  if v and v.image and asm_filter is not None:
    for tab in disassemble(v.image):
      if asm_filter.lower() in tab["name"].lower():
        out.extend((f"\n[{tab['name']}]", tab["src"]))
  return "\n".join(out)


def build_payload(data: dict[str, Any]) -> dict[str, Any]:
  rows = _group_rows(data, per_worker=True)
  events = data.get("events", [])
  kernels_map = data.get("kernels", {})
  base_us = min((e.start_us for e in events if e.start_us > 0), default=0.0)
  out_events = []
  cursor = 0.0
  for e in events:
    vk = kernels_map.get(e.pid)
    st = (e.start_us - base_us) if e.start_us > 0 else cursor
    cursor = max(cursor, st + e.elapsed_us)
    m = _pmc_metrics(e, vk, per_worker=True) if e.pmc_rows else {}
    out_events.append(
      dict(
        idx=e.idx,
        device=e.device,
        kind=e.kind,
        queue=getattr(e, "queue", "compute"),
        name=e.name,
        pid=f"{e.pid:x}",
        cores=e.cores,
        start_us=round(st, 3),
        elapsed_us=round(e.elapsed_us, 3),
        pmc=m,
      )
    )

  out_kernels = []
  for r in rows:
    vk: VizKernel | None = r["vk"]
    disasm_tabs = disassemble(vk.image) if (vk and vk.image) else []
    out_kernels.append(
      dict(
        pid=f"{r['pid']:x}",
        pid_short=f"{r['pid'] & 0xfffff:05x}",
        name=r["name"],
        kind=r["kind"],
        runs=r["runs"],
        cores=r["cores"],
        active=r["active"],
        grid_cols=vk.grid_cols if vk else 14,
        grid_rows=vk.grid_rows if vk else GRID_ROWS,
        min_us=round(r["min_us"], 3) if r["min_us"] is not None else None,
        avg_us=round(r["avg_us"], 3) if r["avg_us"] is not None else None,
        max_us=round(r["max_us"], 3) if r["max_us"] is not None else None,
        tot_us=round(r["tot_us"], 3),
        binary=r["binary"],
        ctrl=vk.ctrl if vk else 0,
        l1_end=vk.l1_end if vk else DATA_BASE,
        l1_kib=r["l1_kib"],
        compile_ms=r["compile_ms"],
        stages=list(vk.stages) if vk else [],
        slots=list(vk.slots) if vk else [],
        channels=list(vk.channels) if vk else [],
        streams=[list(s) for s in vk.streams] if vk else [],
        stats=vk.stats if vk else {},
        pmc=r["pmc"],
        cycles={str(k): v for k, v in r["cycles"].items()},
        workers={str(k): v for k, v in r["workers"].items()},
        disasm=disasm_tabs,
      )
    )

  prec_bits, prec_err = 0.0, 0.0
  prec_hazards: set[str] = set()
  prec_by_unit: dict[str, float] = {}
  for k in out_kernels:
    p = k["stats"].get("precision") if k.get("stats") else None
    if not p:
      continue
    prec_bits = max(prec_bits, float(p.get("bits_off", 0.0)))
    prec_err = max(prec_err, float(p.get("avoidable_err", 0.0)))
    for q in p.get("quirks", ()):
      if q.get("severity") == "hazard":
        prec_hazards.add(q["code"])
    for u, val in p.get("by_unit", {}).items():
      prec_by_unit[u] = max(prec_by_unit.get(u, 0.0), float(val))

  return dict(
    meta=dict(
      version=data.get("version", 3),
      level=data.get("level", 1),
      offline=len(events) == 0,
      has_pmc=any(bool(r["pmc"]) for r in rows),
      total_us=round(sum(e.elapsed_us for e in events), 3),
      total_compile_ms=round(sum((r["compile_ms"] or 0.0) for r in rows), 3),
      kernel_count=len(out_kernels),
      event_count=len(out_events),
      precision=dict(
        bits_off=round(prec_bits, 2),
        avoidable_err=prec_err,
        hazard_count=len(prec_hazards),
        hazards=sorted(prec_hazards),
        by_unit={u: round(v, 2) for u, v in sorted(prec_by_unit.items())},
      ),
      constants=dict(
        KERNEL_CTRL=KERNEL_CTRL,
        CTRL_MAX=CTRL_MAX,
        DATA_BASE=DATA_BASE,
        PROG_MAX_BYTES=PROG_MAX_BYTES,
        L1_END=L1_END,
        DST_MAX_ROWS=DST_F32_FACES * 16,
      ),
      roles=list(ROLES),
      pmc_short=list(pmc.SHORT.values()),
    ),
    kernels=out_kernels,
    events=out_events,
    markers=[dict(name=n, idx=i) for n, i in data.get("markers", ())],
  )


def _ui_html() -> str:
  return (Path(__file__).with_name("viz_ui.html")).read_text(encoding="utf-8")


def render_html(data: dict[str, Any]) -> str:
  payload_json = json.dumps(build_payload(data), separators=(",", ":")).replace("</", "<\\/")
  return _ui_html().replace("__TINYBH_VIZ_DATA__", payload_json)


def serve(trace_path: str | Path | None = None, *, host: str = "127.0.0.1", port: int = 8000):
  path = Path(trace_path or viz_path())

  class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
      pass

    def _send(self, body: bytes, ctype: str, code: int = 200):
      self.send_response(code)
      self.send_header("Content-Type", ctype)
      self.send_header("Content-Length", str(len(body)))
      self.send_header("Cache-Control", "no-store")
      self.end_headers()
      self.wfile.write(body)

    def do_GET(self):
      if self.path in ("/", "/index.html"):
        html = _ui_html().replace("__TINYBH_VIZ_DATA__", "null")
        self._send(html.encode("utf-8"), "text/html; charset=utf-8")
      elif self.path.startswith("/api/trace"):
        if not path.exists():
          self._send(json.dumps({"error": f"trace not found: {path}"}).encode(), "application/json", 404)
          return
        payload = json.dumps(build_payload(load(path)), separators=(",", ":")).encode("utf-8")
        self._send(payload, "application/json; charset=utf-8")
      else:
        self._send(b"not found", "text/plain", 404)

  srv = ThreadingHTTPServer((host, port), Handler)
  print(f"Blackhole VIZ listening on http://{host}:{port}  (trace: {path})", file=sys.stderr)
  try:
    srv.serve_forever()
  except KeyboardInterrupt:
    pass
  finally:
    srv.server_close()


def main(argv=None):
  p = argparse.ArgumentParser(description="Inspect a Blackhole VIZ trace (CLI, web UI, or standalone HTML)")
  p.add_argument("target", nargs="?", help="kernel index or name substring")
  p.add_argument("-f", "--file", default=viz_path())
  p.add_argument("--stage", choices=("trace", "select", "place", "streams", "emit", "all"), help="compiler pass to show")
  p.add_argument("--diff", action="store_true", help="show unified diffs between consecutive stages (with --stage all)")
  p.add_argument("--mem", action="store_true", help="show L1 & Dst physical slots")
  p.add_argument("--kpn", action="store_true", help="show 5-RISC KPN channels")
  p.add_argument("--precision", action="store_true", help="show all precision ops including hw-max/info quirks")
  p.add_argument("--asm", nargs="?", const="", metavar="RISC", help="show RV32 + Tensix disassembly")
  p.add_argument("--workers", action="store_true", help="list per-worker cycle counts (VIZ=2)")
  p.add_argument("--grid", action="store_true", help="show 14x10 worker cycle grid (VIZ=2)")
  p.add_argument("--serve", action="store_true", help="launch local Blackhole VIZ web UI")
  p.add_argument("--host", default="127.0.0.1")
  p.add_argument("--port", type=int, default=8000)
  p.add_argument("--html", metavar="PATH", help="write standalone self-contained HTML report")
  args = p.parse_args(argv)
  if args.serve:
    return serve(args.file, host=args.host, port=args.port)
  data = load(args.file)
  if args.html:
    Path(args.html).write_text(render_html(data), encoding="utf-8")
    return print(f"wrote {args.html}")
  rows = _group_rows(data, args.target)
  if not args.target:
    return print(render_overview(rows))
  for row in rows:
    print(
      render_detail(
        row,
        stage=args.stage,
        diff=args.diff,
        show_mem=args.mem,
        show_kpn=args.kpn,
        show_precision=args.precision,
        asm_filter=args.asm,
        show_workers=args.workers,
        grid=args.grid,
      )
    )


if __name__ == "__main__":
  main()
