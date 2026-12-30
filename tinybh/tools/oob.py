"""Out-of-band X280 continuous hardware profiler (9 idle harts across C1..C3)."""
from __future__ import annotations
import collections
import contextlib
import struct
from typing import Any, Sequence
import numpy as np
from tinybh.runtime import abi
from tinybh.runtime.card import Card, TLB_SIZE, X280_CLUSTER_BASES, X280_CLUSTERS, until

_OOB_CTRL_OFF = abi.OOB_CTRL_OFF
_OOB_TILES_OFF = abi.OOB_TILES_OFF
_OOB_SNAP_OFF = abi.OOB_SNAP_OFF
_OOB_RING_OFF = abi.OOB_RING_OFF
_OOB_RING_CAP = abi.OOB_RING_CAP
_OOB_MODES = {"pc": 1, "full": 2, "counters": 3, "brisc_pc": 4}
_PROG_SLOT0 = 0x6000
_PROG_SLOT_BYTES = abi.PROG_MAX_BYTES
_RISC_NAMES = ("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2")
_OOB_DTYPE = np.dtype([
  ("mtime", "<u8"), ("tile_id", "<u4"), ("meta", "<u4"),
  ("pc", "<u4", (5,)),
  ("noc0_rd_w", "<u4"), ("noc0_wr_w", "<u4"),
  ("noc1_rd_w", "<u4"), ("noc1_wr_w", "<u4"),
  ("fpu_cyc", "<u4"), ("fpu_act", "<u4"), ("sfpu_act", "<u4"),
  ("unpack_act", "<u4"), ("pack_act", "<u4"), ("stall_act", "<u4"), ("l1_grant", "<u4"),
])
assert _OOB_DTYPE.itemsize == 80


def _to_rel_pc(pc: int) -> int | None:
  for base in (_PROG_SLOT0, _PROG_SLOT0 + _PROG_SLOT_BYTES):
    if base <= pc < base + _PROG_SLOT_BYTES:
      return pc - base
  return None


def _symbolize_pc(pc: int, insts: dict[int, dict[str, Any]] | None) -> tuple[str, str, str | None]:
  """Return `(display_asm, category, rel_pc_hex_or_none)` for a sampled RISC-V PC."""
  rel = _to_rel_pc(pc)
  if rel is not None and insts and rel in insts:
    info = insts[rel]
    return f"{pc:#06x}  {info['asm']}", str(info["cat"]), f"{rel:04x}"
  if 0x0200 <= pc < 0x4800:
    from tinybh.tools.disasm import symbolize_fw_pc
    _, label, cat = symbolize_fw_pc(pc)
    return f"{pc:#06x}  {label}", cat, None
  return f"{pc:#06x}", ("scalar" if rel is not None else "fw_sync"), (f"{rel:04x}" if rel is not None else None)


class OobTrace:
  """Decoded trace captured by the out-of-band X280 hardware profiler."""
  def __init__(self, samples: np.ndarray, total_captured: int, duration_us: float, tiles: tuple[int, ...], mode: str,
               sfpu_snap: dict[int, tuple[int, int]] | None = None):
    self.samples = samples
    self.total_captured = int(total_captured)
    self.duration_us = float(duration_us)
    self.tiles = tiles
    self.mode = mode
    self.sfpu_snap = sfpu_snap

  @property
  def n_samples(self) -> int:
    """Number of hardware samples retained in the ring buffer."""
    return int(self.samples.shape[0])

  @property
  def rate_khz(self) -> float:
    """Aggregate hardware sampling rate across all tiles in kHz."""
    return (self.total_captured / self.duration_us) * 1e3 if self.duration_us > 0 else 0.0

  @property
  def per_tile_khz(self) -> float:
    """Average per-tile sampling rate in kHz."""
    return self.rate_khz / max(1, len(self.tiles))

  def slice_time(self, t0_mtime: int, t1_mtime: int) -> OobTrace:
    """Return a sub-trace restricted to `[t0_mtime, t1_mtime]` (50 MHz CLINT mtime ticks)."""
    if not self.samples.size:
      return self
    m = self.samples["mtime"]
    # Pad +/- 25 ticks (0.5 us) to capture boundary counter endpoints cleanly
    lo = int(np.searchsorted(m, max(0, int(t0_mtime) - 25), side="left"))
    hi = int(np.searchsorted(m, int(t1_mtime) + 25, side="right"))
    sub = self.samples[lo:hi]
    dur = max(0.0, (t1_mtime - t0_mtime) * 0.02)
    # Propagate idle start/stop SFPU snapshot when this slice spans essentially the whole capture
    snap = self.sfpu_snap if (self.sfpu_snap and self.duration_us > 0 and dur >= 0.65 * self.duration_us) else None
    return OobTrace(sub, int(sub.shape[0]), dur if dur > 0 else self.duration_us, self.tiles, self.mode, sfpu_snap=snap)

  def _slice(self, tile_id: int | None = None, *, kernel_only: bool = False) -> np.ndarray:
    s = self.samples
    if tile_id is not None:
      s = s[s["tile_id"] == tile_id]
    if kernel_only and s.size:
      mask = np.any(s["pc"] >= _PROG_SLOT0, axis=1)
      if np.any(mask):
        s = s[mask]
    return s

  @staticmethod
  def _diagnose(fpu_pct: float | None, sfpu_pct: float | None, unpack_pct: float | None, pack_pct: float | None,
                stall_pct: float | None, n0_gbps: float, n1_gbps: float, skew: float) -> str:
    notes = []
    if fpu_pct is not None:
      sf, un, pk = sfpu_pct or 0.0, unpack_pct or 0.0, pack_pct or 0.0
      if fpu_pct >= 70.0: notes.append(f"FPU-bound ({fpu_pct:.1f}%)")
      elif sf >= 65.0: notes.append(f"SFPU-bound ({sf:.1f}%)")
      elif n0_gbps + n1_gbps >= 200.0: notes.append(f"NoC/DRAM-bound ({n0_gbps + n1_gbps:.0f} GB/s)")
      elif pk >= 60.0 and max(fpu_pct, sf) < 40.0: notes.append(f"Pack-bound ({pk:.1f}%)")
      elif un >= 60.0 and max(fpu_pct, sf) < 40.0: notes.append(f"Unpack-bound ({un:.1f}%)")
      elif stall_pct is not None and stall_pct >= 40.0 and max(fpu_pct, sf) < 40.0: notes.append(f"Stall-bound ({stall_pct:.1f}%)")
      elif max(fpu_pct, sf, un, pk) < 20.0: notes.append("DMA/sync/launch-bound")
    if skew >= 1.25: notes.append(f"worker skew {skew:.2f}x")
    return " · ".join(notes) or "balanced"

  def summary(self, *, tile_id: int | None = None, kernel_only: bool = True, per_worker: bool = False) -> dict[str, Any]:
    """Compute live FPU/SFPU/UNPACK/PACK/STALL/L1%, NoC0/NoC1 KiB & GB/s, per-worker skew, and sampling rate."""
    out: dict[str, Any] = {
      "mode": self.mode,
      "n_tiles": len(self.tiles),
      "samples_retained": self.n_samples,
      "samples_total": self.total_captured,
      "duration_us": round(self.duration_us, 2),
      "rate_khz": round(self.rate_khz, 1),
      "per_tile_khz": round(self.per_tile_khz, 2),
    }
    if not self.samples.size:
      return out
    tids = (tile_id,) if tile_id is not None else tuple(sorted(set(int(x) for x in self.samples["tile_id"])))
    if not tids:
      return out
    fpu_cyc_tot = fpu_act_tot = sfpu_cyc_tot = sfpu_tot = unp_tot = pck_tot = stall_tot = l1g_tot = 0
    n0r_tot = n0w_tot = n1r_tot = n1w_tot = 0
    active_us_max = 0.0
    cycles_map: dict[int, int] = {}
    workers_map: dict[int, dict[str, Any]] = {}
    for tid in tids:
      s = self._slice(tid, kernel_only=kernel_only)
      if s.shape[0] < 2:
        continue
      active_us_max = max(active_us_max, float(s["mtime"][-1] - s["mtime"][0]) * 0.02)
      fc = int(np.uint32(s["fpu_cyc"][-1] - s["fpu_cyc"][0]))
      fa = int(np.uint32(s["fpu_act"][-1] - s["fpu_act"][0]))
      un = int(np.uint32(s["unpack_act"][-1] - s["unpack_act"][0]))
      pk = int(np.uint32(s["pack_act"][-1] - s["pack_act"][0]))
      st = int(np.uint32(s["stall_act"][-1] - s["stall_act"][0]))
      l1 = int(np.uint32(s["l1_grant"][-1] - s["l1_grant"][0]))
      n0r = int(np.uint32(s["noc0_rd_w"][-1] - s["noc0_rd_w"][0]))
      n0w = int(np.uint32(s["noc0_wr_w"][-1] - s["noc0_wr_w"][0]))
      n1r = int(np.uint32(s["noc1_rd_w"][-1] - s["noc1_rd_w"][0]))
      n1w = int(np.uint32(s["noc1_wr_w"][-1] - s["noc1_wr_w"][0]))
      sf_fc, sf = self.sfpu_snap.get(tid, (0, 0)) if self.sfpu_snap else (0, 0)
      fpu_cyc_tot += fc
      fpu_act_tot += fa
      sfpu_cyc_tot += sf_fc
      sfpu_tot += sf
      unp_tot += un
      pck_tot += pk
      stall_tot += st
      l1g_tot += l1
      n0r_tot += n0r
      n0w_tot += n0w
      n1r_tot += n1r
      n1w_tot += n1w
      if fc > 0:
        cycles_map[tid] = fc
        if per_worker:
          w_entry = {
            "cycles": fc,
            "fpu_pct": round(100.0 * fa / fc, 1),
            "unpack_pct": round(100.0 * un / fc, 1),
            "pack_pct": round(100.0 * pk / fc, 1),
            "stall_pct": round(100.0 * st / fc, 1),
            "noc0_rd_kib": round(n0r * 64.0 / 1024.0, 1),
            "noc1_wr_kib": round(n1w * 64.0 / 1024.0, 1),
          }
          if sf_fc > 0:
            w_entry["sfpu_pct"] = round(min(100.0, 100.0 * sf / fc), 1)
          workers_map[tid] = w_entry
    out["active_us"] = round(active_us_max, 2)
    fpu_pct = round(100.0 * fpu_act_tot / fpu_cyc_tot, 1) if fpu_cyc_tot > 0 else None
    sfpu_pct = round(min(100.0, 100.0 * sfpu_tot / fpu_cyc_tot), 1) if (fpu_cyc_tot > 0 and sfpu_cyc_tot > 0) else None
    unpack_pct = round(100.0 * unp_tot / fpu_cyc_tot, 1) if fpu_cyc_tot > 0 else None
    pack_pct = round(100.0 * pck_tot / fpu_cyc_tot, 1) if fpu_cyc_tot > 0 else None
    stall_pct = round(100.0 * stall_tot / fpu_cyc_tot, 1) if fpu_cyc_tot > 0 else None
    l1_pct = round(100.0 * l1g_tot / fpu_cyc_tot, 1) if fpu_cyc_tot > 0 else None
    if fpu_pct is not None:
      out["fpu_pct"] = fpu_pct
      if sfpu_pct is not None: out["sfpu_pct"] = sfpu_pct
      out.update(unpack_pct=unpack_pct, pack_pct=pack_pct, stall_pct=stall_pct, l1_grant_pct=l1_pct)
    n0_gbps = round((n0r_tot * 64.0) / (active_us_max * 1e3), 2) if active_us_max > 0 else 0.0
    n1_gbps = round((n1w_tot * 64.0) / (active_us_max * 1e3), 2) if active_us_max > 0 else 0.0
    out.update(
      noc0_rd_kib=round(n0r_tot * 64.0 / 1024.0, 1), noc0_wr_kib=round(n0w_tot * 64.0 / 1024.0, 1),
      noc1_rd_kib=round(n1r_tot * 64.0 / 1024.0, 1), noc1_wr_kib=round(n1w_tot * 64.0 / 1024.0, 1),
      noc0_rd_gbps=n0_gbps, noc1_wr_gbps=n1_gbps,
    )
    skew = 1.0
    if cycles_map:
      vals = sorted(cycles_map.values())
      low, med, high = vals[0], vals[len(vals) // 2], vals[-1]
      skew = round(high / low, 2) if low else 1.0
      out["cyc_min"], out["cyc_med"], out["cyc_max"], out["skew"] = low, med, high, skew
    out["diagnosis"] = self._diagnose(fpu_pct, sfpu_pct, unpack_pct, pack_pct, stall_pct, n0_gbps, n1_gbps, skew)
    if per_worker:
      out["cycles"] = cycles_map
      out["workers"] = workers_map
    return out

  @staticmethod
  def _analyze_prog(prog: Any) -> list[dict[str, Any]]:
    img = prog.image if hasattr(prog, "image") else (prog if isinstance(prog, (bytes, bytearray)) else None)
    if not img:
      return [{"insts": {}, "loops": []} for _ in range(5)]
    from tinybh.tools.disasm import analyze_image
    return analyze_image(bytes(img))

  def pc_hotspots(
    self,
    prog: Any = None,
    *,
    tile_id: int | None = None,
    top: int = 5,
    kernel_only: bool = True,
    _analysis: list[dict[str, Any]] | None = None,
  ) -> dict[str, list[dict[str, Any]]]:
    """Per-RISC top-K live PCs with percentages, category, and symbolized RV32/Tensix/firmware disassembly."""
    s = self._slice(tile_id, kernel_only=kernel_only)
    if s.shape[0] == 0:
      return {r: [] for r in _RISC_NAMES}
    analysis = _analysis if _analysis is not None else self._analyze_prog(prog)
    out: dict[str, list[dict[str, Any]]] = {}
    n = int(s.shape[0])
    for r_idx, rname in enumerate(_RISC_NAMES):
      insts = analysis[r_idx]["insts"]
      cnt = collections.Counter(int(x) for x in s["pc"][:, r_idx])
      entries = []
      for pc, c in cnt.most_common(top):
        asm_s, cat, rel_hex = _symbolize_pc(pc, insts)
        item: dict[str, Any] = {"pc": f"{pc:#06x}", "pct": round(100.0 * c / n, 1), "count": c, "asm": asm_s, "cat": cat}
        if rel_hex is not None:
          item["rel_pc"] = rel_hex
        entries.append(item)
      out[rname] = entries
    return out

  def pc_profile(
    self,
    prog: Any = None,
    *,
    tile_id: int | None = None,
    kernel_only: bool = True,
    _analysis: list[dict[str, Any]] | None = None,
  ) -> dict[str, dict[str, Any]]:
    """Full per-PC histogram (slot-folded to `rel_pc`), worker.elf symbol breakdown, 7-category activity, and hot loops."""
    from tinybh.tools.disasm import PC_CATEGORIES, symbolize_fw_pc
    s = self._slice(tile_id, kernel_only=kernel_only)
    if s.shape[0] == 0:
      return {}
    analysis = _analysis if _analysis is not None else self._analyze_prog(prog)
    n = int(s.shape[0])
    out: dict[str, dict[str, Any]] = {}
    for r_idx, rname in enumerate(_RISC_NAMES):
      insts, loops = analysis[r_idx]["insts"], analysis[r_idx]["loops"]
      raw_cnt = collections.Counter(int(x) for x in s["pc"][:, r_idx])
      rel_cnt: dict[int, int] = collections.Counter()
      fw_cnt: dict[tuple[str, str], int] = collections.Counter()
      cat_cnt: dict[str, int] = {k: 0 for k in PC_CATEGORIES}
      for pc, c in raw_cnt.items():
        rel = _to_rel_pc(pc)
        if rel is not None:
          rel_cnt[rel] += c
          cat = insts[rel]["cat"] if rel in insts else "scalar"
          cat_cnt[cat] = cat_cnt.get(cat, 0) + c
        elif 0x0200 <= pc < 0x4800:
          sym, _, cat = symbolize_fw_pc(pc)
          fw_cnt[(sym, cat)] += c
          cat_cnt[cat] = cat_cnt.get(cat, 0) + c
        else:
          cat_cnt["fw_sync"] += c
      pcs_map = {
        f"{rel:04x}": {"pct": round(100.0 * c / n, 2), "count": c, "cat": insts[rel]["cat"] if rel in insts else "scalar"}
        for rel, c in sorted(rel_cnt.items(), key=lambda kv: (-kv[1], kv[0]))
      }
      fw_list = [{"sym": sym, "cat": cat, "pct": round(100.0 * c / n, 1), "count": c} for (sym, cat), c in fw_cnt.most_common(10)]
      cats_pct = {k: round(100.0 * cat_cnt[k] / n, 1) for k in PC_CATEGORIES if cat_cnt[k] > 0}
      loop_rows = []
      for lo, hi, lcat, ldesc in loops:
        lc = sum(c for rel, c in rel_cnt.items() if lo <= rel <= hi)
        if lc > 0 and (100.0 * lc / n) >= 1.0:
          loop_rows.append({
            "range": f"L_{lo:x}..{hi:04x}", "pc": f"{lo:04x}", "cat": lcat,
            "pct": round(100.0 * lc / n, 1), "count": lc, "desc": ldesc,
          })
      loop_rows.sort(key=lambda x: (-x["count"], x["pc"]))
      out[rname] = {"total": n, "pcs": pcs_map, "fw": fw_list, "cats": cats_pct, "loops": loop_rows[:6]}
    return out

  def timeseries(self, *, tile_id: int = 0, buckets: int = 8, kernel_only: bool = True) -> list[dict[str, Any]]:
    """Phase-by-phase FPU%, stall%, NoC0/NoC1 traffic, and dominant TRISC1 PC over the captured window."""
    s = self._slice(tile_id, kernel_only=kernel_only)
    if s.shape[0] < 2:
      return []
    nb = min(buckets, max(1, s.shape[0] // 2))
    t0_base = int(s["mtime"][0])
    rows = []
    for bi in range(nb):
      lo, hi = (bi * s.shape[0]) // nb, ((bi + 1) * s.shape[0]) // nb - 1
      if hi <= lo:
        continue
      a, b = s[lo], s[hi]
      bc = int(np.uint32(b["fpu_cyc"] - a["fpu_cyc"]))
      bf = int(np.uint32(b["fpu_act"] - a["fpu_act"]))
      bun = int(np.uint32(b["unpack_act"] - a["unpack_act"]))
      bpk = int(np.uint32(b["pack_act"] - a["pack_act"]))
      bs = int(np.uint32(b["stall_act"] - a["stall_act"]))
      br = int(np.uint32(b["noc0_rd_w"] - a["noc0_rd_w"]))
      bw = int(np.uint32(b["noc1_wr_w"] - a["noc1_wr_w"]))
      rows.append({
        "t0_us": round((int(a["mtime"]) - t0_base) * 0.02, 1),
        "t1_us": round((int(b["mtime"]) - t0_base) * 0.02, 1),
        "fpu_pct": round(100.0 * bf / bc, 1) if bc else 0.0,
        "unpack_pct": round(100.0 * bun / bc, 1) if bc else 0.0,
        "pack_pct": round(100.0 * bpk / bc, 1) if bc else 0.0,
        "stall_pct": round(100.0 * bs / bc, 1) if bc else 0.0,
        "noc0_rd_kib": round(br * 64.0 / 1024.0, 1),
        "noc1_wr_kib": round(bw * 64.0 / 1024.0, 1),
        "trisc1_pc": f"{int(b['pc'][3]):#06x}",
      })
    return rows

  def to_dict(self, prog: Any = None, *, tile_id: int | None = None, buckets: int = 8, per_worker: bool = True) -> dict[str, Any]:
    """Serialize summary metrics, PC hotspots, full PC profile, and phase time-series into a dict."""
    tid = self.tiles[0] if (tile_id is None and self.tiles) else (tile_id or 0)
    analysis = self._analyze_prog(prog)
    return {
      "summary": self.summary(tile_id=tile_id, per_worker=per_worker),
      "hotspots": self.pc_hotspots(prog=prog, tile_id=tile_id, _analysis=analysis),
      "pc_profile": self.pc_profile(prog=prog, tile_id=tile_id, _analysis=analysis),
      "timeseries": self.timeseries(tile_id=tid, buckets=buckets),
    }


class OobProfiler:
  """Zero-perturbation out-of-band hardware profiler running on idle X280 Aux harts (Clusters 1-3).

  Reads live 5-RISC PCs (`0xFFB13138..3148`), NoC0/NoC1 NIU bandwidth counters (`0xFFB20200`/`0xFFB30200`),
  and live Tensix hardware PMCs (`0xFFB12100`) purely read-only over pre-mapped 2 MiB TLB windows into
  local coherent L3 rings (~11-26M samples/s across all 140 workers with <0.1% kernel impact).
  """
  def __init__(
    self,
    card: Card,
    tiles: Sequence[int] | None = None,
    *,
    mode: str = "full",
    period_us: float = 0.0,
    n_harts: int = 3,
    noc_mode: int = 2,
    live_pmc: bool = True,
    clusters: Sequence[int] | None = None,
  ):
    if mode not in _OOB_MODES:
      raise ValueError(f"unknown OOB mode {mode!r}; expected one of {tuple(_OOB_MODES)}")
    self.card = card
    self.mode = mode
    self._mode_code = _OOB_MODES[mode]
    self.tiles = tuple(range(len(card.workers)) if tiles is None else (int(t) for t in tiles))
    if len(set(self.tiles)) != len(self.tiles) or any(t < 0 or t >= len(card.workers) for t in self.tiles):
      raise ValueError("expected distinct worker IDs within the card grid")
    avail = [cid for cid in (1, 2, 3) if X280_CLUSTERS[cid] in getattr(card, "_x280_clusters", ())]
    if clusters is not None:
      avail = list(dict.fromkeys(cid for cid in clusters if cid in avail))
    self._clusters = tuple(avail[:len(self.tiles)])
    self._n_harts = max(1, min(3, int(n_harts)))
    self._period_ticks = max(0, int(round(period_us * 50.0)))
    self._noc_mode = int(noc_mode)
    self._live_pmc = bool(live_pmc)
    self._running = False
    self._per_c: dict[int, list[int]] = {}
    self._sfpu0: dict[int, tuple[int, int]] | None = None
    self.trace: OobTrace | None = None
    if self._clusters and self.tiles:
      self._configure()

  def _snapshot_sfpu(self) -> dict[int, tuple[int, int]]:
    # Idle read-only snapshot of hardware SFPU counter (sel=1 in FPU block) across all assigned tiles (~10 us).
    w0 = self.card.workers[0]
    self.card.write32(self.card.all_tiles, 0xFFB1201C, 1 << 8)
    _ = self.card.read32(w0, 0xFFB1201C)
    for cid in self._clusters:
      self.card.write32(X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid] + _OOB_CTRL_OFF, 3)
    out: dict[int, tuple[int, int]] = {}
    for cid in self._clusters:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      until(f"X280 C{cid} OOB SFPU snap", lambda ct=ct, b=base: self.card.read32(ct, b + _OOB_CTRL_OFF) == 0 or None, 2.0)
      tlist = self._per_c[cid]
      if tlist:
        raw = bytes(self.card.at(ct, base + _OOB_SNAP_OFF, "B")[:len(tlist) * 8])
        vals = struct.unpack(f"<{len(tlist) * 2}I", raw)
        for i, wid in enumerate(tlist):
          out[wid] = (vals[2 * i], vals[2 * i + 1])
    self.card.write32(self.card.all_tiles, 0xFFB1201C, 0)
    _ = self.card.read32(w0, 0xFFB1201C)
    return out

  def _start_live_pmcs(self) -> None:
    # Start all 5 Tensix hardware counter blocks once out-of-band (zero worker.bin involvement).
    # Mode register offsets: INSTRN=0x04, UNPACK=0x10, FPU=0x1C, L1=0x34, PACK=0xF4.
    regs = self.card.at(self.card.all_tiles, 0xFFB12000, "I")
    regs[0x68 // 4] = 0
    regs[0x218 // 4] = regs[0x218 // 4] & ~0x70  # L1 bank 0
    for mode_off in (0x04, 0x10, 0x1C, 0x34, 0xF4):
      regs[mode_off // 4 - 1] = 0xFFFFFFFF
      regs[mode_off // 4] = 0
      regs[mode_off // 4 + 1] = 0
    regs[0x04 // 4] = 283 << 8  # INSTRN: ANY_THREAD_STALL
    regs[0x10 // 4] = 7 << 8    # UNPACK: UNPACK0_BUSY_THREAD0
    regs[0xF4 // 4] = 18 << 8   # PACK: PACKER_BUSY
    regs[0x1C // 4] = 0 << 8    # FPU: FPU active cycles (SFPU read at idle start/stop)
    regs[0x34 // 4] = 256 << 8  # L1: L1_0_UNPACKER_0_GRANT
    for ctrl_off in (0x08, 0x14, 0x20, 0x38, 0xF8):
      regs[ctrl_off // 4] = 1

  def _configure(self) -> None:
    self._per_c = {cid: [] for cid in self._clusters}
    for i, wid in enumerate(self.tiles):
      self._per_c[self._clusters[i % len(self._clusters)]].append(wid)
    for cid in self._clusters:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      tlist = self._per_c[cid]
      if tlist:
        descs = [((wid << 16) | (self.card.workers[wid][1] << 6) | self.card.workers[wid][0]) for wid in tlist]
        raw_d = struct.pack(f"<{len(descs)}I", *descs)
        self.card.at(ct, base + _OOB_TILES_OFF, "B")[:len(raw_d)] = raw_d
      ctrl = self.card.at(ct, base + _OOB_CTRL_OFF, "I")
      ctrl[1], ctrl[2], ctrl[3], ctrl[4], ctrl[5], ctrl[6] = self._mode_code, len(tlist), self._n_harts, self._period_ticks, self._noc_mode, 0
      ctrl[0] = 2  # program pre-mapped 2M TLBs 40..179
    for cid in self._clusters:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      until(f"X280 C{cid} OOB TLB init", lambda ct=ct, b=base: self.card.read32(ct, b + _OOB_CTRL_OFF) == 0 or None, 2.0)

  def start(self) -> OobProfiler:
    """Enable Tensix PMCs (when configured) and start continuous out-of-band X280 sampling."""
    if not self._clusters or not self.tiles:
      return self
    self._sfpu0 = None
    if self._live_pmc and self._mode_code in (2, 3):
      self._start_live_pmcs()
      self._sfpu0 = self._snapshot_sfpu()
    for cid in self._clusters:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      self.card.write32(ct, base + _OOB_CTRL_OFF + 0x18, 0)  # reset head
      self.card.write32(ct, base + _OOB_CTRL_OFF, 1)         # start sampling
    self._running = True
    return self

  def stop(self) -> OobTrace:
    """Stop X280 sampling, drain all cluster L3 rings, and return a time-sorted `OobTrace`."""
    if not self._clusters or not self.tiles or not self._running:
      self.trace = OobTrace(np.empty(0, dtype=_OOB_DTYPE), 0, 0.0, self.tiles, self.mode)
      return self.trace
    for cid in self._clusters:
      self.card.write32(X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid] + _OOB_CTRL_OFF, 0)
    chunks: list[np.ndarray] = []
    total_captured = 0
    dt_us = 0.0
    for cid in self._clusters:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      until(f"X280 C{cid} OOB stop", lambda ct=ct, b=base: self.card.read32(ct, b + _OOB_CTRL_OFF + 0x1C) == 0 or None, 2.0)
      raw_hdr = bytes(self.card.at(ct, base + _OOB_CTRL_OFF, "B")[:48])
      _, _, _, _, _, _, head, _, t0, t1 = struct.unpack("<8IQQ", raw_hdr)
      total_captured += head
      if t1 > t0:
        dt_us = max(dt_us, (t1 - t0) * 0.02)
      take = min(head, _OOB_RING_CAP)
      if take:
        # The ring starts 1 MiB into a 2 MiB MMIO window. Samples may straddle its end.
        addr, size = base + _OOB_RING_OFF, take * _OOB_DTYPE.itemsize
        first = min(size, TLB_SIZE - addr % TLB_SIZE)
        raw_ring = bytes(self.card.at(ct, addr)[:first])
        if size > first: raw_ring += bytes(self.card.at(ct, addr + first)[:size - first])
        chunks.append(np.frombuffer(raw_ring, dtype=_OOB_DTYPE))
    sfpu_delta: dict[int, tuple[int, int]] | None = None
    if self._sfpu0 is not None:
      sfpu1 = self._snapshot_sfpu()
      sfpu_delta = {
        wid: ((sfpu1[wid][0] - c0) & 0xFFFFFFFF, (sfpu1[wid][1] - s0) & 0xFFFFFFFF)
        for wid, (c0, s0) in self._sfpu0.items() if wid in sfpu1
      }
      self._sfpu0 = None
    self._running = False
    arr = np.concatenate(chunks) if chunks else np.empty(0, dtype=_OOB_DTYPE)
    if arr.size:
      arr = arr[np.argsort(arr["mtime"], kind="stable")]
    self.trace = OobTrace(arr, total_captured, dt_us, self.tiles, self.mode, sfpu_snap=sfpu_delta)
    return self.trace

  def __enter__(self) -> OobProfiler:
    return self.start()

  def __exit__(self, exc_type, exc, tb) -> None:
    if self._running:
      self.stop()


@contextlib.contextmanager
def oob_profile(
  card: Card,
  tiles: Sequence[int] | None = None,
  *,
  mode: str = "full",
  period_us: float = 0.0,
  n_harts: int = 3,
  noc_mode: int = 2,
  live_pmc: bool = True,
):
  """Context manager capturing a zero-impact out-of-band X280 trace around any workload."""
  prof = OobProfiler(card, tiles, mode=mode, period_us=period_us, n_harts=n_harts, noc_mode=noc_mode, live_pmc=live_pmc)
  prof.start()
  try:
    yield prof
  finally:
    prof.stop()


def x280_stats(card: Card) -> dict[str, Any]:
  """Read live X280 dispatch, copy, sampler, and cycle-breakdown counters directly from coherent L3."""
  raw = bytes(card._x280_win.mv[abi.X280_STATS_OFF:abi.X280_STATS_OFF + 208])
  u32s = struct.unpack_from("<12I", raw, 0)
  u64s = struct.unpack_from("<6Q", raw, 48)
  traps = struct.unpack_from("<12Q", raw, 96)
  s_rd, s_cmp = struct.unpack_from("<2Q", raw, 192)
  return {
    "cp_work_done": u32s[0], "cp_prog_count": u32s[1], "cp_code_gen": u32s[2],
    "cp_exec_count": u32s[3], "dma_copy_count": u32s[4], "cpu_call_count": u32s[5],
    "khz": u32s[6], "n_workers": u32s[7], "n_banks": u32s[8], "prof_head": u32s[9],
    "prof_enable": u32s[10], "last_sample_tok": u32s[11],
    "cp_launch_us": u64s[0] / 50.0, "cp_wait_us": u64s[1] / 50.0, "cp_code_us": u64s[2] / 50.0,
    "dma_bytes": u64s[3], "dma_us": u64s[4] / 50.0, "cpu_call_us": u64s[5] / 50.0,
    "sample_read_us": s_rd / 50.0, "sample_compute_us": s_cmp / 50.0,
    "traps": [(traps[i], traps[4 + i], traps[8 + i]) for i in range(4)],
  }


def x280_profile(card: Card, limit: int = 256) -> list[dict[str, int | float]]:
  """Read recent hardware profiler events recorded by X280 (20 ns mtime resolution)."""
  head = int(card._x280_win.view(abi.X280_STATS_OFF + 36, 4, fmt="I").mv[0])
  n = min(head, abi.X280_PROF_CAP, limit)
  out = []
  for k in range(head - n, head):
    off = abi.X280_PROF_OFF + (k % abi.X280_PROF_CAP) * 32
    t0, t1, seq, op, aux0, aux1 = struct.unpack_from("<QQIIII", card._x280_win.mv, off)
    out.append({"seq": seq, "opcode": op, "start_us": t0 / 50.0, "dur_us": (t1 - t0) / 50.0, "aux0": aux0, "aux1": aux1})
  return out


def hang_report(card: Card, *, max_workers: int = 8) -> str:
  """Inspect X280 and worker L1 status registers to format a diagnostic hang report."""
  from tinybh.runtime.card import SOFT_RESET
  errors = 0
  def read(core, addr: int) -> int | None:
    nonlocal errors
    try: return int(card.read32(core, addr))
    except Exception:
      errors += 1
      return None
  def fmt(v): return "?" if v is None else str(v) if v < 10 else hex(v)
  def fields(st): return " ".join(f"{k}={fmt(v)}" for k, v in st.items())
  lines = ["Blackhole hang snapshot"]
  hdr = card._x280_win.view(abi.X280_CTRL_OFF, 0x30, fmt="I").mv
  st = x280_stats(card)
  cols = [hex(int(card._x280_win.view(abi.X280_COL_DONE_OFF + 16 * i, 4, fmt="I").mv[0])) for i in range(card.grid.cols)]
  lines += [f"  X280 {abi.X280_TILE} WPTR={hdr[0]} RPTR={hdr[1]} READY={hdr[8]} timeline={card.tl[0]}/{card.tl[1]}",
            f"  exec={st['cp_exec_count']} work_done={st['cp_work_done']} copies={st['dma_copy_count']} bytes={st['dma_bytes']}",
            f"  col_done: {' '.join(cols)} traps={st['traps']}"]
  status = (("WORK_READY", abi.WORK_READY), ("STEP_EPOCH", abi.STEP_EPOCH), ("NCRISC_GO", abi.NCRISC_GO),
            ("TRISC_BOOT", abi.TRISC_BOOT), ("SOFT_RESET", SOFT_RESET))
  idle, stuck, unknown = 0, [], []
  for core in card.workers:
    st = {k: read(core, a) for k, a in status}
    if st["WORK_READY"] == 0 or st["STEP_EPOCH"] or st["NCRISC_GO"] or st["TRISC_BOOT"] == 0 or st["SOFT_RESET"]: stuck.append((core, st))
    elif None in st.values(): unknown.append(core)
    else: idle += 1
  lines.append(f"  workers: {idle} idle, {len(stuck)} stuck, {len(unknown)} unknown")
  if unknown: lines.append("  unreadable: " + ", ".join(map(str, unknown)))
  for core, st in stuck[:max(0, max_workers)]:
    before = errors
    cb = [f"{a:#x}={fmt(v)}" for a in range(abi.KERNEL_CTRL, abi.KERNEL_CTRL + 0x100, 4) if (v := read(core, a))]
    if errors > before: cb.append(f"{errors - before} unreadable")
    lines += [f"  {core} {fields(st)}", "    CB: " + (" ".join(cb) or "all zero")]
  if len(stuck) > max_workers: lines.append("  other stuck: " + ", ".join(str(c) for c, _ in stuck[max_workers:]))
  if errors: lines.append(f"  {errors} read errors (?)")
  return "\n".join(lines)
