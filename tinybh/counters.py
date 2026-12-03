"""Per-kernel hardware counters: Tensix perf counters (FPU/SFPU, unpack, pack, L1, coprocessor stalls) on every worker
and NoC NIU traffic counters on workers and DRAM ports.

Boot the Device with TINYBH_PERF_COUNTERS=1 (set before importing tinybh): the worker firmware then starts every
counter bank when a launch reaches a core and stops it once all five RISCs of that core are done, so the Tensix counters
cover exactly that core's share of the kernel. NIU counters run freely; they are differenced around each launch.

    counters = HwCounters(dev)
    for s in step_graph(graph, counters): print(s.name, s.us, s.fpu_util, s.dram_rd_bytes)

step_graph replays a captured Graph one launch at a time (same order, same arguments) and samples after each.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Iterator, Sequence

import numpy as np

from . import fw
from .hcq import Graph

DEBUG = 0xFFB12000
# (ref_period, mode, control, out_l, out_h) offsets of each bank (tt-1xx RISCV_DEBUG_REG_PERF_CNT_*)
BANKS = {"instrn": (0x0, 0x4, 0x8, 0x100, 0x104), "unpack": (0xC, 0x10, 0x14, 0x108, 0x10C),
         "fpu": (0x18, 0x1C, 0x20, 0x120, 0x124), "l1": (0x30, 0x34, 0x38, 0x118, 0x11C),
         "pack": (0xF0, 0xF4, 0xF8, 0x110, 0x114)}
MUX_CTRL, L1_MUX_MASK = 0x218, 0x7 << 4
PERF_CNT_ALL = 0x3C  # starts only INSTRN and FPU and leaves them running; kept at 0
# The INSTRN, UNPACK and PACK banks stop with the Tensix clock gated; FPU and L1 always count, so the L1 bank's
# reference count is the length of a core's counter window (its share of the launch).
# Event selects (tt-llk tools/include/perf_counters/blackhole.h). Busy/wait counters count cycles; *_STARTED, *_REQ and
# THREAD_INSTRUCTIONS count events.
EVENTS: dict[str, tuple[str, int]] = {
  "fpu": ("fpu", 0), "sfpu": ("fpu", 1), "math": ("fpu", 257),
  "math_src_ready": ("unpack", 0), "math_not_d2s_stalled": ("unpack", 1),
  "math_instr_started": ("unpack", 3), "math_instr_avail": ("unpack", 4),
  "srcb_write_req": ("unpack", 5), "srca_write_req": ("unpack", 6),
  "unpack0_busy": ("unpack", 7), "unpack1_busy": ("unpack", 8),
  "pack_dest_read_req": ("pack", 11), "pack_busy": ("pack", 18),
  # L1 mux 0: unpacker 0 port, the RISC and TRISC TDMA bundles, NoC ring 0 in/out (cycles with a request at the port)
  "l1_unpacker0": ("l1", 0), "l1_risc": ("l1", 2), "l1_trisc": ("l1", 3),
  "l1_noc0_out0": ("l1", 4), "l1_noc0_out1": ("l1", 5), "l1_noc0_in0": ("l1", 6), "l1_noc0_in1": ("l1", 7),
  "l1_unpacker0_grant": ("l1", 256), "l1_noc0_in0_grant": ("l1", 262), "l1_noc0_in1_grant": ("l1", 263),
  # coprocessor threads: 0 unpack, 1 math, 2 pack
  "stall_t0": ("instrn", 24), "stall_t1": ("instrn", 25), "stall_t2": ("instrn", 26),
  "wait_srca_clear": ("instrn", 27), "wait_srcb_clear": ("instrn", 28),
  "wait_srca_valid": ("instrn", 29), "wait_srcb_valid": ("instrn", 30),
  "wait_unpack_idle_t0": ("instrn", 32), "wait_math_idle_t0": ("instrn", 34), "wait_sem_t0": ("instrn", 35),
  "wait_semfull_t0": ("instrn", 36), "wait_math_idle_t1": ("instrn", 43), "wait_sem_t1": ("instrn", 44),
  "wait_semfull_t1": ("instrn", 45), "wait_sfpu_idle_t1": ("instrn", 48),
  "wait_pack_idle_t2": ("instrn", 51), "wait_math_idle_t2": ("instrn", 52), "wait_sem_t2": ("instrn", 53),
  "wait_semfull_t2": ("instrn", 54),
  "math_avail_t1": ("instrn", 16), "unpack_avail_t0": ("instrn", 18), "pack_avail_t2": ("instrn", 23),
  "instrs_t0": ("instrn", 256), "instrs_t1": ("instrn", 264), "instrs_t2": ("instrn", 272),
}
# NIU counters (NOC_STATUS index): worker initiator side, worker target side, DRAM port target side
NIU = (0xFFB20000, 0xFFB30000)  # NoC0, NoC1
NIU_MST = {"rd_words": 0x3, "rd_reqs": 0x5, "np_wr_words": 0x8, "p_wr_words": 0x9, "np_wr_reqs": 0xA, "p_wr_reqs": 0xB}
NIU_SLV = {"slv_rd_words": 0x33, "slv_rd_reqs": 0x35, "slv_np_wr_words": 0x38, "slv_p_wr_words": 0x39}
NOC_WORD = 64  # bytes per NIU data word (a NoC flit; calibrated: 104 cores x 4 KiB DRAM reads = 6656 words)


def _coord(packed: int) -> tuple[int, int]: return packed & 63, packed >> 6


@dataclasses.dataclass
class Sample:
  """Counters of one launch. Tensix events are [workers] arrays of cycles/events on each participating core."""
  name: str
  index: int
  us: float                      # isolated kernel time (CP timestamps around this launch alone)
  workers: list[tuple[int, int]]
  cycles: np.ndarray             # [workers] cycles each core spent in the launch (counter window)
  ev: dict[str, np.ndarray]      # Tensix events per worker
  noc: dict[str, np.ndarray]     # worker NIU deltas [2 nocs, workers] per counter
  dram: dict[str, np.ndarray]    # DRAM port NIU deltas [2 nocs, ports]
  aiclk_mhz: float

  @property
  def kernel_cycles(self) -> float: return self.us * self.aiclk_mhz
  def frac(self, event: str) -> float:
    """Mean over participating cores of event / that core's own active cycles."""
    c = np.maximum(self.cycles, 1)
    return float(np.mean(self.ev[event] / c))
  def frac_kernel(self, event: str) -> float:
    """Sum of event over cores / (cores * kernel cycles): utilization of the kernel's whole launch time."""
    return float(self.ev[event].sum() / max(1.0, len(self.workers) * self.kernel_cycles))
  @property
  def dram_rd_bytes(self) -> int: return int(self.dram["slv_rd_words"].sum()) * NOC_WORD
  @property
  def dram_wr_bytes(self) -> int: return int((self.dram["slv_np_wr_words"] + self.dram["slv_p_wr_words"]).sum()) * NOC_WORD
  @property
  def noc_rd_bytes(self) -> int: return int(self.noc["rd_words"].sum()) * NOC_WORD        # bytes workers pulled in (DRAM + L1)
  @property
  def noc_wr_bytes(self) -> int: return int((self.noc["np_wr_words"] + self.noc["p_wr_words"]).sum()) * NOC_WORD
  @property
  def l1_served_bytes(self) -> int: return int(self.noc["slv_rd_words"].sum()) * NOC_WORD  # bytes other cores read from workers


class HwCounters:
  def __init__(self, dev: Any, *, l1_mux: int = 0, events: Sequence[str] | None = None):
    if not fw.PERF_COUNTERS:
      raise RuntimeError("set TINYBH_PERF_COUNTERS=1 before importing tinybh so the workers bracket launches with the counters")
    self.dev, self.card = dev, dev.card
    self.events = list(events or EVENTS)
    self.by_bank: dict[str, list[tuple[str, int]]] = {}
    for e in self.events:
      bank, sel = EVENTS[e]
      self.by_bank.setdefault(bank, []).append((e, sel))
    self.dram_ports = [_coord(c) for c in fw.DRAM_PORT_COORDS[:3 * dev.dram_banks]]
    self._baseline: dict[tuple, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for core in dev.workers:
      self.card.write32(core, DEBUG + PERF_CNT_ALL, 0)
      for rp, mode, *_ in BANKS.values():
        self.card.write32(core, DEBUG + rp, 0xFFFFFFFF)
        self.card.write32(core, DEBUG + mode, 0)
      mux = self.card.read32(core, DEBUG + MUX_CTRL)
      self.card.write32(core, DEBUG + MUX_CTRL, (mux & ~L1_MUX_MASK) | (l1_mux << 4 & L1_MUX_MASK))

  def _niu(self, cores, idx: dict[str, int]) -> dict[str, np.ndarray]:
    rd = self.card.read32
    out = {k: np.zeros((2, len(cores)), np.int64) for k in idx}
    for j, core in enumerate(cores):
      for n, base in enumerate(NIU):
        for k, i in idx.items(): out[k][n, j] = rd(core, base + 0x200 + 4 * i)
    return out

  def niu_snapshot(self, workers) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    return self._niu(workers, {**NIU_MST, **NIU_SLV}), self._niu(self.dram_ports, NIU_SLV)

  def niu_baseline(self, workers) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """NIU deltas of two back-to-back snapshots with nothing running: the host's own register reads, subtracted."""
    key = tuple(workers)
    if key not in self._baseline:
      runs = []
      for _ in range(3):
        n0, d0 = self.niu_snapshot(workers)
        n1, d1 = self.niu_snapshot(workers)
        runs.append((_delta(n0, n1), _delta(d0, d1)))
      self._baseline[key] = tuple({k: np.min([r[i][k] for r in runs], 0) for k in runs[0][i]} for i in (0, 1))
    return self._baseline[key]

  def read_tensix(self, workers) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rd, wr = self.card.read32, self.card.write32
    cycles = np.zeros(len(workers), np.int64)
    ev = {e: np.zeros(len(workers), np.int64) for e in self.events}
    for j, core in enumerate(workers):
      cycles[j] = rd(core, DEBUG + BANKS["l1"][3])
      for bank, sels in self.by_bank.items():
        _, mode, _, _, out_h = BANKS[bank]
        for e, sel in sels:
          wr(core, DEBUG + mode, sel << 8)
          while rd(core, DEBUG + mode) != sel << 8: pass
          ev[e][j] = rd(core, DEBUG + out_h)
    return cycles, ev


def _delta(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
  return {k: (b[k] - a[k]) & 0xFFFFFFFF for k in a}


def launch_graphs(graph: Graph) -> list[Graph]:
  """One profiled single-launch Graph per launch of `graph` (built once, cached on the graph)."""
  cached = getattr(graph, "_single_launch_graphs", None)
  if cached is not None: return cached
  if graph.vars: raise ValueError("step_graph supports graphs without symbolic variables")
  out = []
  for launch in graph.launches:
    g = Graph(graph.device, profile=True)
    g.launches = [launch]
    g._build()
    out.append(g)
  graph._single_launch_graphs = out  # type: ignore[attr-defined]
  return out


def step_graph(graph: Graph, counters: HwCounters | None, *, timeout: float = 30.0) -> Iterator[Sample]:
  """Replay `graph` one launch at a time; yield each launch's isolated time and (with counters) its hardware counters."""
  dev = graph.device
  dev.synchronize(timeout)
  mhz = dev.aiclk_mhz
  for i, g in enumerate(launch_graphs(graph)):
    name, _kern, _block, _patches, cores = g.launches[0]
    workers, _ = dev._launch_layout(cores)
    if counters is not None:
      bn, bd = counters.niu_baseline(workers)
      n0, d0 = counters.niu_snapshot(workers)
    g().wait(timeout)
    us = g.timings()[0].us
    if counters is None:
      yield Sample(name, i, us, workers, np.zeros(0), {}, {}, {}, mhz)
      continue
    n1, d1 = counters.niu_snapshot(workers)
    cycles, ev = counters.read_tensix(workers)
    noc = {k: np.maximum(v - bn[k], 0) for k, v in _delta(n0, n1).items()}
    dram = {k: np.maximum(v - bd[k], 0) for k, v in _delta(d0, d1).items()}
    yield Sample(name, i, us, workers, cycles, ev, noc, dram, mhz)


_STEP_SLOTS: dict[tuple, Any] = {}


def step_multigraph(graphs: Sequence[Graph], counters: Sequence[HwCounters] | None, *,
                    timeout: float = 60.0) -> Iterator[list[Sample]]:
  """Like step_graph for the per-rank graphs of a MultiGraph: launch i of every rank runs as its own 2-device
  MultiGraph (cross-device kernels keep their barrier); yields one Sample per rank."""
  from .hcq import MultiGraph
  n = len(graphs[0].launches)
  if any(len(g.launches) != n for g in graphs): raise ValueError("ranks have different launch counts")
  devs = [g.device for g in graphs]
  for d in devs: d.synchronize(timeout)
  singles = graphs[0].__dict__.get("_single_launch_multigraphs")
  if singles is None:
    from .device import SharedPinnedMemory
    key = tuple(id(d) for d in devs)
    if key not in _STEP_SLOTS: _STEP_SLOTS[key] = SharedPinnedMemory(devs, 4096)  # pins are a scarce driver resource
    singles, slots = [], _STEP_SLOTS[key]  # one pinned sync page shared by every single-launch graph
    for i in range(n):
      mg = MultiGraph(devs, profile=True)
      mg.slots = slots
      for r, g in enumerate(mg.graphs): g.launches = [graphs[r].launches[i]]
      mg._build()
      singles.append(mg)
    graphs[0].__dict__["_single_launch_multigraphs"] = singles
  mhz = [d.aiclk_mhz for d in devs]
  for i, mg in enumerate(singles):
    layouts = [d._launch_layout(g.launches[0][4])[0] for d, g in zip(devs, mg.graphs)]
    if counters is not None:
      base = [c.niu_baseline(w) for c, w in zip(counters, layouts)]
      before = [c.niu_snapshot(w) for c, w in zip(counters, layouts)]
    mg(timeout=timeout).wait(timeout)
    out = []
    for r, g in enumerate(mg.graphs):
      name, us, workers = g.launches[0][0], g.timings()[0].us, layouts[r]
      if counters is None:
        out.append(Sample(name, i, us, workers, np.zeros(0), {}, {}, {}, mhz[r]))
        continue
      n1, d1 = counters[r].niu_snapshot(workers)
      cycles, ev = counters[r].read_tensix(workers)
      (bn, bd), (n0, d0) = base[r], before[r]
      noc = {k: np.maximum(v - bn[k], 0) for k, v in _delta(n0, n1).items()}
      dram = {k: np.maximum(v - bd[k], 0) for k, v in _delta(d0, d1).items()}
      out.append(Sample(name, i, us, workers, cycles, ev, noc, dram, mhz[r]))
    yield out
