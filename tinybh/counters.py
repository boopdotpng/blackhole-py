"""Per-launch hardware counters: Tensix perf counters (FPU/SFPU, unpack, pack, L1, coprocessor stalls) on every worker
and NoC NIU traffic counters on workers and DRAM ports.

For a launch with the EXEC_PROFILE flag, the worker firmware starts every Tensix counter bank when the launch reaches a
core and stops it once all five RISCs of that core are done (other launches leave the counters alone), so the Tensix counters cover exactly that core's share of the last launch. NIU counters run freely;
they are differenced around a launch. `k(..., profile=True)` runs one eager launch alone and prints all of them.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import numpy as np

from . import fw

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


def format_sample(s: Sample) -> str:
  """Every counter of one launch: its time, NoC/DRAM traffic, then each Tensix event as a mean per core and as a share
  of each core's own counter window."""
  kib = lambda b: f"{b / 1024:.1f} KiB"
  cyc = s.cycles if len(s.cycles) else np.zeros(1, np.int64)
  lines = [f"{s.name}: {s.us:.2f} us ({s.kernel_cycles:.0f} cycles @ {s.aiclk_mhz:.0f} MHz) on {len(s.workers)} cores, "
           f"core window {cyc.mean():.0f} cycles (min {cyc.min()}, max {cyc.max()})",
           f"  dram rd {kib(s.dram_rd_bytes)}  wr {kib(s.dram_wr_bytes)}   noc rd {kib(s.noc_rd_bytes)}  "
           f"wr {kib(s.noc_wr_bytes)}  l1 served {kib(s.l1_served_bytes)}"]
  if s.us > 0: lines[-1] += f"   dram {(s.dram_rd_bytes + s.dram_wr_bytes) / s.us / 1e3:.1f} GB/s"
  hdr = f"  {'event':<22} {'mean/core':>12} {'min':>10} {'max':>10} {'% window':>9}"
  lines += [hdr, "  " + "-" * (len(hdr) - 2)]
  for e, v in s.ev.items():
    lines.append(f"  {e:<22} {v.mean():>12.1f} {v.min():>10} {v.max():>10} {100 * s.frac(e):>8.1f}%")
  return "\n".join(lines)


def profile_launch(dev: Any, workers: Sequence, name: str, launch: Any, timeout: float = 30.0) -> Sample:
  """Run `launch()` (one eager kernel launch on `workers`, with fw.EXEC_PROFILE set) alone and sample its time and every counter around it."""
  if (c := getattr(dev, "_counters", None)) is None: c = dev._counters = HwCounters(dev)
  dev.synchronize(timeout)
  workers = list(workers)
  bn, bd = c.niu_baseline(workers)
  n0, d0 = c.niu_snapshot(workers)
  with dev.profile() as p:
    launch()
  us = p.events()[0].us   # synchronizes
  n1, d1 = c.niu_snapshot(workers)
  cycles, ev = c.read_tensix(workers)
  noc = {k: np.maximum(v - bn[k], 0) for k, v in _delta(n0, n1).items()}
  dram = {k: np.maximum(v - bd[k], 0) for k, v in _delta(d0, d1).items()}
  return Sample(name, 0, us, workers, cycles, ev, noc, dram, dev.aiclk_mhz)


def _delta(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
  return {k: (b[k] - a[k]) & 0xFFFFFFFF for k in a}
