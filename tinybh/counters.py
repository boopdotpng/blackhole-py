from __future__ import annotations
import dataclasses, struct
from typing import Any, Callable, Sequence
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
MVMUL_FLOPS = 4096     # one MVMUL = 8x16x16 multiply-adds, one per cycle (boop-docs matmul/results/compute-only-peak.md)
SFPU_LANES = 32        # one SFPU instruction operates on 32 values
DRAM_PIN_GBS = 514.6   # 8 GDDR6 controllers at 2.01 GHz (boop-docs hardware/gddr6.md)

# NIU counters (NOC_STATUS index): worker initiator side, worker target side, DRAM port target side
NIU = (0xFFB20000, 0xFFB30000)  # NoC0, NoC1
NIU_MST = {"rd_words": 0x3, "rd_reqs": 0x5, "np_wr_words": 0x8, "p_wr_words": 0x9, "np_wr_reqs": 0xA, "p_wr_reqs": 0xB}
NIU_SLV = {"slv_rd_words": 0x33, "slv_rd_reqs": 0x35, "slv_np_wr_words": 0x38, "slv_p_wr_words": 0x39}
AICLK_MHZ = 1350  # the Tensix clock while kernels run; CP timestamps count it
NOC_WORD = 64  # bytes per NIU data word (a NoC flit; calibrated: 104 cores x 4 KiB DRAM reads = 6656 words)

# The host reads these counters through a NoC0 TLB, so each snapshot adds one NoC0 slave read (1 req, 1 word) per
# register read on that core: 20 per worker (10 registers x 2 NIUs) and 8 per DRAM port, measured idle on p150a.
HOST_READS_WORKER, HOST_READS_DRAM = 2 * len(NIU_MST | NIU_SLV), 2 * len(NIU_SLV)

def _coord(packed: int) -> tuple[int, int]: return packed & 63, packed >> 6

@dataclasses.dataclass
class Sample:
  name: str
  us: float                      # isolated kernel time (CP timestamps around this launch alone)
  workers: list[tuple[int, int]]
  cycles: np.ndarray             # [workers] cycles each core spent in the launch (counter window)
  ev: dict[str, np.ndarray]      # Tensix events per worker
  noc: dict[str, np.ndarray]     # worker NIU deltas [2 nocs, workers] per counter
  dram: dict[str, np.ndarray]    # DRAM port NIU deltas [2 nocs, ports]
  work: Any = None               # what the kernel asked of each core (None: not counted; the UIR lowering will count it)


class HwCounters:
  def __init__(self, dev: Any):
    self.card = dev.card
    self.by_bank: dict[str, list[tuple[str, int]]] = {}
    for e, (bank, sel) in EVENTS.items(): self.by_bank.setdefault(bank, []).append((e, sel))
    self.dram_ports = [_coord(c) for c in fw.DRAM_PORT_COORDS[:3 * dev.dram_banks]]
    for core in dev.workers:
      self.card.write32(core, DEBUG + PERF_CNT_ALL, 0)
      for rp, mode, *_ in BANKS.values():
        self.card.write32(core, DEBUG + rp, 0xFFFFFFFF)
        self.card.write32(core, DEBUG + mode, 0)
      mux = self.card.read32(core, DEBUG + MUX_CTRL)
      self.card.write32(core, DEBUG + MUX_CTRL, mux & ~L1_MUX_MASK)   # L1 mux 0

  def _niu(self, cores, idx: dict[str, int]) -> dict[str, np.ndarray]:
    rd = self.card.read32
    out = {k: np.zeros((2, len(cores)), np.int64) for k in idx}
    for j, core in enumerate(cores):
      for n, base in enumerate(NIU):
        for k, i in idx.items(): out[k][n, j] = rd(core, base + 0x200 + 4 * i)
    return out

  def niu_snapshot(self, workers) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    return self._niu(workers, NIU_MST | NIU_SLV), self._niu(self.dram_ports, NIU_SLV)

  def read_tensix(self, workers) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rd, wr = self.card.read32, self.card.write32
    cycles = np.zeros(len(workers), np.int64)
    ev = {e: np.zeros(len(workers), np.int64) for e in EVENTS}
    for j, core in enumerate(workers):
      cycles[j] = rd(core, DEBUG + BANKS["l1"][3])
      for bank, sels in self.by_bank.items():
        _, mode, _, _, out_h = BANKS[bank]
        for e, sel in sels:
          wr(core, DEBUG + mode, sel << 8)
          while rd(core, DEBUG + mode) != sel << 8: pass
          ev[e][j] = rd(core, DEBUG + out_h)
    return cycles, ev

def _si(v: float, unit: str) -> str:
  for p, d in (("T", 1e12), ("G", 1e9), ("M", 1e6), ("K", 1e3)):
    if abs(v) >= d: return f"{v / d:.2f} {p}{unit}"
  return f"{v:.0f} {unit}"

def summary(s: Sample) -> list[str]:
  """Achieved rates against the chip's peaks, and where the cores' time went."""
  n, sec = len(s.workers), s.us * 1e-6
  dram_rd = int(s.dram["slv_rd_words"].sum()) * NOC_WORD
  dram_wr = int((s.dram["slv_np_wr_words"] + s.dram["slv_p_wr_words"]).sum()) * NOC_WORD
  out = []
  if sec > 0:
    gbs = (dram_rd + dram_wr) / sec / 1e9
    line = (f"  dram     {_si(dram_rd + dram_wr, 'B')} at the DRAM ports (rd {_si(dram_rd, 'B')}, wr {_si(dram_wr, 'B')})  "
            f"{gbs:.1f} GB/s = {100 * gbs / DRAM_PIN_GBS:.0f}% of {DRAM_PIN_GBS} pin")
    if (w := s.work) is not None and (asked := w.dram_rd.sum() + w.dram_wr.sum()):
      line += f"  · kernel moves {_si(asked, 'B')} ({(dram_rd + dram_wr) / asked:.2f}x at the ports)"
    out.append(line)
  if (w := s.work) is not None and sec > 0:
    clk = AICLK_MHZ * 1e6
    mm, elw, sf = w.mm_flops.sum(), w.elw_ops.sum(), w.sfpu_ops.sum()
    parts = []
    if mm: parts.append(f"matrix {_si(mm / sec, 'FLOPS')} = {100 * mm / sec / (MVMUL_FLOPS * clk * n):.1f}% of MVMUL peak")
    if elw: parts.append(f"fpu elementwise {_si(elw / sec, 'op/s')}")
    if sf: parts.append(f"sfpu {_si(sf / sec, 'op/s')} = {100 * sf / sec / (SFPU_LANES * clk * n):.1f}% of SFPU peak")
    asked = w.dram_rd.sum() + w.dram_wr.sum()
    if parts: out.append("  compute  " + "  ·  ".join(parts) + (f"  ·  {(mm + elw + sf) / asked:.2f} op/B" if asked else ""))
    per = w.mm_flops + w.elw_ops + w.sfpu_ops + w.dram_rd + w.dram_wr
    if per.mean() > 0:
      out.append(f"  balance  busiest core has {per.max() / per.mean():.2f}x the mean work; core windows "
                 f"{int(s.cycles.min())}..{int(s.cycles.max())} cycles" + ("" if w.exact else "  (work estimated: data-dependent control flow)"))
  window = np.maximum(s.cycles, 1)
  pct = lambda e: 100 * float(np.mean(s.ev[e] / window))
  out.append(f"  time     math busy {pct('math'):.0f}% (fpu {pct('fpu'):.0f}%, sfpu {pct('sfpu'):.0f}%)  "
             f"unpack busy {pct('unpack0_busy'):.0f}%  pack busy {pct('pack_busy'):.0f}%  ·  waiting: "
             f"math on unpacked data {pct('wait_srca_valid'):.0f}%, pack on math {pct('wait_sem_t2'):.0f}%, "
             f"math on pack {pct('wait_sem_t1'):.0f}%")
  return out

def format_sample(s: Sample, full: bool = False) -> str:
  kib = lambda words: f"{int(words) * NOC_WORD / 1024:.1f} KiB"
  noc_rd, noc_wr = s.noc["rd_words"].sum(), (s.noc["np_wr_words"] + s.noc["p_wr_words"]).sum()
  cyc = s.cycles if len(s.cycles) else np.zeros(1, np.int64)
  lines = [f"{s.name}: {s.us:.2f} us ({s.us * AICLK_MHZ:.0f} cycles @ {AICLK_MHZ} MHz) on {len(s.workers)} cores, "
           f"core window {cyc.mean():.0f} cycles (min {cyc.min()}, max {cyc.max()})", *summary(s),
           # noc rd: bytes workers pulled in (DRAM + L1); l1 served: bytes other cores read from workers
           f"  noc      rd {kib(noc_rd)}  wr {kib(noc_wr)}  l1 served {kib(s.noc['slv_rd_words'].sum())}"]
  if not full: return "\n".join(lines)
  hdr = f"  {'event':<22} {'mean/core':>12} {'min':>10} {'max':>10} {'% window':>9}"
  lines += [hdr, "  " + "-" * (len(hdr) - 2)]
  window = np.maximum(s.cycles, 1)
  for e, v in s.ev.items():
    lines.append(f"  {e:<22} {v.mean():>12.1f} {v.min():>10} {v.max():>10} {100 * np.mean(v / window):>8.1f}%")
  return "\n".join(lines)

def profile_launch(dev: Any, workers: Sequence, name: str, launch: Callable[[], Any], work: Any = None,
                   full: bool = False) -> Any:
  """Run one launch alone and print its time, achieved DRAM bandwidth / FLOPS against peak, and where the cores'
  time went (full=True: every Tensix event). The Sample is kept as dev.last_profile."""
  if dev._counters is None: dev._counters = HwCounters(dev)
  c, workers = dev._counters, list(workers)
  dev.synchronize()   # nothing else in flight: the NIU counters run freely
  n0, d0 = c.niu_snapshot(workers)
  ev = launch()
  ev.wait()
  t0, t1 = struct.unpack_from("<2Q", dev.host.mem, dev.profile_ts)
  n1, d1 = c.niu_snapshot(workers)
  cycles, tensix = c.read_tensix(workers)
  noc, dram = _delta(n0, n1), _delta(d0, d1)
  for k in ("slv_rd_words", "slv_rd_reqs"):
    noc[k][0] = np.maximum(noc[k][0] - HOST_READS_WORKER, 0)
    dram[k][0] = np.maximum(dram[k][0] - HOST_READS_DRAM, 0)
  dev.last_profile = Sample(name, max(0, t1 - t0) / AICLK_MHZ, workers, cycles, tensix, noc, dram, work)
  print(format_sample(dev.last_profile, full))
  return ev


def _delta(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
  return {k: (b[k] - a[k]) & 0xFFFFFFFF for k in a}
