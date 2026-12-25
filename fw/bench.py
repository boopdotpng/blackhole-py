#!/usr/bin/env python3
"""Self-contained Blackhole firmware, NoC, and queue microbenchmark suite.

Uses the runtime and shared RV32 encoders directly.
Usage:
  python3 fw/bench.py                  # run all benchmarks
  python3 fw/bench.py --only launch    # launch gap & barrier stress
  python3 fw/bench.py --only dram      # FW_STREAM read/write + per-row y=0..9 curve
  python3 fw/bench.py --only noc       # FW_SEND & FW_BCAST (row, col, RECT_ALL 138-core)
  python3 fw/bench.py --only dma       # DMA queue + 1-link/2-link ETH + zero-CPU PCIe ring
"""
from __future__ import annotations
import argparse, json, pathlib, struct, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from functools import partial
from tinybh.arch import GRID_ROWS
from tinybh.autogen.rv32 import enc_b, enc_i, enc_r, enc_s, fence, jalr, li_words as li
from tinybh.runtime import Card, Cluster, CommandGraph, Program, abi as cfg
from tinybh.runtime.abi import DATA_BASE, INLINE_BYTES, KERNEL_CTRL, PROG_DMA_ONLY, PROG_HDR_BYTES, PROG_READ_PORTS, WALL_CLOCK_HZ

ZERO, RA, SP, S0, S1, S2, S3, S4, A0, A1, A2, A3, A4, A5, A6, A7, T0 = 0, 1, 2, 8, 9, 18, 19, 20, 10, 11, 12, 13, 14, 15, 16, 17, 5
addi, slli, lw = partial(enc_i, 0x13, 0), partial(enc_i, 0x13, 1), partial(enc_i, 3, 2)
add, sub, mul = (partial(enc_r, 0x33, 0, f7) for f7 in (0, 0x20, 1))
bne = partial(enc_b, 1)
def sw(rs2, rs1, imm): return enc_s(2, rs1, rs2, imm)
def ret(): return jalr(0, RA, 0)

def make_prog(brisc:list[int], ncrisc:list[int]|None=None, *, cores:int=0, ctrl:int=256,
              flags:int=PROG_DMA_ONLY, l1_end:int=DATA_BASE + 0x10000, name:str="bench") -> Program:
  nc = ncrisc if ncrisc is not None else [ret()]
  b_off = PROG_HDR_BYTES
  n_off = b_off + len(brisc) * 4
  stub = n_off + len(nc) * 4
  code = b"".join(struct.pack("<I", w) for w in (*brisc, *nc, ret()))
  hdr = struct.pack("<8I", b_off, n_off, stub, stub, stub, ctrl, cores, flags).ljust(PROG_HDR_BYTES, b"\0")
  scratch = (l1_end,) * cores if cores else ()
  return Program(hdr + code, name=name, scratch=scratch)

# ---- 1. Launch latency & barrier ----

def bench_launch(card:Card, metrics:dict):
  print("\n=== 1. Launch Latency (warm back-to-back empty kernel gap) ===")
  # Verify 2 x 32 KiB static ping-pong slots with inline and indirect arguments.
  g = CommandGraph()
  for i, kb in enumerate((20, 24)):
    code = [addi(ZERO, ZERO, 0)] * (kb*256 - 25)
    code += [lw(T0, A0, 0), *li(A0, DATA_BASE + 16*i), sw(T0, A0, 0), fence(), ret()]
    prog = make_prog(code, cores=4, l1_end=DATA_BASE + 64)
    g.exec(card, prog, struct.pack("<I", 123+i).ljust(400 if i else 16, b"\0"))
  cg = g.compile()
  loads = card.read32(card.cp, cfg.CP_CODE_GEN)
  for _ in range(2):
    cg.run(wait=True)
    assert card.read32(card.cp, cfg.CP_CODE_GEN) == loads + 2
    for i in range(2):
      assert card.read32(card.workers[0], DATA_BASE + 16*i) == 123 + i
  print("  20 + 24 KiB 2x32 KiB ping-pong slots: 2 broadcasts, 2 replay hits")
  reps = 500
  nw = len(card.workers)
  for label, flags in (("DMA-only (no Tensix reset)", PROG_DMA_ONLY), ("Full worker (with Tensix reset)", 0)):
    print(f"  [{label}]")
    for cores in dict.fromkeys((1, 10, min(70, nw), min(118, nw), nw)):
      prog = make_prog([ret()], [ret()], cores=cores, ctrl=0, flags=flags, l1_end=DATA_BASE, name=f"noop_{cores}")
      g = CommandGraph()
      for i in range(reps): g.exec(card, prog, b"\0" * 16, timed=(i == 0 or i == reps - 1))
      cg = g.compile()
      cg.run(wait=True)  # warm CP + worker code cache
      t0 = time.perf_counter()
      cg.run(wait=True)
      wall_us = (time.perf_counter() - t0) * 1e6 / reps
      # Use wall clock between first start and last end in the same batch
      mv = cg.slots[card].host.view(fmt="Q").mv
      hw_us = (int(mv[4 + 3]) - int(mv[4 + 0])) / WALL_CLOCK_HZ / reps
      metrics[f"launch/{'dma' if flags else 'full'}/{cores}/us"] = hw_us
      print(f"    cores={cores:3d}  hw={hw_us:5.2f} us/launch  wall={wall_us:5.2f} us/launch")

  # Inline vs out-of-line kernargs on full grid
  for argsz in (16, 128, 256):
    prog = make_prog([ret()], [ret()], cores=nw, ctrl=0, flags=PROG_DMA_ONLY, l1_end=DATA_BASE, name=f"args_{argsz}")
    g = CommandGraph()
    for i in range(reps): g.exec(card, prog, b"\0" * argsz, timed=(i == 0 or i == reps - 1))
    cg = g.compile(); cg.run(wait=True); cg.run(wait=True)
    mv = cg.slots[card].host.view(fmt="Q").mv
    hw_us = (int(mv[4 + 3]) - int(mv[4 + 0])) / WALL_CLOCK_HZ / reps
    metrics[f"args/{argsz}/us"] = hw_us
    print(f"    cores={nw:3d}  kernargs={argsz:3d} B ({'inline' if argsz <= INLINE_BYTES else 'indirect':8s})  hw={hw_us:5.2f} us/launch")

  # Two resident images, repeated worker misses, then FIFO eviction on every launch.
  for count in (2, 3, 257):
    programs = [make_prog([addi(T0, ZERO, i), ret()], cores=nw, ctrl=0, l1_end=DATA_BASE) for i in range(count)]
    g = CommandGraph()
    launches = 2 * 257
    for i in range(launches): g.exec(card, programs[i % count], timed=i in (0, launches - 1))
    cg = g.compile()
    cg.run(wait=True)
    fills = card.read32(card.cp, cfg.CP_PROG_COUNT)
    cg.run(wait=True)
    mv = cg.slots[card].host.view(fmt="Q").mv
    hw_us = (int(mv[7]) - int(mv[4])) / WALL_CLOCK_HZ / launches
    assert card.read32(card.cp, cfg.CP_PROG_COUNT) - fills == (launches if count == 257 else 0)
    metrics[f"programs/{count}/us"] = hw_us
    print(f"    programs={count:3d}  hw={hw_us:5.2f} us/launch")

# ---- 2. DRAM NoC Stream Bandwidth & Per-Row Curve ----

def _stream_prog(write:bool, slot_bytes:int, depth:int, total:int, cores:int, read_ports:bool) -> Program:
  # Stream struct at KERNEL_CTRL + 64 (20 u32 words, see include/abi/dispatch.hpp)
  # kernargs a0: [0]=dram_buf(u64), [8]=per_core_stride(u32)
  # Consumer/producer counter at KERNEL_CTRL+16 is pre-set to `total` so stream runs unthrottled at pure NoC/DRAM speed!
  s_addr, c_in, c_out = KERNEL_CTRL + 64, KERNEL_CTRL + 16, KERNEL_CTRL + 32
  body = [
    addi(S2, RA, 0), addi(S1, A0, 0),
    lw(S3, ZERO, cfg.CORE_ID), lw(T0, S1, 8), mul(S3, S3, T0),  # off = core_id * per_core_stride
    *li(S4, s_addr),
    *li(T0, total + depth), sw(T0, S4, c_in - s_addr),          # *in = total + depth (always ready)
    sw(S1, S4, 0),                                               # buf_ptr = a0
    sw(S3, S4, 4),                                               # off
    *li(T0, slot_bytes), sw(T0, S4, 8),                          # step = slot_bytes
    *li(T0, DATA_BASE), sw(T0, S4, 12),                          # local
    *li(T0, slot_bytes), sw(T0, S4, 16),                         # size
    *li(T0, depth), sw(T0, S4, 20),                              # depth
    *li(T0, total), sw(T0, S4, 24),                              # total
    *li(T0, c_in), sw(T0, S4, 28),                               # in
    *li(T0, c_out), sw(T0, S4, 32),                              # out
    sw(ZERO, S4, 36), sw(ZERO, S4, 40), sw(ZERO, S4, 44), sw(ZERO, S4, 48), sw(ZERO, S4, 52),
    sw(ZERO, S4, 56), sw(ZERO, S4, 60), sw(ZERO, S4, 64), sw(ZERO, S4, 68), sw(ZERO, S4, 72), sw(ZERO, S4, 76),
    fence(),
    addi(A0, S4, 0), addi(A1, ZERO, 1), jalr(RA, 0, cfg.FW_STREAM),
    addi(A0, ZERO, 0), addi(A1, ZERO, 0), jalr(RA, 0, cfg.FW_WAIT),
    addi(RA, S2, 0), ret(),
  ]
  flags = PROG_DMA_ONLY | (PROG_READ_PORTS if read_ports else 0)
  return make_prog([ret()] if write else body, body if write else [ret()], cores=cores, ctrl=256,
                   flags=flags, l1_end=DATA_BASE + depth * slot_bytes, name=f"stream_{'w' if write else 'r'}_{slot_bytes}")

def bench_dram(card:Card, metrics:dict):
  print("\n=== 2. DRAM NoC Stream Bandwidth (FW_STREAM, all workers) ===")
  nw = len(card.workers)
  per_core = 1 << 20  # 1 MiB per worker -> 138 MiB total
  buf = card.alloc_dram(nw * per_core)
  for write, rp in ((False, True), (False, False), (True, False), (True, True)):
    tag = f"{'WRITE' if write else 'READ ':5s} READ_PORTS={int(rp)}"
    row = []
    for sz in (512, 2048, 4096, 8192):
      depth = min(8, 32768 // sz)
      total = per_core // sz
      prog = _stream_prog(write, sz, depth, total, nw, rp)
      g = CommandGraph(); g.exec(card, prog, [buf, per_core], timed=True)
      cg = g.compile(); cg.run(wait=True); cg.run(wait=True)
      us = cg.timings_us()[0][1]
      gbps = (nw * per_core) / 1e9 / (us / 1e6)
      metrics[f"dram/{tag}/{sz}/GBps"] = gbps
      row.append(f"{sz:4d}B(d={depth}): {gbps:5.1f} GB/s")
    print(f"  {tag}  |  " + "  |  ".join(row))

  # Per-row y=0..9 DRAM read bandwidth curve (critical for balanced_jobs!)
  print("\n  [Per-row y=0..9 DRAM READ curve (4 KiB slots, depth=8, READ_PORTS=1, all 138 cores active)]")
  # Each core runs FW_STREAM and records its own WALL_CLOCK cycles into a small DRAM array (core_id * 4)
  slot_bytes, depth, total = 4096, 8, per_core // 4096
  s_addr, c_in, c_out = KERNEL_CTRL + 64, KERNEL_CTRL + 16, KERNEL_CTRL + 32
  # kernargs: [0]=data_buf(u64), [8]=cyc_buf(u64), [16]=per_core(u32)
  brisc = [
    addi(S2, RA, 0), addi(S1, A0, 0),
    lw(S3, ZERO, cfg.CORE_ID), lw(T0, S1, 16), mul(S3, S3, T0),
    *li(S4, s_addr),
    *li(T0, total + depth), sw(T0, S4, c_in - s_addr),
    sw(S1, S4, 0), sw(S3, S4, 4),
    *li(T0, slot_bytes), sw(T0, S4, 8), *li(T0, DATA_BASE), sw(T0, S4, 12),
    *li(T0, slot_bytes), sw(T0, S4, 16), *li(T0, depth), sw(T0, S4, 20), *li(T0, total), sw(T0, S4, 24),
    *li(T0, c_in), sw(T0, S4, 28), *li(T0, c_out), sw(T0, S4, 32),
    sw(ZERO, S4, 36), sw(ZERO, S4, 40), sw(ZERO, S4, 44), sw(ZERO, S4, 48), sw(ZERO, S4, 52),
    sw(ZERO, S4, 56), sw(ZERO, S4, 60), sw(ZERO, S4, 64), sw(ZERO, S4, 68), sw(ZERO, S4, 72), sw(ZERO, S4, 76),
    fence(),
    *li(T0, 0xffb121f0), lw(S3, T0, 0),  # start wall_clock_l
    addi(A0, S4, 0), addi(A1, ZERO, 1), jalr(RA, 0, cfg.FW_STREAM),
    addi(A0, ZERO, 0), addi(A1, ZERO, 0), jalr(RA, 0, cfg.FW_WAIT),
    *li(T0, 0xffb121f0), lw(T0, T0, 0), sub(S3, T0, S3),  # elapsed cycles
    *li(T0, DATA_BASE + depth * slot_bytes), sw(S3, T0, 0), fence(),
    *li(A4, KERNEL_CTRL + 48), addi(A5, ZERO, 1), sw(A5, A4, 0), fence(),
    addi(RA, S2, 0), ret(),
  ]
  # NCRISC writes the 16-byte line with elapsed cycles to cyc_buf + core_id * 64
  ncrisc = [
    addi(S2, RA, 0), addi(S1, A0, 0),
    *li(A0, KERNEL_CTRL + 48), addi(A1, ZERO, 1), jalr(RA, 0, cfg.FW_WAIT),
    addi(A0, S1, 8), lw(A1, ZERO, cfg.CORE_ID), slli(A1, A1, 6),
    *li(A2, DATA_BASE + depth * slot_bytes), addi(A3, ZERO, 16), addi(A4, ZERO, 0), addi(A5, ZERO, 0),
    # BRISC finished the descriptor before setting the timing flag.
    *li(S4, s_addr), sw(A0, S4, 0), sw(A1, S4, 4), sw(A2, S4, 12), sw(A3, S4, 16),
    addi(A1, ZERO, 1), sw(A1, S4, 20), sw(A1, S4, 24), sw(ZERO, S4, 28), fence(),
    addi(A0, S4, 0), jalr(RA, 0, cfg.FW_STREAM),
    addi(A0, ZERO, 0), addi(A1, ZERO, 0), jalr(RA, 0, cfg.FW_WAIT),
    addi(RA, S2, 0), ret(),
  ]
  prog = make_prog(brisc, ncrisc, cores=nw, ctrl=256, flags=PROG_DMA_ONLY | PROG_READ_PORTS,
                   l1_end=DATA_BASE + depth * slot_bytes + 64, name="row_curve")
  cyc_dram = card.alloc_dram(nw * 64)
  cyc_host = bytearray(nw * 64)
  g = CommandGraph(); g.exec(card, prog, [buf, cyc_dram, per_core], timed=True)
  cg = g.compile(); cg.run(wait=True); cg.run(wait=True)
  gd = CommandGraph(); gd.copy(memoryview(cyc_host), cyc_dram); gd.compile().run(wait=True)
  cycs = [struct.unpack_from("<I", cyc_host, i * 64)[0] for i in range(nw)]
  row_med = []
  for y in range(GRID_ROWS):
    vals = sorted(cycs[x * GRID_ROWS + y] for x in range(card.grid.cols) if x * GRID_ROWS + y < nw)
    med = vals[len(vals) // 2]
    row_med.append(med)
  avg = sum(row_med) / len(row_med)
  weights = [avg / m for m in row_med]
  for y, (m, w) in enumerate(zip(row_med, weights)):
    gbps = (per_core / 1e9) / (m / (WALL_CLOCK_HZ * 1e6))
    print(f"    y={y}: median={m:7d} cyc ({m/WALL_CLOCK_HZ:6.1f} us, {gbps:4.2f} GB/s/core)  rel_weight={w:.2f}x")
  buf.free(); cyc_dram.free()

# ---- 3. On-chip L1 Collectives (FW_BCAST RECT_ALL & FW_SEND) ----

def bench_noc(card:Card, metrics:dict):
  print("\n=== 3. On-chip L1 Collectives (FW_BCAST RECT_ALL & FW_SEND) ===")
  nw = len(card.workers)
  reps = 100
  # Full-grid RECT_ALL L1 broadcast from worker 0 -> all 138 workers over NoC1 (single FW_BCAST call!)
  cred, arrival = KERNEL_CTRL + 16, KERNEL_CTRL + 32
  for sz in (64, 1024, 4096, 16384):
    # Loop `reps` rounds inside one kernel to isolate pure collective latency
    # Worker != 0: send atomic-inc credit to (1,2) cred, wait arrival >= i+1
    # Worker == 0: wait cred >= (i+1)*(nw-1), FW_BCAST(DATA_BASE, sz, RECT_ALL|(1<<24), arrival, i+1)
    coord0 = (2 << 6) | 1  # worker (0,0) = translated (1,2)
    # Assemble with exact branch offsets
    def _bcast_ncrisc():
      w = [addi(S2, RA, 0), lw(T0, ZERO, cfg.CORE_ID)]
      branch_to_peer_idx = len(w); w.append(0)  # placeholder bne T0, ZERO, peer
      # Leader (core 0): S3 = i (1..reps), S4 = target_cred
      w += [addi(S3, ZERO, 0), addi(S4, ZERO, 0)]
      l_start = len(w)
      w += [addi(S3, S3, 1), *li(T0, nw - 1), add(S4, S4, T0),
            *li(A0, cred), addi(A1, S4, 0), jalr(RA, 0, cfg.FW_WAIT),
            *li(A0, DATA_BASE), *li(A1, sz), *li(A2, cfg.RECT_ALL | (1 << 24)), *li(A3, arrival), addi(A4, S3, 0),
            jalr(RA, 0, cfg.FW_BCAST),
            *li(T0, reps)]
      w.append(bne(S3, T0, (l_start - len(w)) * 4))
      w += [addi(A0, ZERO, 0), addi(A1, ZERO, 0), jalr(RA, 0, cfg.FW_WAIT), addi(RA, S2, 0), ret()]
      # Peer (core != 0):
      p_entry = len(w)
      w[branch_to_peer_idx] = bne(T0, ZERO, (p_entry - branch_to_peer_idx) * 4)
      w += [addi(S3, ZERO, 0)]
      p_start = len(w)
      w += [*li(A0, cred), *li(A1, coord0 | (1 << 24)), addi(A2, ZERO, 1), addi(A3, ZERO, 0), jalr(RA, 0, cfg.FW_ATOMIC),
            addi(S3, S3, 1),
            *li(A0, arrival), addi(A1, S3, 0), jalr(RA, 0, cfg.FW_WAIT),
            *li(T0, reps)]
      w.append(bne(S3, T0, (p_start - len(w)) * 4))
      w += [addi(A0, ZERO, 0), addi(A1, ZERO, 0), jalr(RA, 0, cfg.FW_WAIT), addi(RA, S2, 0), ret()]
      return w
    prog = make_prog([ret()], _bcast_ncrisc(), cores=nw, ctrl=128, flags=PROG_DMA_ONLY,
                     l1_end=DATA_BASE + sz + 64, name=f"bcast_all_{sz}")
    g = CommandGraph(); g.exec(card, prog, timed=True)
    cg = g.compile(); cg.run(wait=True); cg.run(wait=True)
    us = cg.timings_us()[0][1] / reps
    metrics[f"bcast/{sz}/us"] = us
    print(f"  FW_BCAST RECT_ALL ({nw} cores) {sz:5d} B: {us:5.2f} us/bcast  (agg delivery {sz*(nw-1)/1e9/(us/1e6):6.1f} GB/s)")

# ---- 4. DMA Queue & Multi-Device Transport ----

def bench_dma(cluster:Cluster, metrics:dict):
  print("\n=== 4. DMA Queue & Multi-Device Transport ===")
  c0 = cluster.cards[0]
  n = 64 << 20
  m0, m0b, h0 = c0.alloc_dram(n), c0.alloc_dram(n), c0.alloc_host(n)
  for label, dst, src in (("c0 Pinned H2D (64 MiB)", m0, h0), ("c0 Pinned D2H (64 MiB)", h0, m0), ("c0 DRAM<->DRAM (64 MiB)", m0b, m0)):
    g = CommandGraph(cluster); g.copy(dst, src, timed=True)
    cg = g.compile(); cg.run(wait=True)
    t0 = time.perf_counter()
    for _ in range(5): cg.run(wait=True)
    dt = (time.perf_counter() - t0) / 5
    hw_us = cg.timings_us()[0][1]
    metrics[f"dma/{label}/us"] = hw_us
    print(f"  {label:32s}: wall={dt*1e3:6.2f} ms ({n/1e9/dt:5.2f} GB/s)  hw={hw_us/1e3:6.2f} ms")
  # Small packets expose queue overhead hidden by large bandwidth tests.
  for size in (64, 4096):
    g = CommandGraph(cluster)
    for i in range(256): g.copy(m0, h0, nbytes=size, timed=i in (0, 255))
    cg = g.compile()
    cg.run(wait=True)
    cg.run(wait=True)
    mv = cg.slots[c0].host.view(fmt="Q").mv
    hw_us = (int(mv[7]) - int(mv[4])) / WALL_CLOCK_HZ / 256
    metrics[f"dma/h2d/{size}/us"] = hw_us
    print(f"  H2D {size:4d} B: {hw_us:6.3f} us/copy")
  m0b.free(); h0.free()

  if len(cluster.cards) < 2:
    m0.free(); return
  c1 = cluster.cards[1]
  m1 = c1.alloc_dram(n)
  links = cluster.links.get((c0, c1), [])
  print(f"  Topology: {c0.name}({c0.card}, {c0.grid.banks}b) <-> {c1.name}({c1.card}, {c1.grid.banks}b), ETH links={[(l.src_ch, l.dst_ch) for l in links]}")
  for sz in (1 << 20, 16 << 20, 64 << 20):
    v0, v1 = m0.view(0, sz), m1.view(0, sz)
    modes = []
    if links:
      modes.append(("ETH 1-link", dict(via="eth", max_links=1)))
      if len(links) >= 2: modes.append((f"ETH {len(links)}-link striped", dict(via="eth")))
    modes.append(("PCIe SharedRing (zero-CPU)", dict(via="pcie")))
    for label, kw in modes:
      g = CommandGraph(cluster); g.copy(v1, v0, timed=True, **kw)
      cg = g.compile(); cg.run(wait=True)
      reps = 10 if sz <= (16 << 20) else 5
      t0 = time.perf_counter()
      for _ in range(reps): cg.run(wait=True)
      dt = (time.perf_counter() - t0) / reps
      metrics[f"transport/{label}/{sz >> 20}MiB/GBps"] = sz/1e9/dt
      print(f"  {label:28s} {sz>>20:2d} MiB: wall={dt*1e3:6.2f} ms ({sz/1e9/dt:5.2f} GB/s)")
  m0.free(); m1.free()

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--only", choices=("launch", "dram", "noc", "dma"))
  ap.add_argument("--json", type=pathlib.Path, help="also save unrounded measurements")
  args = ap.parse_args()
  metrics = {}
  cl = Cluster()
  try:
    c0 = cl.cards[0]
    print(f"Blackhole fw/bench: {[f'{c.name}={c.card}({c.grid.cols}x10,{c.grid.banks}b)' for c in cl.cards]}")
    if args.only in (None, "launch"): bench_launch(c0, metrics)
    if args.only in (None, "dram"): bench_dram(c0, metrics)
    if args.only in (None, "noc"): bench_noc(c0, metrics)
    if args.only in (None, "dma"): bench_dma(cl, metrics)
    if args.json: args.json.write_text(json.dumps(metrics, indent=2) + "\n")
  finally:
    cl.close()
    for c in cl.cards: c.close()

if __name__ == "__main__": main()
