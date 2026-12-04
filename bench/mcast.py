"""Delivering the same bytes to every core of a group: who reads DRAM and who multicasts. One-shot (resident) copies of
S bytes into the same L1 address on every core, timed from the CP. Launch grid 13 x 10 = 130 workers (full columns).

  dram    every core reads all S bytes itself (2 chunks in flight per core)
  one     the group's first core reads each chunk and multicasts it to the rest of the group
  (split readers, each member multicasting its own share to the whole group, are not run: concurrent multicasts to
  overlapping rectangles without path reservation can deadlock the NoC (tt-isa-documentation NoC README), and the
  compiler rejects them.)

Groups: col (13 groups of 10, one column), row (10 groups of 13, across the DRAM-column gap), all (one group of 130).
mnoc: the NoC the multicasts go out on (0: BRISC reads and multicasts in turn; 1: NCRISC multicasts while BRISC
reads the next chunk). gap: rectangles across the DRAM columns as one multicast, or split in two."""
import sys, io, contextlib, itertools, json
import numpy as np
import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import ir, noc
from tinybh.compiler.ir import Rect
from tinybh.device import raw_array, raw_zeros

GX, GY = 13, 10

@bh.kernel(grid=(GX, GY))
def deliver(k, src, out, *, S: int, C: int, variant: str, group: str, mnoc: int, check: bool, gap: str, D: int = 2, F: int = 1, nodram: bool = False, nomcast: bool = False):
  n = S // C
  buf = k.l1(S, grid=True)
  x, y = k.core_x, k.core_y
  G, m, rect = {"col": (GY, y, Rect(x, 0, x, GY - 1)), "row": (GX, x, Rect(0, y, GX - 1, y)),
                "all": (GX * GY, x * GY + y, Rect(0, 0, GX - 1, GY - 1))}[group]
  got = k.sflag(1, grid=True)        # got / got2: chunks the group reader multicast on NoC0 / NoC1 that landed here
  got2 = k.sflag(1, grid=True)
  landed = k.sflag(grid=True)        # sender: chunks whose DRAM read is complete (BRISC -> NCRISC)
  tid = k.alloc_tids(D)
  if variant == "dram":
    with k.core("brisc"):
      for c in range(n):
        if c >= D: k.dma_wait(tid + c % D)
        k.dma_read(buf, src, C, l1_off=c * C, ext_off=c * C, tid=tid + c % D)
      for t in bh.unroll(D): k.dma_wait(tid + t)
      k.sync_set(landed, 1)   # for the check's NCRISC read-back
  else:
    # Reader: D DRAM reads in flight; chunk j is published in order once it lands: multicast on NoC0 by BRISC
    # (mnoc 0), handed to NCRISC to multicast on NoC1 (mnoc 1), or alternately (mnoc 2: even chunks NoC0, odd NoC1).
    mine = n * (m == 0)
    with k.core("brisc"):
      for i in range(mine + D - 1):
        if i < mine and not nodram: k.dma_read(buf, src, C, l1_off=i * C, ext_off=i * C, tid=tid + i % D)
        j = i - (D - 1)
        if j >= 0:
          k.dma_wait(tid + j % D)
          if mnoc == 0: k.dma_mcast(buf, buf, rect, C, got, j + 1, noc=0, off=j * C, idx=0, include_self=False)
          elif mnoc == 1: k.sync_set(landed, j + 1)
          else:
            if j % 2 == 0: k.dma_mcast(buf, buf, rect, C, got, j // 2 + 1, noc=0, off=j * C, idx=0, include_self=False)
            k.sync_set(landed, j + 1)
    if mnoc:
      with k.core("ncrisc"):
        for i in range(mine // 2 if mnoc == 2 else mine):
          c = 2 * i + 1 if mnoc == 2 else i
          k.wait(landed, c + 1, role="ncrisc")
          if nomcast: pass
          elif F == 1: k.dma_mcast(buf, buf, rect, C, got2, i + 1, noc=1, off=c * C, idx=0, include_self=False)
          else:   # flag every F chunks (F = 0: only the last); payload-only multicasts in between
            if (i + 1) % max(F, 1) == 0 and F or i == (mine // 2 if mnoc == 2 else mine) - 1:
              k.dma_mcast(buf, buf, rect, C, got2, i + 1, noc=1, off=c * C, idx=0, include_self=False)
            else: k.dma_mcast(buf, buf, rect, C, None, 0, noc=1, off=c * C, idx=0, include_self=False)
    with k.core("brisc"):   # receivers: wait for the group's reader
      if m != 0 and not nomcast:
        if mnoc != 1: k.wait(got, n if mnoc == 0 else (n + 1) // 2, idx=0, role="brisc")
        if mnoc != 0: k.wait(got2, n if mnoc == 1 else n // 2, idx=0, role="brisc")
  if check:
    with k.core("ncrisc"):   # the receive waits above ran on BRISC: wait here too before reading buf
      if variant == "dram": k.wait(landed, 1, role="ncrisc")
      if variant == "one":
        if m != 0:
          if mnoc != 1: k.wait(got, n if mnoc == 0 else (n + 1) // 2, idx=0, role="ncrisc")
          if mnoc != 0: k.wait(got2, n if mnoc == 1 else n // 2, idx=0, role="ncrisc")
        else:
          k.wait(landed, n if mnoc else 0, role="ncrisc")
      k.dma_write(out, buf, S, ext_off=k.core_id * S)

_split_rects = noc._mcast_rects
def run(S, C, variant, group, mnoc, check=False, reps=3, gap="straight", D=2, F=1, nodram=False, nomcast=False, page=4096):
  noc._mcast_rects = _split_rects if gap == "split" else (lambda r: [r])
  src_np = np.random.default_rng(S).integers(0, 1 << 16, S // 2, dtype=np.uint16)
  src = bh.Buffer(bh.Device(0) if not hasattr(run, "dev") else run.dev, (S // 2,), dtypes.bf16, page=page).copy_from(src_np)
  out = raw_zeros(S // 2 * (GX * GY if check else 1), dtypes.bf16)
  kw = dict(S=S, C=C, variant=variant, group=group, mnoc=mnoc, check=check, gap=gap, D=D, F=F, nodram=nodram, nomcast=nomcast)
  deliver(src, out, **kw).wait()
  if check:
    got = out.raw().reshape(-1, S // 2)
    bad = [c for c in range(GX * GY) if not np.array_equal(got[c * 0 + c], src_np)]
    return bad
  best = None
  for _ in range(reps):
    with contextlib.redirect_stdout(io.StringIO()): deliver(src, out, profile=True, **kw)
    p = src.device.last_profile
    if best is None or p.us < best.us: best = p
  dram_rd = int(best.dram["slv_rd_words"].sum()) * 64
  return best.us, dram_rd

if __name__ == "__main__":
  if "--check" in sys.argv:
    for variant, group, mnoc, gap in itertools.product(("dram", "one"), ("col", "row", "all"), (0, 1), ("straight", "split")):
      if variant == "dram" and (group != "col" or mnoc or gap == "split"): continue
      if gap == "split" and group == "col": continue
      bad = run(65536, 4096, variant, group, mnoc, check=True, gap=gap)
      print(f"check {variant:5s} {group:3s} mnoc{mnoc} {gap:8s}: {'ok' if not bad else f'BAD cores {bad[:8]}'}", flush=True)
    raise SystemExit
  rows = []
  if "--flags" in sys.argv:
    for g in ("all", "col"):
      for F in (1, 4, 0):
        bad = run(262144, 16384, "one", g, 1, check=True, D=4, F=F)
        print(f"check one {g} mnoc1 F{F}: {'ok' if not bad else f'BAD {bad[:8]}'}", flush=True)
    for page in (2048, 4096, 8192, 16384):
      for D in (2, 4, 8):
        us, rd = run(786432, 16384, "one", "all", 1, D=D, nomcast=True, page=page)
        print(f"reader alone, page {page:5d}, D{D:2d} x 16K in flight: {786432 / us / 1e3:6.2f} GB/s ({786432 / us / 1e3 / 1.35:5.1f} B/cycle)", flush=True)
    for page in (4096, 16384):
      for F in (1, 0):
        bad = run(262144, 16384, "one", "all", 1, check=True, D=4, F=F, page=page)
        us, rd = run(786432, 16384, "one", "all", 1, D=4, F=F, page=page)
        print(f"all mnoc1 F{F} page {page}: {'ok' if not bad else 'BAD'}  per-core {786432 / us / 1e3:6.2f} GB/s ({786432 / us / 1e3 / 1.35:5.1f} B/cycle)", flush=True)
    raise SystemExit
    for g, mn, F, nd in itertools.product(("all", "col"), (0, 1), (1, 4, 0), (False, True)):
      if mn == 0 and F != 1: continue
      us, rd = run(786432, 16384, "one", g, mn, D=4, F=F, nodram=nd)
      print(f"{g:3s} mnoc{mn} F{F} {'no dram' if nd else 'dram   '} {us:7.1f} us  per-core {786432 / us / 1e3:6.2f} GB/s"
            f"  ({786432 / us / 1e3 / 1.35:5.1f} B/cycle)", flush=True)
    raise SystemExit
  sweep = [("dram", "col", 0, "straight", D) for D in (2, 4)]
  sweep += [("one", g, mn, "straight", D) for g in ("all", "col") for mn in (0, 1, 2) for D in (2, 4, 8)]
  if "--check2" in sys.argv:
    for v, g, mn, gap, D in sweep:
      bad = run(262144, 16384, v, g, mn, check=True, gap=gap, D=D)
      print(f"check {v} {g} mnoc{mn} D{D}: {'ok' if not bad else f'BAD {bad[:8]}'}", flush=True)
    raise SystemExit
  for S in (262144, 786432):
    for C in (8192, 16384):
      for v, g, mn, gap, D in sweep:
        us, rd = run(S, C, v, g, mn, gap=gap, D=D)
        per_core = S / us / 1e3
        r = dict(S=S, C=C, variant=v, group=g if v != "dram" else "-", mnoc=mn, D=D, us=round(us, 2),
                 per_core_GBs=round(per_core, 2), delivered_GBs=round(per_core * GX * GY, 1), dram_MB=round(rd / 1e6, 2))
        rows.append(r); print(json.dumps(r), flush=True)
  json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "/dev/null", "w"))
