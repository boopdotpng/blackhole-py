"""Measure slot throughput with a TRISC0 consumer or a TRISC2 producer on card 0.

Run with python -m bench.stream_tiles. Faces are tightly packed in DRAM. The L1
slot includes space for every read phase. Times include launch overhead.
"""
import argparse, os
import struct
import time
from pathlib import Path

import numpy as np
import tinybh as bh
from tinybh import fw, streams

PROFILE = fw.L1_SIZE - 4096
CB, COUNTER = fw.KERNEL_DATA_BASE, fw.CTRL_BASE
SIZES = (144, 272, 512, 576, 1024, 1088, 2048, 4096)


def peer(total, cores, depth, write, slot_bytes, sample_offset=0, count_streams=1, cb=CB, counter=COUNTER):
  """TRISC0 sums one payload word per slot. TRISC2 stamps each slot before publishing it (bench/stream_peer.c)."""
  defs = dict(TOTAL=total, CORES=cores, DEPTH=depth, WRITE=int(write), SLOT=slot_bytes, SAMPLE=sample_offset,
              NSTREAMS=count_streams, CB=cb, COUNTER=counter, PROFILE=PROFILE)
  return fw.compile([Path(__file__).with_name("stream_peer.c").resolve()], 0, fw.CODE_SLOT_BYTES,
                    ("-flto", *(f"-D{k}={v}u" for k, v in defs.items())))


def measure(dev, grid, buf, size, depth, write, fifo, reps, profile, nstreams=1, chunk=None, pitch=None):
  if size < 64 or size % 16: raise ValueError("benchmark slots must be at least 64 bytes and a multiple of 16")
  chunk = size if chunk is None else chunk
  pitch = chunk if pitch is None else pitch
  if chunk <= 0 or size % chunk or pitch < chunk: raise ValueError("chunk must divide size and pitch must cover a chunk")
  per = size // chunk
  footprint = per * pitch
  total = buf.nbytes // nstreams // footprint
  slot_bytes = (size + (48 if size % 64 else 0) + 63) & ~63
  stride = (total * footprint) & ~63
  total = stride // footprint
  desc = [streams.Stream(write, 0, CB + k * slot_bytes * depth, slot_bytes, depth, COUNTER + k * fw.DM_CTRL_BYTES, chunk, per, total,
                         grid[2], off=k * stride, walk=((0, pitch),)) for k in range(nstreams)]
  images = streams.images(desc, fifo=fifo)
  images["trisc2" if write else "trisc0"] = peer(total, grid[2], depth, write, slot_bytes, 64 if size % 64 else 0, nstreams)
  args = struct.pack("<Q", buf.addr)
  if profile:
    images["ncrisc" if write else "brisc"] = streams.mover(int(write), desc, fifo=fifo, PROFILE=PROFILE)
  addr, length = dev.load_code(images, ctrl_bytes=fw.DM_CTRL_BYTES*nstreams)
  workers = dev.grid_workers(grid)
  for core in workers: dev.card.write32(core, fw.DM_ERR, 0)
  dev._launch_exec(addr, length, args, grid).wait(30)
  start = time.perf_counter()
  for _ in range(reps): ev = dev._launch_exec(addr, length, args, grid)
  ev.wait(30)
  elapsed = (time.perf_counter() - start) / reps
  for core in workers:
    if err := dev.card.read32(core, fw.DM_ERR): raise RuntimeError(f"{core} DM_ERR {err:#x}")
  row = [f"{nstreams * total / elapsed / 1e6:.3f}", f"{nstreams * total * size / elapsed / 1e9:.3f}"]
  if profile:
    local_slots = (total + grid[2] - 1) // grid[2]
    row.extend(f"{dev.card.read32(workers[0], PROFILE + off) / (local_slots*nstreams):.2f}" for off in (0, 4))
  return row


def multicast(dev, gx, gy, size, depth, total, fifo=True, reps=3, seed=1):
  """Two input CBs consumed in lockstep by TRISC0, and an independent TRISC2 output CB."""
  grid = dev.launch_grid((gx, gy))
  if size % 64: raise ValueError("multicast benchmark slabs must be 64-byte aligned")
  ring, line = size * depth, size * total
  rng = np.random.default_rng(seed)
  a, b = [rng.integers(0, 1 << 32, (n, total, size//4), dtype=np.uint32) for n in (gy, gx)]
  inputs = [bh.array(x, device=dev) for x in (a, b)]
  out = bh.zeros((gy, gx, total, size//4), np.uint32, device=dev)
  common = dict(slot_bytes=size, chunk=size, depth=depth, per_slot=1, total=total, walk=((0, size),))
  desc = [
    streams.Stream(False, 0, CB, ctrl=COUNTER, share="row", ystride=line, **common),
    streams.Stream(False, 1, CB+ring, ctrl=COUNTER+fw.DM_CTRL_BYTES, share="col", xstride=line, **common),
    streams.Stream(True, 2, CB+2*ring, ctrl=COUNTER+2*fw.DM_CTRL_BYTES, xstride=line, ystride=gx*line, **common),
  ]
  imgs = streams.images(desc, fifo=fifo)
  imgs["trisc0"] = peer(total, 1, depth, False, size, count_streams=2)
  imgs["trisc2"] = peer(total, 1, depth, True, size, cb=CB+2*ring, counter=COUNTER+2*fw.DM_CTRL_BYTES)
  addr, length = dev.load_code(imgs, ctrl_bytes=3*fw.DM_CTRL_BYTES)
  args = struct.pack("<3Q", inputs[0].addr, inputs[1].addr, out.addr)
  workers = dev.grid_workers(grid)
  for core in workers:
    dev.card.write32(core, fw.DM_ERR, 0)
    dev.card.write(core, CB+2*ring, bytes(ring))
  dev._launch_exec(addr, length, args, grid).wait(30)
  start = time.perf_counter()
  for _ in range(reps): ev = dev._launch_exec(addr, length, args, grid)
  ev.wait(30)
  elapsed = (time.perf_counter()-start)/reps
  for x in range(gx):
    for y in range(gy):
      core = workers[x*gy+y]
      if err := dev.card.read32(core, fw.DM_ERR): raise RuntimeError(f"{core} DM_ERR {err:#x}")
      expected = (int(a[y,:,0].sum()) + int(b[x,:,0].sum())) & 0xffffffff
      if dev.card.read32(core, PROFILE+8) != expected: raise ValueError(f"{core} input checksum mismatch")
  expected = np.zeros((gy, gx, total, size//4), dtype=np.uint32)
  expected[:,:,:,0] = np.arange(1, total+1)
  np.testing.assert_array_equal(out.numpy(), expected)
  return elapsed, (gx+gy+gx*gy)*line / elapsed / 1e9, 3*gx*gy*line / elapsed / 1e9


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--multicast", action="store_true", help="13x10 row A, column B, output C traffic")
  ap.add_argument("--mib", type=int, default=32)
  ap.add_argument("--depths", nargs="+", type=int, default=range(2, 5))
  ap.add_argument("--sizes", nargs="+", type=int)
  ap.add_argument("--chunk", type=int, help="bytes per chunk, defaults to the entire slot")
  ap.add_argument("--pitch", type=int, help="DRAM bytes between adjacent chunks, defaults to chunk size")
  ap.add_argument("--bank", type=int, choices=range(8), help="use one DRAM bank")
  ap.add_argument("--cores", nargs="+", type=int)
  ap.add_argument("--streams", type=int, choices=range(1, 7), nargs="+", default=[1])
  ap.add_argument("--baseline", action="store_true", help="mark configurations exceeding the original 12-tid budget")
  ap.add_argument("--write", action="store_true")
  ap.add_argument("--profile", action="store_true", help="measure cycles and retired instructions on core 0")
  ap.add_argument("--poll", action="store_true")
  ap.add_argument("--reps", type=int, default=3)
  args = ap.parse_args()
  sizes = args.sizes or ((512, 2048) if args.multicast else SIZES)
  dev = bh.Device(int(os.getenv("CARD", "1")))
  if args.multicast:
    print("gx,gy,size,depth,slots_per_core,us,DRAM_GB/s,CB_GB/s")
    for size in sizes:
      for depth in args.depths:
        if args.baseline and depth*2 > 12: continue
        total = max(1, (args.mib << 20) // (130*size))
        dt, dram, cb = multicast(dev, 13, 10, size, depth, total, not args.poll, args.reps)
        print(13, 10, size, depth, total, f"{dt*1e6:.2f}", f"{dram:.3f}", f"{cb:.3f}", sep=",", flush=True)
    return
  print("streams,cores,size,depth,Mslots/s,GB/s" + (",cycles/slot,insns/slot" if args.profile else ""), flush=True)
  for cores in args.cores or (1, dev.launch_grid(None)[2]):
    grid = dev.launch_grid((cores,))
    buf = bh.zeros(((args.mib if cores > 1 else max(1, args.mib // 8)) << 20,), np.uint8, device=dev, bank=args.bank)
    for size in sizes:
      for depth in args.depths:
        for n in args.streams:
          row = (["unsupported"] * (4 if args.profile else 2) if args.baseline and n*depth > 12 else
                 measure(dev, grid, buf, size, depth, args.write, not args.poll, args.reps, args.profile, n, args.chunk, args.pitch))
          print(n, cores, size, depth, *row, sep=",", flush=True)


if __name__ == "__main__": main()
