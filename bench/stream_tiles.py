"""Measure slot throughput with a TRISC0 consumer or a TRISC2 producer on card 0.

Run with python -m bench.stream_tiles. Faces are tightly packed in DRAM. The L1
slot includes space for every read phase. Times include launch overhead.
"""
import argparse
import struct
import time

import tinybh as bh
from tinybh import fw, streams
from tinybh.compiler import isa
from tinybh.compiler.rv import RvAsm
from tinybh.device import raw_zeros

PROFILE = fw.L1_SIZE - 4096
CB, COUNTER = fw.KERNEL_DATA_BASE, fw.CTRL_BASE
SIZES = (144, 272, 512, 576, 1024, 1088, 2048, 4096)


def peer(total, cores, depth, write, slot_bytes, sample_offset=0, count_streams=1, cb=CB, counter=COUNTER):
  """TRISC0 sums one payload word per slot. TRISC2 stamps each slot before publishing it."""
  a = RvAsm()
  count, limit, observed, index, base = range(10, 15)
  quotient, remainder = divmod(total, cores)
  a.lw_abs(index, fw.CORE_ID)
  a.li(count, remainder)
  a.emit(isa.sltu(rd=limit, rs1=index, rs2=count))
  a.li(count, quotient)
  a.emit(isa.add(rd=limit, rs1=limit, rs2=count))
  a.li(count, 0)
  a.li(base, counter)
  a.branch(isa.beq, count, limit, "end")
  ptr, end, stride, checksum = range(15, 19)
  a.li(ptr, cb)
  a.li(end, cb + depth * slot_bytes)
  a.li(stride, slot_bytes)
  a.li(checksum, 0)
  a.label("slot")
  for k in range(count_streams):
    a.label(f"wait{k}")
    a.emit(isa.fence())
    a.emit(isa.lw(rd=observed, rs1=base, imm=64*k + (32 if write else 0)))
    if write: a.emit(isa.addi(rd=observed, rs1=observed, imm=depth))
    a.branch(isa.bgeu, count, observed, f"wait{k}")
    addr = ptr
    if k:
      addr = 19
      a.li(addr, k * depth * slot_bytes)
      a.emit(isa.add(rd=addr, rs1=addr, rs2=ptr))
    a.emit(isa.addi(rd=20, rs1=count, imm=1))
    if write:
      a.emit(isa.sw(rs1=addr, rs2=20, imm=0))
      a.emit(isa.fence())
    else:
      a.emit(isa.lw(rd=observed, rs1=addr, imm=sample_offset))
      a.emit(isa.add(rd=checksum, rs1=checksum, rs2=observed))
    a.emit(isa.sw(rs1=base, rs2=20, imm=64*k + (0 if write else 32)))
  a.emit(isa.addi(rd=count, rs1=count, imm=1))
  a.emit(isa.add(rd=ptr, rs1=ptr, rs2=stride))
  a.branch(isa.bne, ptr, end, "publish")
  a.li(ptr, cb)
  a.label("publish")
  a.branch(isa.bltu, count, limit, "slot")
  if not write: a.sw_abs(PROFILE + 8, checksum)
  a.emit(isa.fence())
  a.label("end")
  return a.finish()


def profiled_stub(role, tbl):
  # PC-relative table after the return stub. KAPI preserves t3 and t4.
  a = RvAsm()
  a.emit(isa.addi(rd=11, rs1=10, imm=0))
  a.emit(10 << 7 | 0x17)  # auipc a0, 0
  a.emit(isa.addi(rd=10, rs1=10, imm=0))
  a.li(12, role)
  def csr(rd, address): return address << 20 | 2 << 12 | rd << 7 | 0x73  # csrrs rd, csr, zero
  a.emit(csr(28, 0xc00))
  a.emit(csr(29, 0xc02))
  a.emit(isa.jalr(rd=1, rs1=0, imm=fw.KAPI_STREAMS))
  a.emit(csr(10, 0xc00))
  a.emit(csr(11, 0xc02))
  a.emit(isa.sub(rd=10, rs1=10, rs2=28))
  a.emit(isa.sub(rd=11, rs1=11, rs2=29))
  a.sw_abs(PROFILE, 10)
  a.sw_abs(PROFILE + 4, 11)
  a.emit(isa.fence())
  code = bytearray(a.finish() + fw.RET_STUB)
  struct.pack_into("<I", code, 8, isa.addi(rd=10, rs1=10, imm=len(code)-4))
  return bytes(code) + tbl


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
  desc = [streams.Stream(write, 0, CB + k * slot_bytes * depth, slot_bytes, depth, COUNTER + k * 64, chunk, per, total,
                         grid[2], off=k * stride, walk=((0, pitch),)) for k in range(nstreams)]
  images = streams.images(desc, fifo=fifo)
  images["trisc2" if write else "trisc0"] = peer(total, grid[2], depth, write, slot_bytes, 64 if size % 64 else 0, nstreams)
  args = struct.pack("<Q", buf.addr)
  if profile:
    images["ncrisc" if write else "brisc"] = profiled_stub(int(write), streams.table(desc, fifo=fifo))
  addr, length = dev.load_code(images, ctrl_bytes=64*nstreams)
  workers = dev.grid_workers(grid)
  for core in workers: dev.card.write32(core, fw.ENGINE_ERR, 0)
  dev._launch_exec(addr, length, args, grid).wait(30)
  start = time.perf_counter()
  for _ in range(reps): ev = dev._launch_exec(addr, length, args, grid)
  ev.wait(30)
  elapsed = (time.perf_counter() - start) / reps
  for core in workers:
    if err := dev.card.read32(core, fw.ENGINE_ERR): raise RuntimeError(f"{core} ENGINE_ERR {err:#x}")
  row = [f"{nstreams * total / elapsed / 1e6:.3f}", f"{nstreams * total * size / elapsed / 1e9:.3f}"]
  if profile:
    local_slots = (total + grid[2] - 1) // grid[2]
    row.extend(f"{dev.card.read32(workers[0], PROFILE + off) / (local_slots*nstreams):.2f}" for off in (0, 4))
  return row


def multicast(dev, gx, gy, size, depth, total, fifo=True, reps=3, seed=1):
  """Two input CBs consumed in lockstep by TRISC0, and an independent TRISC2 output CB."""
  import numpy as np
  from tinybh.device import raw_array
  grid = dev.launch_grid((gx, gy))
  if size % 64: raise ValueError("multicast benchmark slabs must be 64-byte aligned")
  ring, line = size * depth, size * total
  rng = np.random.default_rng(seed)
  a, b = [rng.integers(0, 1 << 32, (n, total, size//4), dtype=np.uint32) for n in (gy, gx)]
  inputs = [raw_array(x, device=dev) for x in (a, b)]
  out = raw_zeros((gy, gx, total, size//4), "u32", device=dev)
  common = dict(slot_bytes=size, chunk=size, depth=depth, per_slot=1, total=total, walk=((0, size),))
  desc = [
    streams.Stream(False, 0, CB, counter=COUNTER, members=gx, ystride=line, mstate=COUNTER+256, **common),
    streams.Stream(False, 1, CB+ring, counter=COUNTER+64, other=True, members=gy, axis=1, xstride=line,
                   mstate=COUNTER+512, **common),
    streams.Stream(True, 2, CB+2*ring, counter=COUNTER+128, xstride=line, ystride=gx*line, **common),
  ]
  imgs = streams.images(desc, fifo=fifo)
  imgs["trisc0"] = peer(total, 1, depth, False, size, count_streams=2)
  imgs["trisc2"] = peer(total, 1, depth, True, size, cb=CB+2*ring, counter=COUNTER+128)
  addr, length = dev.load_code(imgs, ctrl_bytes=768)
  args = struct.pack("<3Q", inputs[0].addr, inputs[1].addr, out.addr)
  workers = dev.grid_workers(grid)
  for core in workers:
    dev.card.write32(core, fw.ENGINE_ERR, 0)
    dev.card.write(core, CB+2*ring, bytes(ring))
  dev._launch_exec(addr, length, args, grid).wait(30)
  start = time.perf_counter()
  for _ in range(reps): ev = dev._launch_exec(addr, length, args, grid)
  ev.wait(30)
  elapsed = (time.perf_counter()-start)/reps
  for x in range(gx):
    for y in range(gy):
      core = workers[x*gy+y]
      if err := dev.card.read32(core, fw.ENGINE_ERR): raise RuntimeError(f"{core} ENGINE_ERR {err:#x}")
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
  dev = bh.Device(0)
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
    buf = raw_zeros(((args.mib if cores > 1 else max(1, args.mib // 8)) << 20,), "u8", device=dev, bank=args.bank)
    for size in sizes:
      for depth in args.depths:
        for n in args.streams:
          row = (["unsupported"] * (4 if args.profile else 2) if args.baseline and n*depth > 12 else
                 measure(dev, grid, buf, size, depth, args.write, not args.poll, args.reps, args.profile, n, args.chunk, args.pitch))
          print(n, cores, size, depth, *row, sep=",", flush=True)


if __name__ == "__main__": main()
