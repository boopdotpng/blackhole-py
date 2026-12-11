"""Walk (table) streams vs queue streams (KAPI_FETCH calls from a C program, test/fetch_movers.c) on card 0.

  python -m bench.fetch stream      DRAM -> TRISC0 and TRISC2 -> DRAM, one slot per call vs the table's walk
  python -m bench.fetch boxes       non-affine 2-D boxes of tiles (pool / conv / pad footprints) vs contiguous slots
  python -m bench.fetch matmul      matmul operand traffic: A multicast along grid rows (NoC0), B down grid columns (NoC1,
                                    column groups), C written out; 13x10 and the full 138-core grid (last column 8 deep)
  python -m bench.fetch projection  projection.ttrv's traffic: weight blocks multicast down each column group, no A

Times include launch overhead; GB/s are decimal."""
import argparse, struct, time
from pathlib import Path

import numpy as np
import tinybh as bh
from tinybh import fw, streams
from bench.stream_tiles import peer, CB, COUNTER, PROFILE

MOVERS = Path(__file__).resolve().parent.parent / "test" / "fetch_movers.c"


def timed(dev, imgs, args, grid, ctrl, reps):
  addr, length = dev.load_code(imgs, ctrl_bytes=ctrl)
  workers = dev.grid_workers(grid)
  for core in workers: dev.card.write32(core, fw.ENGINE_ERR, 0)
  packed = struct.pack(f"<{len(args)}Q", *args)
  dev._launch_exec(addr, length, packed, grid).wait(30)
  start = time.perf_counter()
  for _ in range(reps): ev = dev._launch_exec(addr, length, packed, grid)
  ev.wait(30)
  dt = (time.perf_counter() - start) / reps
  for core in workers:
    if err := dev.card.read32(core, fw.ENGINE_ERR): raise RuntimeError(f"{core} ENGINE_ERR {err:#x}")
  return dt


def stream(dev, cores, size, depth, write, queue, reps, mib):
  grid = dev.launch_grid((cores,))
  buf = bh.zeros(((mib if cores > 1 else max(1, mib // 8)) << 20,), np.uint8, device=dev)
  total = buf.nbytes // size
  s = streams.Stream(write, 0, CB, size, depth, COUNTER, size, 1, total, cores, walk=((0, size),), queue=queue)
  tbl, role = streams.table([s]), int(write)
  mover = streams.program(MOVERS, tbl, ROLE=role, MODE=0, Q=0, TOTAL=total, CORES=cores, SIZE=size) if queue else streams.stub(role, tbl)
  imgs = {("ncrisc" if write else "brisc"): mover, ("trisc2" if write else "trisc0"): peer(total, cores, depth, write, size)}
  return total * size / timed(dev, imgs, [buf.addr], grid, 64, reps) / 1e9


def boxes(dev, br, bc, tb, depth, steps, reps, cores=None, R=64):
  """Every core reads `steps` boxes of br x bc tiles from an R x R tile grid at non-affine origins."""
  grid = dev.launch_grid((cores,) if cores else None)
  cores = grid[2]
  C = R
  src = bh.zeros((R * C * tb,), np.uint8, device=dev)
  slot = br * bc * tb
  s = streams.Stream(False, 0, CB, slot, depth, COUNTER, slot, 1, 0, cores, queue=True)
  tbl = streams.table([s])
  imgs = {"brisc": streams.program(MOVERS, tbl, ROLE=0, MODE=1, Q=0, STEPS=steps, R=R, C=C, TB=tb, BR=br, BC=bc),
          "trisc0": peer(steps * cores, cores, depth, False, slot)}
  return cores * steps * slot / timed(dev, imgs, [src.addr], grid, 64, reps) / 1e9


def operands(dev, full, size, depth, total, a, b, c, reps, seed=1, bgroup=0):
  """Matmul operand traffic. a / b: None, "table" or "queue"; c: write each core's output stream. Returns
  (seconds, DRAM GB/s, CB GB/s, A+B CB GB/s). Every core's input checksums and the whole output are checked."""
  grid = dev.launch_grid(None if full else (13, 10))
  gx, gy, cores = grid
  ring, line = size * depth, size * total
  rng = np.random.default_rng(seed)
  A = rng.integers(0, 1 << 32, (gy, total, size // 4), dtype=np.uint32)
  B = rng.integers(0, 1 << 32, (gx, total, size // 4), dtype=np.uint32)
  ins, desc, imgs, k = [], [], {}, 0
  common = dict(slot_bytes=size, chunk=size, depth=depth, per_slot=1, total=total, walk=((0, size),))
  for name, mode, axis, data in (("a", a, 0, A), ("b", b, 1, B)):
    if not mode: continue
    members = 255 if full else (gx if axis == 0 else gy)
    group = axis == 1 and bgroup > 0
    if group: members = bgroup
    desc.append(streams.Stream(False, len(ins), CB + k * ring, counter=COUNTER + 64 * k, members=members, axis=axis,
                               mstate=COUNTER + 256 * (k + 1), other=bool(axis), queue=mode == "queue", group=group,
                               **({"ystride": line} if axis == 0 else {"xstride": line}), **common))
    if mode == "queue":
      imgs["ncrisc" if axis else "brisc"] = (len(desc) - 1, len(ins), axis)
    ins.append(bh.array(data, device=dev))
    k += 1
  nin = k
  out = None
  if c:
    out = bh.zeros((gx, gy, total, size // 4), np.uint32, device=dev)
    desc.append(streams.Stream(True, len(ins), CB + k * ring, counter=COUNTER + 64 * k, xstride=gy * line, ystride=line, **common))
  tbl = streams.table(desc)
  for role, name in enumerate(("brisc", "ncrisc")):
    if isinstance(imgs.get(name), tuple):
      q, arg, axis = imgs[name]
      imgs[name] = streams.program(MOVERS, tbl, ROLE=role, MODE=5, Q=streams.queue_index(desc, q), ARG=arg, AXIS=axis, PERM=1, STEPS=total, SIZE=size)
    elif any((s.write != s.other) == bool(role) for s in desc): imgs[name] = streams.stub(role, tbl)
  imgs["trisc0"] = peer(total, 1, depth, False, size, count_streams=nin)
  if c: imgs["trisc2"] = peer(total, 1, depth, True, size, cb=CB + nin * ring, counter=COUNTER + 64 * nin)
  args = [x.addr for x in ins] + ([out.addr] if c else [])
  workers = dev.grid_workers(grid)
  if c:
    for core in workers: dev.card.write(core, CB + nin * ring, bytes(ring))
  dt = timed(dev, imgs, args, grid, 256 * (nin + 1), reps)
  for i, core in enumerate(workers):
    x, y = divmod(i, gy)
    want = (int(A[y, :, 0].sum()) if a else 0) + (int(B[x, :, 0].sum()) if b else 0)
    if dev.card.read32(core, PROFILE + 8) != want & 0xFFFFFFFF: raise ValueError(f"{core} input checksum mismatch")
  if c:
    got = out.numpy().view(np.uint32).reshape(gx, gy, total, -1)
    for i in range(cores):
      x, y = divmod(i, gy)
      if (got[x, y, :, 0] != np.arange(1, total + 1)).any(): raise ValueError(f"core ({x},{y}) output mismatch")
  groups = sum(-(-h // bgroup) for h in [gy] * (gx - 1) + [cores - (gx - 1) * gy]) if bgroup else gx
  dram = ((gy if a else 0) + (groups if b else 0) + (cores if c else 0)) * line
  cb = (nin + int(c)) * cores * line
  return dt, dram / dt / 1e9, cb / dt / 1e9, nin * cores * line / dt / 1e9


def matmul_ceiling(ab_cb, gx, gy, cores, n=4096):
  """TFLOPS an n^3 bf16 matmul could reach if A and B reached the CBs at `ab_cb` GB/s: each core receives its
  (n / gy) x n panel of A and n x (n / gx) panel of B."""
  per_core = n * 2 * (n / gy + n / gx)
  return 2 * n ** 3 / (cores * per_core / (ab_cb * 1e9)) / 1e12


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("what", choices=("stream", "boxes", "matmul", "projection"))
  ap.add_argument("--reps", type=int, default=9)
  ap.add_argument("--mib", type=int, default=96)
  ap.add_argument("--sizes", nargs="+", type=int)
  ap.add_argument("--depths", nargs="+", type=int)
  args = ap.parse_args()
  dev = bh.Device(0)
  if args.what == "stream":
    print("dir,cores,size,depth,table_GB/s,queue_GB/s")
    for write in (False, True):
      for cores in (1, dev.launch_grid(None)[2]):
        for size in args.sizes or (512, 1024, 2048, 4096):
          for depth in args.depths or (4,):
            t, q = (stream(dev, cores, size, depth, write, queue, args.reps, args.mib) for queue in (False, True))
            print("write" if write else "read", cores, size, depth, f"{t:.1f}", f"{q:.1f}", sep=",", flush=True)
  elif args.what == "boxes":
    print("cores,box,tile,depth,slot_B,boxes_64x64_GB/s,boxes_256x256_GB/s,contiguous_queue_GB/s")
    full = dev.launch_grid(None)[2]
    for cores in (1, full):
      for br, bc, tb in ((2, 3, 1024), (3, 3, 1024), (2, 2, 2048), (1, 4, 1024), (4, 1, 1024)):
        for depth in args.depths or (4,):
          small, big = (boxes(dev, br, bc, tb, depth, 64, args.reps, cores, R) for R in (64, 256))
          q = stream(dev, cores, br * bc * tb, depth, False, True, args.reps, args.mib)
          print(cores, f"{br}x{bc}", tb, depth, br * bc * tb, f"{small:.1f}", f"{big:.1f}", f"{q:.1f}", sep=",", flush=True)
  elif args.what == "matmul":
    print("grid,size,depth,A,B,DRAM_GB/s,CB_GB/s,AB_CB_GB/s,4096^3_ceiling_TFLOPS")
    for full in (False, True):
      for size in args.sizes or (2048, 4096, 8192):
        for depth in args.depths or (4,):
          total = max(1, (args.mib << 20) // (130 * size))
          for a, b in (("table", "table"), ("table", "queue"), ("queue", "queue")):
            dt, dram, cb, ab = operands(dev, full, size, depth, total, a, b, True, args.reps)
            gx, gy, cores = dev.launch_grid(None if full else (13, 10))
            print("138" if full else "13x10", size, depth, a, b, f"{dram:.1f}", f"{cb:.1f}", f"{ab:.1f}",
                  f"{matmul_ceiling(ab, gx, gy, cores):.0f}", sep=",", flush=True)
  else:
    # projection.ttrv: BATCH 32 bfp8 tiles (1088 B) per weight block, multicast down a column of 10 (8 in the last column)
    # Column groups of g cores (g = 10: the whole column, as projection.ttrv; 1: every core reads its own copy)
    print("grid,block_B,depth,B,group,weights_DRAM_GB/s,delivered_GB/s")
    size = 32 * 1088
    for depth in args.depths or (2, 4):
      for b in ("table", "queue"):
        for g in (10, 5, 2, 1):
          total = max(1, (args.mib << 20) // (130 * size))
          dt, dram, cb, ab = operands(dev, True, size, depth, total, None, b, False, args.reps, bgroup=g)
          print("138", size, depth, b, g, f"{dram:.1f}", f"{cb:.1f}", sep=",", flush=True)


if __name__ == "__main__": main()
