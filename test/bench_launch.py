"""Launch-path benchmark: back-to-back dispatch, single launch round trip, and program upload (cache miss).
  python3 test/bench_launch.py [--card 0]"""
import argparse, struct, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fw
from device import Device, Signal
from hcq import ComputeQueue, pack_phys_rect
from compiler import isa

NOP = struct.pack("<I", isa.addi())

def program(roles, pad_words=0, tag=0):
  body = struct.pack(f"<{pad_words + 1}I", *[isa.addi()] * pad_words, isa.addi(rd=0, imm=tag & 0x7FF))
  return {r: body for r in roles}

def back_to_back(dev, progs, n):
  """n PKT_EXECs over the full grid in one command buffer, cycling through `progs`; returns us per launch."""
  _, targets = dev._launch_layout(None)
  rects = [pack_phys_rect(t) for t in targets]
  uploaded = [dev.upload_program(p) for p in progs]
  done_off = dev.alloc_host(64)
  done = Signal(dev.host, done_off)
  q = ComputeQueue()
  for i in range(n):
    addr, nbytes, key = uploaded[i % len(uploaded)]
    q.exec(addr, nbytes, key, rects, len(dev.workers))
  q.signal(done.addr, 0)
  cb = q.build(dev)
  best = float("inf")
  for rep in range(3):
    struct.pack_into("<Q", dev.host.mem, done_off, 0)
    cb.signal_pkt_off = None
    struct.pack_into("<Q", dev.host.mem, cb.cmd_off + n * 64 + 16, rep + 1)
    t = time.perf_counter()
    dev.submit_cp(cb.cmd_addr, cb.cmd_bytes)
    done.wait(rep + 1, timeout=60)
    best = min(best, time.perf_counter() - t)
  return best / n * 1e6

def round_trip(dev, images, n):
  dev.run(images); dev.synchronize()
  t = time.perf_counter()
  for _ in range(n):
    dev.run(images)
    dev.synchronize()
  return (time.perf_counter() - t) / n * 1e6

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--card", type=int, default=0)
  args = ap.parse_args()
  dev = Device(args.card)
  try:
    five = fw.ROLES
    print(f"workers: {len(dev.workers)}")
    print(f"back-to-back, brisc nop      : {back_to_back(dev, [program(['brisc'])], 2000):7.2f} us/launch")
    print(f"back-to-back, 5-role nop     : {back_to_back(dev, [program(five)], 2000):7.2f} us/launch")
    print(f"round trip run+sync, brisc   : {round_trip(dev, program(['brisc']), 300):7.2f} us")
    print(f"round trip run+sync, 5-role  : {round_trip(dev, program(five), 300):7.2f} us")
    for kib in (4, 16):
      words = kib * 1024 // 4 // 5 - 4
      progs = [program(five, words, tag=i + 1) for i in range(64)]
      print(f"back-to-back, distinct {kib:2d} KiB: {back_to_back(dev, progs, 640):7.2f} us/launch (upload every launch)")
  finally:
    dev.close()

if __name__ == "__main__": main()
