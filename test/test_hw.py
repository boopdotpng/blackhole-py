"""Opt-in hardware tests for the device runtime and HCQ2 Command Processor: BH_HW=1 python3 -m pytest test/"""
import os
import struct
import time
import unittest
from pathlib import Path

import numpy as np

import fw
from hcq import ComputeQueue
from hw import isa
from test.rv import T1, T2, assemble, li


def _hw_cards():
  if (dev := os.environ.get("BH_DEVICE")) is not None: return (int(dev),)
  return (0, 1)


@unittest.skipUnless(os.environ.get("BH_HW") == "1", "set BH_HW=1 to run on hardware")
class TestHardware(unittest.TestCase):
  def test_buffer_roundtrip(self):
    from device import Device
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          values = np.arange(2051, dtype=np.float32)
          np.testing.assert_array_equal(dev.array(values).numpy(), values)
          np.testing.assert_array_equal(dev.array(values, "bf16").numpy(),
                                        ((values.view(np.uint32).astype(np.uint64) + 0x7FFF +
                                          ((values.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16))
        finally: dev.close()

  def test_wait_signal_timestamp_packets(self):
    from device import Device, Signal
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          gate_off, ts0_off, ts1_off, done_off = (dev.alloc_host(64, align=64) for _ in range(4))
          for off in (gate_off, ts0_off, ts1_off, done_off): struct.pack_into("<2Q", dev.host.mem, off, 0, 0)
          done = Signal(dev.host, done_off)

          q = ComputeQueue()
          q.timestamp(dev.host.noc_addr + ts0_off)
          q.wait(dev.host.noc_addr + gate_off, 5)
          q.timestamp(dev.host.noc_addr + ts1_off)
          q.signal(dev.host.noc_addr + done_off, 99)
          q.build(dev).submit(signal_timeline=False)

          time.sleep(0.01)
          self.assertEqual(done.value, 0)
          struct.pack_into("<Q", dev.host.mem, gate_off, 5)
          done.wait(99, timeout=5.0)
          t0 = struct.unpack_from("<Q", dev.host.mem, ts0_off + 8)[0]
          t1 = struct.unpack_from("<Q", dev.host.mem, ts1_off + 8)[0]
          self.assertGreater(t0, 0)
          self.assertGreater(t1, t0)
        finally: dev.close()

  def test_l1_program_cache_hit_and_eviction(self):
    from device import Device
    # > CODE_CACHE_END - CODE_CACHE_BASE of distinct ~8 KiB kernels forces a full L1 program cache wrap + eviction.
    progs = []
    for k in range(18):
      val = 0x1000 + k
      code = assemble([isa.addi()] * 2000 + li(T1, 0x20000) + li(T2, val) + [isa.sw(rs1=T1, rs2=T2, imm=0)])
      progs.append(({"brisc": code}, val))
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          # Run all kernels (forces eviction), then replay kernel 0 (reload after eviction) and again (hit).
          for images, expected in [*progs, progs[0], progs[0]]:
            dev.run(images, cores=[dev.workers[0]])
            dev.synchronize()
            self.assertEqual(struct.unpack("<I", dev.read_l1(dev.workers[0], 0x20000, 4))[0], expected)
        finally: dev.close()

  def test_kernel_abi_all_roles(self):
    from device import Device
    source = Path(__file__).parent / "kernels/abi.c"
    images = {role: fw.compile_kernel([source], role) for role in fw.ROLES}
    args = struct.pack("<5I", *(0x1000 + i for i in range(5)))
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          dev.run(images, args, data={0x20000: bytes(80)})
          dev.run(images, args)
          dev.synchronize()
          ids = set()
          for core in dev.workers:
            out = [struct.unpack_from("<3I", dev.read_l1(core, 0x20000, 80), 16 * r) for r in range(5)]
            self.assertEqual({o[0] for o in out}, {out[0][0]}, core)
            ids.add(out[0][0])
            self.assertEqual([o[1:] for o in out], [(0x1000 + r, 2) for r in range(5)], core)
          self.assertEqual(ids, set(range(len(dev.workers))))
        finally: dev.close()

  def test_back_to_back_subsets_and_args(self):
    """Pipelined launches over changing core subsets exercise both dispatch slots; every core sums its args."""
    from device import Device
    code = assemble(li(T1, 0x20000) + [isa.lw(rd=T2, rs1=T1, imm=0), isa.lw(rd=8, rs1=10, imm=0),
                                       isa.add(rd=T2, rs1=T2, rs2=8), isa.sw(rs1=T1, rs2=T2, imm=0)])
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          dev.run({"brisc": code}, data={0x20000: bytes(4)})
          dev.synchronize()
          dev.run({"brisc": code}, struct.pack("<I", 0))  # reset baseline was written above
          subsets = [None, dev.workers[:1], dev.workers[1:2], dev.worker_grid(4, 10), [dev.workers[-1]], dev.worker_grid(12, 3)]
          expect = {c: 0 for c in dev.workers}
          for i in range(600):
            cores = subsets[i % len(subsets)]
            dev.run({"brisc": code}, struct.pack("<I", i + 1), cores=cores)
            for c in (dev.workers if cores is None else cores): expect[c] += i + 1
          dev.synchronize()
          for c in dev.workers: self.assertEqual(struct.unpack("<I", dev.read_l1(c, 0x20000, 4))[0], expect[c], c)
        finally: dev.close()


if __name__ == "__main__": unittest.main()
