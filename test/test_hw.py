"""Opt-in hardware tests for the device runtime and single-queue HCQ2 CP: BH_HW=1 python3 -m pytest test/"""
import os
import struct
import time
import unittest
from pathlib import Path

import numpy as np

from tinybh import ComputeQueue, Device, Signal, dtypes, fw, pack_phys_rect
from tinybh.compiler import isa
from test.rv import T1, T2, assemble, li


def _hw_cards():
  if (dev := os.environ.get("BH_DEVICE")) is not None: return (int(dev),)
  return (0, 1)


@unittest.skipUnless(os.environ.get("BH_HW") == "1", "set BH_HW=1 to run on hardware")
class TestHardware(unittest.TestCase):
  def test_buffer_roundtrip(self):
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          values = np.arange(2051, dtype=np.float32)
          np.testing.assert_array_equal(dev.array(values).numpy(), values)
          np.testing.assert_array_equal(dev.array(values, dtypes.bf16).numpy(),
                                        ((values.view(np.uint32).astype(np.uint64) + 0x7FFF +
                                          ((values.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16))
        finally: dev.close()

  def test_wait_signal_timestamp_packets(self):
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

  def test_copy_queue_overlaps_and_orders_against_compute(self):
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          gate_off = dev.alloc_host(64, align=64)
          struct.pack_into("<Q", dev.host.mem, gate_off, 0)
          n = 3 << 20
          data = np.random.default_rng(card).integers(0, 255, n, dtype=np.uint8)
          a, b = dev.array(data), dev.empty(n, dtypes.u8)
          pm = dev.pinned(n + 4096)
          # park the CP on a host gate: copies must still run, and one ordered after the parked work must not
          q = ComputeQueue()
          q.wait(dev.host.noc_addr + gate_off, 1)
          q.signal(dev.kernel_signal.addr, 0)  # submit() patches in the next compute timeline value
          q.build(dev).submit()
          blocked = dev.last_event()
          free = dev.copy(pm, a, n)
          free.wait(timeout=5.0)
          np.testing.assert_array_equal(pm.numpy(count=n), data)
          held = dev.copy(b, pm, n, after=blocked)
          time.sleep(0.02)
          self.assertFalse(held.done)
          struct.pack_into("<Q", dev.host.mem, gate_off, 1)
          held.wait(timeout=5.0)
          np.testing.assert_array_equal(b.numpy(), data)
          # and the CP waits for a copy: re-gate the copy queue behind the host, queue CP work behind the copy
          struct.pack_into("<Q", dev.host.mem, gate_off, 0)
          gated = dev.dma.run(dev.dma.wait_packet(dev.host.noc_addr + gate_off, 2))
          late = dev.copies([(b, 64, pm, 4096, 4096), (pm, n, a, 0, 4096)])  # unaligned-free, two copies in one buffer
          cp = dev.wait_for(late)
          time.sleep(0.02)
          self.assertFalse(cp.done)
          self.assertLess(dev.dma.signal.value, gated)
          struct.pack_into("<Q", dev.host.mem, gate_off, 2)
          cp.wait(timeout=5.0)
          self.assertTrue(late.done)
          np.testing.assert_array_equal(pm.numpy(offset=n, count=4096), data[:4096])
          # byte-granular ends go through L1
          dev.copy(b, a, 1000, dst_off=3, src_off=77).wait()
          np.testing.assert_array_equal(b.numpy()[3:1003], data[77:1077])
        finally: dev.close()

  def test_alternating_worker_code_slots(self):
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          workers = dev.workers[:2]
          count = 18
          q = ComputeQueue()
          for i in range(count):
            code = li(T1, dev.kernel_data_base) + li(T2, i + 1) + [isa.sw(rs1=T1, rs2=T2, imm=i * 4)]
            prog = dev.upload_program({"brisc": assemble([isa.addi()] * 2000 + code)})
            targets = workers[:1] if i % 3 == 1 else workers
            q.exec(*prog, [pack_phys_rect(c) for c in targets], len(targets))
          q.signal(dev.kernel_signal.addr, 0)
          sequence = q.build(dev).submit()
          dev.kernel_signal.wait(sequence)
          for n, core in enumerate(workers):
            actual = struct.unpack(f"<{count}I", dev.read_l1(core, dev.kernel_data_base, count * 4))
            for i, value in enumerate(actual):
              if n == 0 or i % 3 != 1: self.assertEqual(value, i + 1)
        finally: dev.close()

  def test_code_cache_hit_before_bank_eviction(self):
    for card in _hw_cards():
      dev = Device(card)
      try:
        base = dev.kernel_data_base
        rect = [pack_phys_rect(dev.workers[0])]
        dev.card.write(dev.workers[0], base, bytes(12))
        programs = []
        for i in range(3):
          # Each body occupies over half a bank. The delayed write at its tail catches
          # a refill that overwrites the preceding launch after a hit in the other bank.
          code = li(T2, 20000) + [isa.addi(rd=T2, rs1=T2, imm=-1), isa.bne(rs1=T2, rs2=0, imm=-4)]
          code += [isa.addi()] * 10000 + li(T1, base + i * 4)
          code += [isa.lw(rd=T2, rs1=T1), isa.addi(rd=T2, rs1=T2, imm=1), isa.sw(rs1=T1, rs2=T2)]
          programs.append(dev.upload_program({"brisc": assemble(code)}))
        q = ComputeQueue()
        for i in (0, 1, 0, 2, 1): q.exec(*programs[i], rect, 1)
        q.signal(dev.kernel_signal.addr, 0)
        dev.kernel_signal.wait(q.build(dev).submit())
        self.assertEqual(struct.unpack("<3I", dev.read_l1(0, base, 12)), (2, 2, 1))
      finally: dev.close()

  def test_program_install_limits(self):
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          limit = fw.CODE_SLOT_BYTES
          size = limit - len(fw.RET_STUB)
          code = assemble([isa.jal(rd=0, imm=size)]) + bytes(size - 4)
          image = {"brisc": code}
          installed = dev.upload_program(image)
          self.assertEqual(installed[0] >> 62, 2)
          self.assertEqual(dev.upload_program(image), installed)
          marker = b"kernel workspace"
          dev.run(image, data={dev.kernel_data_base: marker})
          dev.synchronize()
          self.assertEqual(dev.read_l1(0, dev.kernel_data_base, len(marker)), marker)
          with self.assertRaises(MemoryError): dev.upload_program({"brisc": code + bytes(4)})
        finally: dev.close()

  def test_kernel_abi_all_roles(self):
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

  def test_tensix_reset_between_launches(self):
    source = Path(__file__).parent / "kernels/tensix_reset.c"
    images = {role: fw.compile_kernel([source], role) for role in ("trisc0", "trisc1")}
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          dev.run(images, struct.pack("<I", 0), data={0x20000: struct.pack("<2I", 0xFFFF, 0xFFFF)})
          for _ in range(3): dev.run(images, struct.pack("<I", 0))
          dev.run(images, struct.pack("<I", 1))
          dev.synchronize(timeout=5)
          for core in dev.workers:
            self.assertEqual(struct.unpack("<2I", dev.read_l1(core, 0x20000, 8)), (0, 0), core)
        finally: dev.close()

  def test_back_to_back_subsets_and_args(self):
    code = assemble(li(T1, 0x20000) + [isa.lw(rd=T2, rs1=T1, imm=0), isa.lw(rd=8, rs1=10, imm=0),
                                       isa.add(rd=T2, rs1=T2, rs2=8), isa.sw(rs1=T1, rs2=T2, imm=0)])
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          dev.run({"brisc": code}, data={0x20000: bytes(4)})
          dev.synchronize()
          dev.run({"brisc": code}, struct.pack("<I", 0))
          subsets = [None, dev.workers[:1], dev.workers[1:2], dev.worker_grid(4, 10), [dev.workers[-1]], dev.worker_grid(12, 3)]
          expect = {c: 0 for c in dev.workers}
          for i in range(600):
            cores = subsets[i % len(subsets)]
            dev.run({"brisc": code}, struct.pack("<I", i + 1), cores=cores)
            for c in (dev.workers if cores is None else cores): expect[c] += i + 1
          dev.synchronize()
          for c in dev.workers: self.assertEqual(struct.unpack("<I", dev.read_l1(c, 0x20000, 4))[0], expect[c], c)
        finally: dev.close()

  def test_bank_local_dram_roundtrip(self):
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          interleaved = np.arange(8192, dtype=np.float32)
          b_int = dev.array(interleaved)
          bank_bufs = []
          for b in range(dev.dram_banks):
            vals = (np.arange(16384, dtype=np.uint32) ^ (0xA5000000 + b * 0x10001))
            bank_bufs.append((b, vals, dev.array(vals, bank=b)))
          np.testing.assert_array_equal(b_int.numpy(), interleaved)
          for b, vals, buf in bank_bufs:
            np.testing.assert_array_equal(buf.numpy(), vals)
        finally: dev.close()


if __name__ == "__main__": unittest.main()
