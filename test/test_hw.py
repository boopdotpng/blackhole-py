"""Opt-in hardware tests for the device runtime and HCQ2 Command Processor: BH_HW=1 python3 -m pytest test/"""
import os
import struct
import time
import unittest
from pathlib import Path

import numpy as np

import fw
from hcq import ComputeQueue
from compiler import isa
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
      code = assemble([isa.addi()] * 2000 + li(T1, fw.CODE_CACHE_END) + li(T2, val) + [isa.sw(rs1=T1, rs2=T2, imm=0)])
      progs.append(({"brisc": code}, val))
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          # Run all kernels (forces eviction), then replay kernel 0 (reload after eviction) and again (hit).
          for images, expected in [*progs, progs[0], progs[0]]:
            dev.run(images, cores=[dev.workers[0]])
            dev.synchronize()
            self.assertEqual(struct.unpack("<I", dev.read_l1(dev.workers[0], dev.kernel_data_base, 4))[0], expected)
        finally: dev.close()

  def test_program_install_limits(self):
    from device import Device
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          limit = dev.kernel_data_base - fw.CODE_CACHE_BASE
          # Jump over the padding to the return stub, exercising a full-size code fill.
          size = limit - len(fw.RET_STUB)
          code = assemble([isa.jal(rd=0, imm=size)]) + bytes(size - 4)
          image = {"brisc": code}
          installed = dev.upload_program(image)
          self.assertEqual(installed[0] >> 62, 3)
          self.assertEqual(dev.upload_program(image), installed)
          marker = b"kernel workspace"
          dev.run(image, data={dev.kernel_data_base: marker})
          dev.synchronize()
          self.assertEqual(dev.read_l1(0, dev.kernel_data_base, len(marker)), marker)
          with self.assertRaises(MemoryError): dev.upload_program({"brisc": code + bytes(4)})
        finally: dev.close()

  def test_cross_queue_code_wrap(self):
    from device import Device, Signal
    from hcq import pack_phys_rect
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          commands, done = [], []
          for q, core in enumerate(dev.workers[:2]):
            cq = ComputeQueue()
            for tag in range(1, 13):
              addr = dev.kernel_data_base + 4 * tag
              # Distinct 8 KiB programs force repeated wraps. A wrong PC or stale
              # instruction line leaves a missing or incorrect marker on this worker.
              code = assemble(li(T1, addr) + li(T2, 100 * q + tag) + [isa.sw(rs1=T1, rs2=T2)]) + assemble([isa.addi()] * 2048)
              cq.exec(*dev.upload_program({"brisc": code}), [pack_phys_rect(core)], 1)
            done.append(Signal(dev.host, dev.alloc_host(64)))
            commands.append(cq.signal(done[-1].addr, 1).build(dev))
            dev.card.write(core, dev.kernel_data_base, bytes(52))
          for q, cmd in enumerate(commands): cmd.submit(signal_timeline=False, queue=q)
          for q, signal in enumerate(done):
            signal.wait(1)
            self.assertEqual(struct.unpack("<12I", dev.read_l1(q, dev.kernel_data_base + 4, 48)),
                             tuple(100 * q + tag for tag in range(1, 13)))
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

  def test_tensix_reset_between_launches(self):
    """Each TRISC launch starts from the boot Tensix state: Src banks math kept from earlier launches, a posted
    semaphore and a set Tensix GPR do not carry over (without the Src bank reset the third launch never returns)."""
    from device import Device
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

  def test_bank_local_dram_roundtrip(self):
    """Single-bank DRAM tensors (growing down from top of each bank) coexist with interleaved tensors."""
    from device import Device
    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          interleaved = np.arange(8192, dtype=np.float32)
          b_int = dev.array(interleaved)
          # Exercise every bank with > 3 * 16 KiB so port rotation across all 3 NoC endpoints runs.
          bank_bufs = []
          for b in range(dev.dram_banks):
            vals = (np.arange(16384, dtype=np.uint32) ^ (0xA5000000 + b * 0x10001))
            bank_bufs.append((b, vals, dev.array(vals, bank=b)))
          np.testing.assert_array_equal(b_int.numpy(), interleaved)
          for b, vals, buf in bank_bufs:
            np.testing.assert_array_equal(buf.numpy(), vals)
        finally: dev.close()

  def test_multi_queue_concurrent_and_chaining(self):
    """Disjoint sub-grids run concurrently on separate CP queues, chain via CP-local signals, and migrate cleanly."""
    from device import Device, Signal
    from hcq import pack_phys_rect

    # Kernel: spin args[0] iterations, then write args[1] to L1 0x20000.
    # a0 (x10) = dispatch slot; lw t1, 0(a0) = spin count; lw t2, 4(a0) = tag.
    spin_code = assemble([
      isa.lw(rd=T1, rs1=10, imm=0),
      isa.lw(rd=T2, rs1=10, imm=4),
      # loop: beq t1, x0, +12; addi t1, t1, -1; jal x0, -4
      isa.beq(rs1=T1, rs2=0, imm=12),
      isa.addi(rd=T1, rs1=T1, imm=-1),
      isa.jal(rd=0, imm=-8),
      *li(8, 0x20000),
      isa.sw(rs1=8, rs2=T2, imm=0),
    ])

    for card in _hw_cards():
      with self.subTest(card=card):
        dev = Device(card)
        try:
          prog_addr, prog_bytes, prog_key = dev.upload_program({"brisc": spin_code})
          # Partition into disjoint column groups (works on both 14-col and 12-col cards).
          cols = sorted({x for x, _ in dev.workers})
          by_col = {x: [c for c in dev.workers if c[0] == x] for x in cols}
          g0 = [c for x in cols[0:4] for c in by_col[x]]
          g1 = [c for x in cols[4:8] for c in by_col[x]]
          g2 = [c for x in cols[8:11] for c in by_col[x]]
          g3 = [c for x in cols[11:] for c in by_col[x]]

          # 1. Concurrency: Q0 runs a long spin while Q1/Q2/Q3 run short kernels and finish before Q0.
          dev.run({"brisc": spin_code}, struct.pack("<2I", 0, 0), data={0x20000: bytes(4)})
          dev.synchronize()

          q0_seq = dev.run({"brisc": spin_code}, struct.pack("<2I", 3_000_000, 0xAA00), cores=g0, queue=0)
          q1_seq = dev.run({"brisc": spin_code}, struct.pack("<2I", 10, 0xBB11), cores=g1, queue=1)
          q2_seq = dev.run({"brisc": spin_code}, struct.pack("<2I", 10, 0xCC22), cores=g2, queue=2)
          q3_seq = dev.run({"brisc": spin_code}, struct.pack("<2I", 10, 0xDD33), cores=g3, queue=3)

          dev.synchronize(queue=1)
          dev.synchronize(queue=2)
          dev.synchronize(queue=3)
          # Q0 must still be running (or at least Q1/Q2/Q3 didn't block behind Q0's 3M-iter spin).
          q0_done_early = dev.kernel_signals[0].value >= q0_seq
          dev.synchronize(queue=0)
          self.assertFalse(q0_done_early, "Q1/Q2/Q3 serialized behind Q0 instead of running concurrently")

          for group, expected in ((g0, 0xAA00), (g1, 0xBB11), (g2, 0xCC22), (g3, 0xDD33)):
            for c in group:
              self.assertEqual(struct.unpack("<I", dev.read_l1(c, 0x20000, 4))[0], expected, c)

          # 2. CP-local signal chaining (Q0 -> Q1 -> Q2) + worker migration to full grid on Q2!
          ts0_off, ts1_off, ts2_off, done_off = (dev.alloc_host(64, align=64) for _ in range(4))
          for off in (ts0_off, ts1_off, ts2_off, done_off): struct.pack_into("<2Q", dev.host.mem, off, 0, 0)
          done = Signal(dev.host, done_off)
          sig01, sig12 = dev.cp_signal_addr(0), dev.cp_signal_addr(1)

          def rects_for(cores):
            ws, tgts = dev._launch_layout(cores)
            return [pack_phys_rect(t) for t in tgts], len(ws)

          r0, n0 = rects_for(g0)
          r1, n1 = rects_for(g1)
          r_all, n_all = rects_for(None)

          # Submit Q2 first, then Q1, then Q0 to prove ordering is enforced strictly by CP-local signals!
          cq2 = ComputeQueue()
          a2 = cq2.alloc_args(struct.pack("<2I", 10, 0xCAFE))
          cq2.wait(sig12, 1).exec(prog_addr, prog_bytes, prog_key, r_all, n_all, a2).timestamp(dev.host.noc_addr + ts2_off).signal(done.addr, 1)
          cq2.build(dev).submit(signal_timeline=False, queue=2)

          cq1 = ComputeQueue()
          a1 = cq1.alloc_args(struct.pack("<2I", 5000, 0xBEEF))
          cq1.wait(sig01, 1).exec(prog_addr, prog_bytes, prog_key, r1, n1, a1).timestamp(dev.host.noc_addr + ts1_off).signal(sig12, 1)
          cq1.build(dev).submit(signal_timeline=False, queue=1)

          cq0 = ComputeQueue()
          a0 = cq0.alloc_args(struct.pack("<2I", 5000, 0xFEED))
          cq0.exec(prog_addr, prog_bytes, prog_key, r0, n0, a0).timestamp(dev.host.noc_addr + ts0_off).signal(sig01, 1)
          cq0.build(dev).submit(signal_timeline=False, queue=0)

          done.wait(1, timeout=5.0)
          t0 = struct.unpack_from("<Q", dev.host.mem, ts0_off + 8)[0]
          t1 = struct.unpack_from("<Q", dev.host.mem, ts1_off + 8)[0]
          t2 = struct.unpack_from("<Q", dev.host.mem, ts2_off + 8)[0]
          self.assertLess(0, t0)
          self.assertLess(t0, t1)
          self.assertLess(t1, t2)
          for c in dev.workers:
            self.assertEqual(struct.unpack("<I", dev.read_l1(c, 0x20000, 4))[0], 0xCAFE, c)
        finally: dev.close()


if __name__ == "__main__": unittest.main()
