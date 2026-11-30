"""CPU tests for firmware builds, program packing, and the HCQ2 command queue encoding."""
import struct
import unittest

import fw
from hcq import ComputeQueue, pack_phys_rect


class _FakeHost:
  def __init__(self, size=1 << 20, noc_addr=0x40000000):
    self.mem = bytearray(size)
    self.noc_addr = noc_addr


class _FakeDevice:
  def __init__(self):
    self.host = _FakeHost()
    self.heap = 64
    self.kernel_sequence = 0
    self.submitted = []

  def alloc_host(self, size, align=64):
    off = (self.heap + align - 1) & ~(align - 1)
    self.heap = off + size
    return off

  def submit_cp(self, addr, nbytes):
    self.submitted.append((addr, nbytes))


class TestHCQ2CPU(unittest.TestCase):
  def test_firmware_builds_and_pack_kernel(self):
    for cols, banks in ((14, 8), (12, 7)):
      self.assertLessEqual(len(fw.cp_image(banks)), fw.CP_BRISC_SIZE)
      self.assertLessEqual(fw.WORKER_FW_BASE + len(fw.worker_image(cols, banks)), fw.WORKER_FW_END)
      for img, limit in zip(fw.dma_images(banks), (fw.DMA_BRISC_SIZE, fw.DMA_NCRISC_SIZE)):
        self.assertLessEqual(len(img), limit)
    blob, key = fw.pack_kernel({"brisc": b"\x13\x00\x00\x00", "trisc1": b"\x13\x00\x00\x00"})
    self.assertEqual(len(blob) % 64, 0)
    self.assertNotEqual(key, 0)
    offs = struct.unpack_from("<5I", blob, 0)
    self.assertEqual(offs[0], fw.PROG_HDR_BYTES)
    self.assertEqual(offs[1:3], (0, 0))
    self.assertGreater(offs[3], offs[0])
    self.assertEqual(offs[4], 0)
    self.assertEqual(blob[offs[0] + 4:offs[0] + 4 + len(fw.RET_STUB)], fw.RET_STUB)
    self.assertEqual(blob[offs[3] + 4:offs[3] + 4 + len(fw.RET_STUB)], fw.RET_STUB)

  def test_compute_queue_encoding_and_patching(self):
    dev = _FakeDevice()
    q = ComputeQueue()
    args_rel = q.alloc_args(struct.pack("<2Q", 0x1111, 0x2222))
    r0 = pack_phys_rect(((1, 2), (7, 11)))
    r1 = pack_phys_rect((10, 3))
    q.wait(0x50000000, 7)
    q.timestamp(0x50000010)
    q.exec(0x80001000, 512, 0xCAFEBABE, [r0, r1], 71, args_rel)
    q.exec_barrier()
    q.signal(0x50000020, 0)
    cb = q.build(dev)
    self.assertEqual(cb.cmd_bytes, 5 * 64)
    self.assertEqual(cb.args_bytes, 128)
    cb.patch_arg_u64(0, 0xAAAABBBBCCCCDDDD)
    cb.patch_arg_u32(8, 42)
    self.assertEqual(struct.unpack_from("<2Q", dev.host.mem, cb.args_off), (0xAAAABBBBCCCCDDDD, 42))
    seq = cb.submit()
    self.assertEqual(seq, 1)
    self.assertEqual(dev.submitted, [(cb.cmd_addr, 5 * 64)])
    # PKT_EXEC args_addr is link-patched and PKT_SIGNAL value is runtime-patched.
    exec_w = struct.unpack_from("<16I", dev.host.mem, cb.cmd_off + 2 * 64)
    self.assertEqual(exec_w[0], fw.PKT_EXEC)
    self.assertEqual(exec_w[6] | (exec_w[7] << 32), cb.args_addr)
    self.assertEqual(exec_w[8], 71)
    self.assertEqual(exec_w[9], (128 << 8) | 2)
    self.assertEqual(exec_w[10:12], (r0, r1))
    sig_w = struct.unpack_from("<16I", dev.host.mem, cb.cmd_off + 4 * 64)
    self.assertEqual(sig_w[0], fw.PKT_SIGNAL)
    self.assertEqual(sig_w[4] | (sig_w[5] << 32), 1)

  def test_multi_queue_encoding_and_dram_bank_allocator(self):
    from device import DRAM_BANK_SIZE, Device, dram, dram_bank
    # Multi-queue submission + all-queues barrier flag
    class _MultiFake(_FakeDevice):
      def __init__(self):
        super().__init__()
        self.kernel_sequences = [0] * fw.CP_QUEUES
      def submit_cp(self, addr, nbytes, *, queue=0):
        self.submitted.append((queue, addr, nbytes))

    dev = _MultiFake()
    q = ComputeQueue().exec_barrier(all_queues=True).signal(fw.CP_SIGNALS, 1)
    cb = q.build(dev)
    bar_w = struct.unpack_from("<16I", dev.host.mem, cb.cmd_off)
    self.assertEqual(bar_w[:2], (fw.PKT_EXEC_BARRIER, 1))
    cb.submit(signal_timeline=False, queue=2)
    self.assertEqual(dev.submitted, [(2, cb.cmd_addr, 2 * 64)])

    # Interleaved (grows up) + bank-local (grows down) meet in the middle -> MemoryError
    alloc = Device.__new__(Device)
    alloc.dram_banks = 8
    alloc.dram_top = 0
    alloc.dram_limit = 8 * DRAM_BANK_SIZE
    alloc.bank_top = [DRAM_BANK_SIZE] * 8

    a_int = alloc.alloc_dram(8 * (1 << 20))  # 1 MiB per bank from bottom
    self.assertEqual(a_int, dram(0, banks=8))
    self.assertEqual(alloc.dram_top // 8, 1 << 20)

    a_b3 = alloc.alloc_dram(1 << 20, bank=3)  # 1 MiB from top of bank 3
    self.assertEqual(a_b3, dram_bank(3, DRAM_BANK_SIZE - (1 << 20), banks=8))
    # Bank 3 has DRAM_BANK_SIZE - 2 MiB left; allocating 1 byte more than that must raise
    with self.assertRaises(MemoryError):
      alloc.alloc_dram(DRAM_BANK_SIZE - (2 << 20) + 64, bank=3)
    # Allocate nearly all of bank 3 down to interleaved top
    alloc.alloc_dram(DRAM_BANK_SIZE - (2 << 20), bank=3)
    self.assertEqual(alloc.bank_top[3], alloc.dram_top // 8)
    # Now any further interleaved allocation must collide with bank 3 and raise
    with self.assertRaises(MemoryError):
      alloc.alloc_dram(4096)
    # Other banks (e.g. bank 0) still have full space available
    a_b0 = alloc.alloc_dram(1 << 20, bank=0)
    self.assertEqual(a_b0, dram_bank(0, DRAM_BANK_SIZE - (1 << 20), banks=8))


if __name__ == "__main__": unittest.main()
