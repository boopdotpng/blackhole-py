"""CPU tests for firmware builds, program packing, and the HCQ2 command queue encoding."""
import struct
import unittest

import fw
from hcq import ComputeQueue, pack_phys_rect
from test.rv import li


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
    cp = fw.cp_image(8)
    worker, pcs = fw.worker_images(8)
    self.assertLessEqual(len(cp), fw.CP_BRISC_SIZE)
    self.assertLessEqual(fw.WORKER_FW_BASE + len(worker), fw.WORKER_FW_END)
    self.assertEqual(pcs["brisc"], fw.WORKER_FW_BASE)
    blob, key = fw.pack_kernel({"brisc": b"\x13\x00\x00\x00", "trisc1": b"\x13\x00\x00\x00"}, cb_mask=0x3)
    self.assertEqual(len(blob) % 64, 0)
    self.assertNotEqual(key, 0)
    offs = struct.unpack_from("<6I", blob, 0)
    self.assertEqual(offs[0], fw.PROG_HDR_BYTES)
    self.assertEqual(offs[1], 0)
    self.assertEqual(offs[2], 0)
    self.assertGreater(offs[3], offs[0])
    self.assertEqual(offs[4], 0)
    self.assertEqual(offs[5], 0x3)
    self.assertEqual(blob[offs[0] + 4:offs[0] + 12], fw.RET_STUB)
    self.assertEqual(blob[offs[3] + 4:offs[3] + 12], fw.RET_STUB)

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

  def test_li(self):
    for value in (0, 1, -1, 0x7FF, 0x800, 0xFFF, 0x1000, 0x12345678, 0x80000000, 0xFFFFF800, 0x20000):
      regs = {0: 0}
      for w in li(5, value):
        op, rd, rs1 = w & 0x7F, (w >> 7) & 31, (w >> 15) & 31
        if op == 0x37: regs[rd] = w & 0xFFFFF000
        else: regs[rd] = (regs[rs1] + ((w >> 20) - ((w >> 20 & 0x800) << 1))) & 0xFFFFFFFF
      self.assertEqual(regs[5], value & 0xFFFFFFFF, hex(value))


if __name__ == "__main__": unittest.main()
