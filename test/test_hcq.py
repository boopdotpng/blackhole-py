"""CPU tests for firmware builds, program packing, single-queue HCQ2, Graph Var/BufVar patching, and profiling."""
import struct
import unittest

import tinybh as bh
from tinybh import BufVar, ComputeQueue, DRAM, U32, Variable, dtypes, fw, pack_phys_rect
from tinybh.device import DRAM_BANK_SIZE, Device, dram, dram_bank
from tinybh.hcq import Graph, ProfileEvent, format_profile_summary


class _FakeHost:
  def __init__(self, size=1 << 20, noc_addr=0x40000000):
    self.mem = bytearray(size)
    self.noc_addr = noc_addr


class _FakeSignal:
  def __init__(self, host: _FakeHost, offset: int):
    self.mem, self.offset, self.addr = host.mem, offset, host.noc_addr + offset
  @property
  def value(self) -> int: return struct.unpack_from("<Q", self.mem, self.offset)[0]
  def wait(self, value: int, timeout: float = 10.0):
    struct.pack_into("<Q", self.mem, self.offset, max(self.value, value))


class _FakeBuffer:
  def __init__(self, device, addr: int, dtype=dtypes.fp32, host: bool = False):
    self.device, self.addr, self.dtype, self.host = device, addr, dtype, host


class _FakeDevice(Device):
  def __init__(self):
    self.host = _FakeHost()  # type: ignore[assignment]
    self.heap = 64
    self.cols = 14
    self.dram_banks = 8
    self.workers = [(1, 2), (1, 3), (1, 4), (1, 5)]
    self.worker_rects = (((1, 2), (1, 5)),)  # type: ignore[assignment]
    self.kernel_signal = _FakeSignal(self.host, 16)  # type: ignore[assignment]
    self.kernel_sequence = 0
    self.submitted: list[tuple[int, int]] = []
    self._capture = None
    self._profiler = None
    self._compiled_cache = {}
    self._launch_layouts = {}
    self._next_prog = 0x80000000

  @property
  def aiclk_mhz(self) -> float: return 1000.0

  def alloc_host(self, size, align=64):
    off = (self.heap + align - 1) & ~(align - 1)
    self.heap = off + size
    return off

  def upload_program(self, images, *, ctrl_bytes=0):
    blob, key = fw.pack_kernel(images, ctrl_bytes=ctrl_bytes)
    addr = self._next_prog
    self._next_prog += 0x1000
    return addr, len(blob), key

  def _launch_layout(self, cores):
    ws = self.workers if cores is None else list(cores)
    return ws, [ws[0]] if len(ws) == 1 else [(ws[0], ws[-1])]

  def submit_cp(self, cmdbuf_addr, cmdbuf_bytes, timeout=10.0):
    self.submitted.append((cmdbuf_addr, cmdbuf_bytes))
    return len(self.submitted)

  def graph(self, *, profile=False):
    return Graph(self, profile=profile)


class TestHCQ2CPU(unittest.TestCase):
  def test_firmware_builds_and_pack_kernel(self):
    for cols, banks in ((14, 8), (12, 7)):
      self.assertLessEqual(len(fw.cp_image(banks)), fw.CP_BRISC_SIZE)
      self.assertLessEqual(fw.WORKER_FW_BASE + len(fw.worker_image(cols, banks)), fw.WORKER_FW_END)
      for img, limit in zip(fw.dma_images(banks), (fw.DMA_BRISC_SIZE, fw.DMA_NCRISC_SIZE)):
        self.assertLessEqual(len(img), limit)
    blob, key = fw.pack_kernel({"brisc": b"\x13\x00\x00\x00", "trisc1": b"\x13\x00\x00\x00"}, ctrl_bytes=192)
    self.assertEqual(len(blob) % 64, 0)
    self.assertNotEqual(key, 0)
    offs = struct.unpack_from("<6I", blob, 0)
    self.assertEqual(offs[0], fw.PROG_HDR_BYTES)
    self.assertEqual(offs[1:3], (0, 0))
    self.assertGreater(offs[3], offs[0])
    self.assertEqual(offs[4], 0)
    self.assertEqual(offs[5], 192)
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
    exec_w = struct.unpack_from("<16I", dev.host.mem, cb.cmd_off + 2 * 64)
    self.assertEqual(exec_w[0], fw.PKT_EXEC)
    self.assertEqual(exec_w[6] | (exec_w[7] << 32), cb.args_addr)
    self.assertEqual(exec_w[8], 71)
    self.assertEqual(exec_w[9], (128 << 8) | 2)
    self.assertEqual(exec_w[10:12], (r0, r1))
    sig_w = struct.unpack_from("<16I", dev.host.mem, cb.cmd_off + 4 * 64)
    self.assertEqual(sig_w[0], fw.PKT_SIGNAL)
    self.assertEqual(sig_w[4] | (sig_w[5] << 32), 1)

  def test_graph_symbolic_var_and_bufvar_patching_with_profile(self):
    dev = _FakeDevice()

    def copy_step(src: DRAM, dst: DRAM, off_bytes: U32):
      buf = bh.l1(4096)
      bh.dma_read(buf, src, 4096, ext_off=off_bytes)
      bh.dma_write(dst, buf, 4096, ext_off=off_bytes)

    k = dev.compile(copy_step, grid=(1,))
    src_b = _FakeBuffer(dev, 0x8000000000001000, dtypes.fp32)
    dst_v = BufVar("dst", dtypes.fp32)
    pos = Variable("pos", 0, 1024)

    with dev.graph(profile=True) as g:
      k(src=src_b, dst=dst_v, off_bytes=pos * 4096)
      k(src=src_b, dst=dst_v + 0x10000, off_bytes=(pos + 1) * 4096)

    self.assertEqual(set(g.vars.keys()), {"dst", "pos"})
    # 2 launches with profile=True -> PROFILE_SET, EXEC0, EXEC1, SIGNAL = 4 packets (zero drain barriers!)
    assert g.cb is not None
    self.assertEqual(g.cb.cmd_bytes, 4 * 64)

    slot0 = _FakeBuffer(dev, 0x8000000000200000, dtypes.fp32)
    slot1 = _FakeBuffer(dev, 0x8000000000400000, dtypes.fp32)
    g(dst=slot0, pos=3)
    self.assertEqual(struct.unpack_from("<3Q", dev.host.mem, g.cb.args_off),
                     (src_b.addr, slot0.addr, 3 * 4096))
    self.assertEqual(struct.unpack_from("<3Q", dev.host.mem, g.cb.args_off + 128),
                     (src_b.addr, slot0.addr + 0x10000, 4 * 4096))

    # Replay with new slot + pos (in-place patching, zero rebuild)
    g(dst=slot1, pos=10)
    self.assertEqual(struct.unpack_from("<3Q", dev.host.mem, g.cb.args_off),
                     (src_b.addr, slot1.addr, 10 * 4096))
    self.assertEqual(struct.unpack_from("<3Q", dev.host.mem, g.cb.args_off + 128),
                     (src_b.addr, slot1.addr + 0x10000, 11 * 4096))

    # Bounds check on Variable
    with self.assertRaises(ValueError):
      g(dst=slot1, pos=2000)

    # Simulate CP timestamp writes and verify summary formatting
    assert g._ts_off is not None
    for i, ticks in enumerate((1000, 3500, 9500)):
      struct.pack_into("<Q", dev.host.mem, g._ts_off + i * 16 + 8, ticks)
    evs = g.timings()
    self.assertEqual([e.us for e in evs], [2.5, 6.0])
    self.assertIn("copy_step", format_profile_summary(evs))
    self.assertIsInstance(evs[0], ProfileEvent)

  def test_dram_bank_allocator(self):
    alloc = Device.__new__(Device)
    alloc.dram_banks = 8
    alloc.dram_top = 0
    alloc.dram_limit = 8 * DRAM_BANK_SIZE
    alloc.bank_top = [DRAM_BANK_SIZE] * 8

    a_int = alloc.alloc_dram(8 * (1 << 20))
    self.assertEqual(a_int, dram(0, banks=8))
    self.assertEqual(alloc.dram_top // 8, 1 << 20)

    a_b3 = alloc.alloc_dram(1 << 20, bank=3)
    self.assertEqual(a_b3, dram_bank(3, DRAM_BANK_SIZE - (1 << 20), banks=8))
    with self.assertRaises(MemoryError):
      alloc.alloc_dram(DRAM_BANK_SIZE - (2 << 20) + 64, bank=3)
    alloc.alloc_dram(DRAM_BANK_SIZE - (2 << 20), bank=3)
    self.assertEqual(alloc.bank_top[3], alloc.dram_top // 8)
    with self.assertRaises(MemoryError):
      alloc.alloc_dram(4096)
    a_b0 = alloc.alloc_dram(1 << 20, bank=0)
    self.assertEqual(a_b0, dram_bank(0, DRAM_BANK_SIZE - (1 << 20), banks=8))


if __name__ == "__main__": unittest.main()
