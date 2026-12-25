"""Boot fresh queue firmware per test. Run on idle cards through make -C fw test-hw."""
import random, struct, unittest
from tinybh.autogen.rv32 import enc_i, enc_s, fence, jalr
from tinybh.kernel import RV32Builder, assemble_rv32
from tinybh.runtime import Card, Cluster, CommandGraph, Program, abi
from tinybh.runtime.card import until
from tinybh.runtime.sys import visible_cards

RET = struct.pack("<I", jalr(0, 1))

def store_arg(nbytes, active):
  # BRISC copies the last argument word to the L1 address in the first word.
  code = struct.pack("<5I", enc_i(3, 2, 11, 10, 0), enc_i(3, 2, 12, 10, nbytes - 4),
                     enc_s(2, 11, 12), fence(), jalr(0, 1))
  return Program.pack((code, RET, RET, RET, RET), active=active, flags=abi.PROG_DMA_ONLY,
                      scratch=(abi.DATA_BASE + 64,) * active)

class Hardware(unittest.TestCase):
  def setUp(self):
    self.card = Card(0, timeout_ms=5000)
    self.addCleanup(self.card.close)

  def test_dispatch(self):
    c = self.card
    for rect in c.rects:
      c.write32(rect, abi.DATA_BASE, 0)
      c.write32(rect, abi.DATA_BASE + 4, 0)
    g = CommandGraph()
    # Initial WAIT + 254 single-packet launches put EXEC at byte 16320.
    noop = Program.pack((RET,) * 5, active=1)
    for _ in range(254): g.exec(c, noop)
    for i, n in enumerate((abi.INLINE_BYTES, abi.ARG_BYTES)):
      args = struct.pack("<I", abi.DATA_BASE + 4*i).ljust(n-4, b"\0") + struct.pack("<I", 111+i)
      g.exec(c, store_arg(n, len(c.workers)), args)
    cg = g.compile()
    cg.run(wait=True)
    for worker in c.workers:
      for i in range(2): self.assertEqual(c.read32(worker, abi.DATA_BASE + 4*i), 111+i)
    self.assertEqual(c.read32(c.cp, abi.CP_PROG_COUNT), 3)

  def test_ring_and_code_slots(self):
    c = self.card
    g = CommandGraph()
    for active in (1, len(c.workers)):
      g.exec(c, Program.pack((RET,) * 5, active=active))
    cg = g.compile()
    for _ in range(2 * abi.RING_DEPTH + 1): cg.run(wait=True)
    self.assertEqual(c.read32(c.cp, abi.CP_CODE_GEN), 2)
    self.assertEqual(c.read32(c.cp, abi.CP_PROG_COUNT), 2)
    until("CP ring retirement", lambda: c.compute.ptrs[1] == c.compute.put, 1)

  def test_program_eviction(self):
    c = self.card
    g = CommandGraph()
    for i in range(257):
      code = RET + struct.pack("<I", i)
      g.exec(c, Program.pack((code, RET, RET, RET, RET), active=1, flags=abi.PROG_DMA_ONLY))
    cg = g.compile()
    for i in (1, 2):
      cg.run(wait=True)
      self.assertEqual(c.read32(c.cp, abi.CP_PROG_COUNT), i * 257)

  def test_dma(self):
    c = self.card
    for size, offset in ((1, 3), (4097, 9), (131073, 4), (64, 0), (131008, 0), (131009, 0), (2**20 + 65, 0)):
      source = random.Random(size).randbytes(size)
      src, dst = c.alloc_host(size), c.alloc_host(size + 2)
      buf = c.alloc_dram(size + offset).view(offset, size)
      src.host[:] = source[:size]
      dst.host[:] = b"~" * (size + 2)
      g = CommandGraph()
      g.copy(buf, src)
      g.copy(dst.view(1, size), buf)
      g.compile().run(wait=True)
      self.assertEqual(bytes(dst.host.mv), b"~" + source[:size] + b"~")
      if not offset:
        # Exercise the aligned DRAM producer/consumer pipeline as well.
        dst.host[:size] = bytes(size)
        g = CommandGraph()
        g.copy(dst, buf)
        g.compile().run(wait=True)
        self.assertEqual(bytes(dst.host.mv[:size]), source[:size])

  def test_atomic(self):
    c, base = self.card, abi.DATA_BASE
    for niu in (0, 1):
      for target in (0, 1):
        with self.subTest(niu=niu, target=target):
          coord = c.grid.core_noc(target) | (niu << 24)
          peer, local = c.workers[target], c.workers[0]
          for off in range(0, 16, 4):
            c.write32(peer, base + off, 10 + off)
            c.write32(local, base + 16 + off, 0)
          b = RV32Builder()
          for off in range(0, 16, 4):
            b.fw.atomic(base + off, coord, 5, response=base + 16)
          # Issue another posted +1 after changing lane, delta and response mode.
          b.fw.atomic(base, coord)
          b.fw.atomic(base + 4, coord, 7)
          b.fw.atomic(base, coord)
          code = assemble_rv32(b.insts)[0]
          roles = (RET, code) if niu else (code, RET)
          prog = Program.pack((*roles, RET, RET, RET), active=1, flags=abi.PROG_DMA_ONLY, scratch=(base + 32,))
          g = CommandGraph()
          g.exec(c, prog)
          g.compile().run(wait=True)
          for off, extra in zip(range(0, 16, 4), (2, 7, 0, 0)):
            self.assertEqual(c.read32(local, base + 16 + off), 10 + off)
            self.assertEqual(c.read32(peer, base + off), 15 + off + extra)

  def test_send(self):
    c, base = self.card, abi.DATA_BASE
    c.write32(c.workers[0], base, 0x12345678)
    c.write32(c.workers[1], base, 0)
    c.write32(c.workers[1], base + 16, 0)
    b = RV32Builder()
    b.fw.send(c.grid.core_noc(1), base, base, 16, flag=base + 16, value=42)
    prog = Program.pack((RET, assemble_rv32(b.insts)[0], RET, RET, RET), active=1,
                        flags=abi.PROG_DMA_ONLY, scratch=(base + 32,))
    g = CommandGraph()
    g.exec(c, prog)
    g.compile().run(wait=True)
    self.assertEqual(c.read32(c.workers[1], base), 0x12345678)
    self.assertEqual(c.read32(c.workers[1], base + 16), 42)

  def test_exchange(self):
    if len(visible_cards()) < 2: self.skipTest("requires two cards")
    a, b = self.card, Card(1, timeout_ms=5000)
    self.addCleanup(b.close)
    cluster = Cluster([a, b])
    self.addCleanup(cluster.close)
    if not cluster.links.get((a, b)): self.skipTest("requires trained Ethernet links")
    workers, base = 2 * len(cluster.links[a, b]), abi.DATA_BASE
    br = RV32Builder()
    br.fw.exchange(base, base + 64, 64, workers, abi.KERNEL_CTRL)
    prog = Program.pack((assemble_rv32(br.insts)[0], RET, RET, RET, RET), active=workers, ctrl=32,
                        flags=abi.PROG_DMA_ONLY | abi.PROG_EXCHANGE, exchange=(64, 1), scratch=(base + 128,) * workers)
    g = CommandGraph(cluster)
    for i, c in enumerate((a, b)):
      for j, worker in enumerate(c.workers[:workers]):
        c.write32(worker, base, 100 * (i + 1) + j)
        c.write32(worker, base + 64, 0)
      g.exec(c, prog)
    g.compile().run(wait=True)
    for i, c in enumerate((a, b)):
      for j, worker in enumerate(c.workers[:workers]):
        self.assertEqual(c.read32(worker, base + 64), 100 * (2 - i) + j)

  def test_transport(self):
    if len(visible_cards()) < 2: self.skipTest("requires two cards")
    a, b = self.card, Card(1, timeout_ms=5000)
    self.addCleanup(b.close)
    cluster = Cluster([a, b])
    self.addCleanup(cluster.close)
    n = 2**20 + 64
    src, dst = a.alloc_dram(n), b.alloc_dram(n)
    for i, via in enumerate(["pcie"] + (["eth"] if cluster.links.get((a, b)) else [])):
      payload = random.Random(i).randbytes(n)
      a.copy_host(True, src.addr, payload)
      g = CommandGraph(cluster)
      g.copy(dst, src, via=via)
      g.compile().run(wait=True)
      out = bytearray(n)
      b.copy_host(False, dst.addr, out)
      self.assertEqual(out, payload)

  def test_queue_faults(self):
    c = self.card
    cmd = c.alloc_host(64)
    cmd.host[:] = struct.pack("<IIQIIQ", abi.PKT_EXEC, 128, 0, 64, 0, 0).ljust(64, b"\0")
    for queue, core, fault, expected in ((c.compute, c.cp, "InvalidLength", 192), (c.copy_q, c.dma, "InvalidEngine", 0)):
      queue.submit(cmd.addr, 64)
      until("fault publication", lambda: c.read32(core, abi.QUEUE_FAULT) != 0, 1)
      words = [c.read32(core, abi.QUEUE_FAULT + 4*i) for i in range(6)]
      self.assertEqual(words, [abi.QUEUE_FAULT_NAMES.index(fault), 1, 0, abi.PKT_EXEC, expected, 64])
      self.assertEqual(queue.ptrs[1], 0)
      self.assertIn(f"fault={fault}", c.hang_report())

if __name__ == "__main__": unittest.main(verbosity=2)
