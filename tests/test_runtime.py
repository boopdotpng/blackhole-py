"""Unit tests for tinybh.autogen, tinybh.runtime (grid/SKU detection, ABI, graph, tensor), and tinybh.tools."""
from __future__ import annotations
import unittest
import tinybh
from tinybh.autogen import cfg, rv32, tensix as tt
from tinybh.dtype import AddrSpace, dtypes
from tinybh.kernel.asm import A0, RInst, RV32Builder, assemble_rv32
from tinybh.runtime import (CommandGraph, Grid, Image, L1Overflow, P100, P100A, P150, P300, Program, TLSFAllocator,
                            tile, worker_x, worker_y)
from tinybh.runtime.abi import FW_WAIT, KERNEL_CTRL, LINK_BASE
from tinybh.runtime.tensor import ROW_MAJOR, TILED, Tensor
from tinybh.tools import debug, disasm, pmc, viz

class TestAutogen(unittest.TestCase):
  def test_tensix_roundtrip_and_effects(self):
    m = tt.MVMUL(dst=64, addr_mod=2, release=3)
    self.assertEqual(tt.decode(int(m)), m)
    self.assertEqual(m.bank_effects, (0, 3, 3))
    self.assertEqual(m.replace(dst=128, release=1).dst, 128)
    self.assertEqual(m.replace(dst=128, release=1).release, 1)

    u0 = tt.UNPACR(unpacker=0, set_dvalid=1, last=1)
    u1 = tt.UNPACR(unpacker=1, set_dvalid=1, last=1)
    self.assertEqual(u0.bank_effects, (1, 0, 0))
    self.assertEqual(u1.bank_effects, (2, 0, 0))
    self.assertEqual(tt.TRNSPSRCB().bank_effects, (0, 2, 0))
    self.assertEqual(tt.CLEARDVALID(release=2).bank_effects, (0, 2, 2))

    s = tt.SEMPOST(sems=1 << 5)
    self.assertEqual(s.sem_mask, 1 << 5)

    mad = tt.SFPMAD(a=1, b=2, c=3, dest=4)
    self.assertEqual(mad.lreg_writes, 1 << 4)
    self.assertEqual(mad.lreg_reads, (1 << 1) | (1 << 2) | (1 << 3))
    self.assertEqual(mad.lreg_late_writes, 1 << 4)
    self.assertIsNotNone(tt.PACR(flush=1).check_hw())

  def test_cfg_and_rv32(self):
    self.assertIn((cfg.Space.THREAD, 1), cfg.CFG_FIELDS)
    self.assertIn((cfg.Space.CONFIG, 1), cfg.CFG_FIELDS)
    self.assertEqual(cfg.fidelity_plan("half", "half"), (4, 1))
    self.assertEqual(cfg.fidelity_plan("bfloat16", "bfloat16"), (3, 1))
    self.assertEqual(cfg.bfp_bytes(256, "bfp8"), 272)

    w = rv32.enc_i(0x13, 0, 10, 0, 42)
    name, info = rv32.rv_decode(w)
    self.assertEqual((name, info.rd, info.rs1, info.imm), ("addi", 10, 0, 42))

class TestGridAndSKUDetection(unittest.TestCase):
  def test_sku_presets(self):
    self.assertEqual((P150.cols, P150.rows, P150.tiles, P150.workers, P150.banks), (14, 10, 140, 138, 8))
    self.assertEqual((P100A.cols, P100A.rows, P100A.tiles, P100A.workers, P100A.banks), (12, 10, 120, 118, 7))
    self.assertEqual((P100.cols, P100.rows, P100.tiles, P100.workers, P100.banks), (12, 10, 120, 118, 8))
    self.assertEqual((P300.cols, P300.rows, P300.tiles, P300.workers, P300.banks), (12, 10, 120, 118, 8))

    self.assertEqual(P150.cp_coord, (16, 10))
    self.assertEqual(P150.dma_coord, (16, 11))
    self.assertEqual(P100A.cp_coord, (14, 10))
    self.assertEqual(P100A.dma_coord, (14, 11))

  def test_worker_rects_cover_exact_workers(self):
    for g in (P150, P100A, Grid(1, 10, 7), Grid(7, 10, 8), Grid(13, 10, 8)):
      covered = []
      for x0, y0, x1, y1 in g.worker_rects():
        for x in range(g.cols):
          tx = worker_x(x)
          if x0 <= tx <= x1:
            for y in range(g.rows):
              ty = worker_y(y)
              if y0 <= ty <= y1: covered.append((tx, ty))
      self.assertEqual(set(covered), set(g.worker_coords()))
      self.assertEqual(len(covered), g.workers)
      self.assertNotIn(g.cp_coord, covered)
      self.assertNotIn(g.dma_coord, covered)

  def test_telemetry_and_parse(self):
    g13 = Grid.from_telemetry(0x1fff, 0x7f, 0x0ff0, sku="p150-harvested")
    self.assertEqual((g13.cols, g13.tiles, g13.workers, g13.banks), (13, 130, 128, 7))
    self.assertEqual(Grid.parse("p150"), P150)
    self.assertEqual(Grid.parse("p100a"), P100A)
    self.assertEqual(Grid.parse("12,7"), Grid(12, 10, 7))
    self.assertEqual(Grid.parse("14x10"), Grid(14, 10, 8))
    self.assertEqual(Grid.parse("118"), P100A)
    self.assertEqual(Grid.parse("120"), P100A)
    self.assertEqual(Grid.parse("138"), P150)
    self.assertEqual(Grid.parse("140"), P150)
    self.assertEqual(P100A.fmt_mask((1 << 118) - 1), "all 118c")
    self.assertEqual(P150.fmt_mask(1 << 0), "core(0,0)")

class TestRuntimeAndTools(unittest.TestCase):
  def test_tlsf_and_tensor_abstract(self):
    heap = TLSFAllocator(4096, base=0x1000, block_size=64)
    a = heap.alloc(128)
    b = heap.alloc(256)
    heap.free(a); heap.free(b)
    self.assertEqual(len(heap.blocks), 1)

    t = Tensor.abstract((4, 16, 16), dtypes.bf16)
    self.assertTrue(t.is_abstract)
    self.assertEqual(t.nbytes, 4 * 256 * 2)
    v = t.view(2, 2, 16, 16)
    self.assertEqual(v.shape, (2, 2, 16, 16))

  def test_image_assemble_and_disasm(self):
    img = Image()
    img.active = 118
    img.bss = (KERNEL_CTRL, KERNEL_CTRL + 64)
    entries = []
    for role in range(5):
      b = RV32Builder()
      if role == 0:
        b.call(FW_WAIT, b.li(KERNEL_CTRL), b.li(1))
      elif role == 3:
        b.words(tt.inline(int(tt.MVMUL(dst=0, addr_mod=2, release=3))))
      code, _ = assemble_rv32(b.insts, base=img.location, gp_base=img.gp_base(), put_rodata=img.put_rodata)
      entries.append(img.put(code))
    prog = Program(img.binary(tuple(entries)), "smoke")
    self.assertEqual(prog.cores, 118)
    tabs = disasm.disassemble(prog.image)
    by_name = {t["name"].split()[0]: t["src"] for t in tabs}
    self.assertEqual(len(tabs), 6)
    self.assertIn("FW_WAIT", by_name["BRISC"])
    self.assertIn("MVMUL", by_name["TRISC1"])

  def test_pmc_and_debug_and_viz(self):
    names, table = pmc.selection(0, "")
    self.assertTrue(len(names) > 0 and len(table) > 4)
    class MockIface:
      cp = (14, 10); dma = (14, 11); workers = [(1, 2)]
      def read32(self, core, addr):
        return {0x34: 1, 0x3c: 1, 0xa0: 1}.get(addr, 0)
    report = debug.collect_hang_report(MockIface())
    self.assertIn("1 idle, 0 stuck", report)
    self.assertEqual(viz.render_graph([]), "No graph temporaries recorded")

if __name__ == "__main__":
  unittest.main()
