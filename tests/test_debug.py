"""Compiler and pre-reset diagnostics, without a card."""
import contextlib, io, os, unittest
from unittest.mock import patch
from tinybh.compiler import BRISC, MATH, kernel_5risc, lower, rv32, tensix
from tinybh.compiler.base import Estimates
from tinybh.dtype import dtypes
from tinybh.helpers import Context, ansistrip
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.debug import collect_hang_report, debug_enabled, format_launch_line
from tinybh.hw.program import DATA_BASE, KERNEL_CTRL
from tinybh.ir.ops import Ops, UOp
from tests.test_kernel import sink

class TestTopics(unittest.TestCase):
  def test_presets(self):
    topics = "device jit mem launch place sync warn sizes uir passes asm alloc hang".split()
    for level, count in enumerate((0, 3, 4, 7, 9, 10, 11, 12)):
      for value in (level, str(level)):
        with self.subTest(value=value), Context(DEBUG=value):
          self.assertEqual([t for t in topics if debug_enabled(t)], topics[:count])

  def test_topics(self):
    with Context(DEBUG="place,sizes"):
      self.assertTrue(debug_enabled("place") and debug_enabled("sizes"))
      self.assertFalse(debug_enabled("uir"))
      with Context(DEBUG="3, asm"):
        self.assertTrue(all(debug_enabled(t) for t in ("launch", "sync", "warn", "asm")))
        self.assertFalse(debug_enabled("sizes") or debug_enabled("passes"))
      self.assertFalse(debug_enabled("asm"))
    with Context(DEBUG="hang"): self.assertTrue(debug_enabled("hang"))

  def test_filter(self):
    with Context(DEBUG="asm,device"), patch.dict(os.environ, DEBUG_KERNEL="^moe_(up|down)$"):
      self.assertTrue(debug_enabled("device"))
      self.assertTrue(debug_enabled("asm", "MOE_UP"))
      self.assertFalse(debug_enabled("asm", "moe_up_extra"))
      os.environ["DEBUG_KERNEL"] = ""
      self.assertTrue(debug_enabled("asm", "moe_up_extra"))

class TestCompiler(unittest.TestCase):
  def output(self, s, debug, pattern=""):
    with patch.dict(os.environ, DEBUG_KERNEL=pattern), Context(DEBUG=debug, NO_COLOR=1), contextlib.redirect_stdout(out:=io.StringIO()):
      lower.compile_kernel(s)
    return ansistrip(out.getvalue())

  def test_filter_and_independent_topics(self):
    s = sink(2, 3, 32)
    markers = {"place":" on 2 cores", "sync":" synchronization", "sizes":" B: BRISC ", "uir":"%0 = param ",
               "passes":"--- BRISC instructions", "asm":"# BRISC    entry"}
    for topic,marker in markers.items():
      with self.subTest(topic=topic):
        self.assertEqual(self.output(s, topic, "moe_up"), "")
        output = self.output(s, topic, "^GEMV_")
        self.assertIn(marker, output)
        for other,m in markers.items():
          if other != topic: self.assertNotIn(m, output)
        if topic == "sizes": self.assertEqual(len(output.splitlines()), 1)
        if topic == "passes":
          self.assertIn("FW_STREAM", output)
          self.assertIn("sem0 TRISC1 math -> TRISC2 pack", output)
    with patch.object(lower, "streams_info", side_effect=AssertionError):
      self.assertEqual(self.output(s, 7, "moe_up"), "")
      self.assertIn(" B: BRISC ", self.output(s, "sizes"))

  def test_debug_preserves_image(self):
    s = sink(2, 3, 32)
    with patch.dict(os.environ, DEBUG_KERNEL=""), Context(DEBUG=0):
      expected = lower.compile_kernel(s)
      with Context(DEBUG=6), contextlib.redirect_stdout(out:=io.StringIO()):
        self.assertEqual(lower.compile_kernel(s), expected)
    self.assertIn(" B: BRISC ", out.getvalue())
    self.assertIn("# BRISC    entry", out.getvalue())

  def test_raw_streams(self):
    s = kernel_5risc("moe_up", lambda: {BRISC:[rv32.fw_call(cfg.FW_WAIT, 0, 0)]}, cores=1)()
    self.assertEqual(self.output(s, 6, "gemv"), "")
    self.assertIn("FW_WAIT drain NoC", self.output(s, "passes", "UP$"))
    self.assertIn("TT: moe_up is", self.output(s, "sizes"))
    self.assertIn("call FW_WAIT", self.output(s, "asm"))

  def test_warn(self):
    r = UOp.range(tt.MOP_MAX+1, 0, dtype=dtypes.int)
    s = kernel_5risc("long_loop", lambda: {MATH:[r, *tensix.tx(tt.MVMUL()), UOp(Ops.NOOP).end(r)]}, cores=1)()
    self.assertIn("without a MOP", self.output(s, "warn", "long"))
    self.assertEqual(self.output(s, "warn", "other"), "")

  def test_listing(self):
    info = lower.TTStreamsInfo("test", Estimates(), (), ((DATA_BASE, 128, 3, "L1 buffer weights"),),
                               ((KERNEL_CTRL, "data ready"),), ((0, "math to pack"),))
    stream = [rv32.fw_call(lower.FW_STREAM, KERNEL_CTRL+16), rv32.fw_call(cfg.FW_WAIT, KERNEL_CTRL, 2),
              rv32.mem_st(KERNEL_CTRL, 3), rv32.mem_ld(DATA_BASE+4), rv32.mem_ld(cfg.PC_BUF_SEM), *tensix.tx(tt.SEMPOST(sems=1))]
    text = lower.listing(stream, info)
    for marker in ("FW_STREAM cb_ctrl+0x10", "FW_WAIT data ready", "# data ready", "L1 buffer weights+0x4", "tt.SEMPOST"):
      self.assertIn(marker, text)
    self.assertEqual(text.count("sem0 math to pack"), 2)
    self.assertIn("FW_WAIT cb_ctrl+0x0", lower.listing(stream))
    inline = lower.listing(tensix.encode(stream[-1:]), info)
    self.assertIn("tt.SEMPOST", inline)
    self.assertIn("sem0 math to pack", inline)

class TestLaunch(unittest.TestCase):
  def test_format(self):
    line = format_launch_line("TT:0", 17, "moe_up", cores=138, elapsed_s=.001, total_s=.015,
                              ops=2_000_000_000, dram_bytes=20_000_000, l1_bytes=30_000_000)
    for text in ("TT:0", "17  moe_up", "138c", "1.00ms", "total 15.00ms", "2.00 TFLOPS", "DRAM 20.00 GB/s", "L1 30.00 GB/s"):
      self.assertIn(text, line)
    self.assertIn("1.00 GFLOPS", format_launch_line("TT", 18, "add", elapsed_s=1e-6, ops=1000))
    for t in (None, 0): self.assertNotIn("GB/s", format_launch_line("TT", 19, "copy", elapsed_s=t))

class Interface:
  cp, dma, workers = (8, 8), (8, 9), [(1, 2), (1, 3), (1, 4)]
  def __init__(self):
    self.reads, self.fail = set(), set()
    self.values = {(self.cp, 0x80):5, (self.cp, 0x84):4, (self.dma, 0x84):3, (self.workers[1], 0x38):0x80000002,
                   (self.workers[1], 0x50fc):7, (self.workers[2], 0x30):0x100, (self.workers[2], 0x5000):2}
  def read32(self, core, addr):
    self.reads.add((core, addr))
    if (core, addr) in self.fail: raise OSError("unreachable")
    return self.values.get((core, addr), int(addr in (0x34, 0x3c, 0xa0)))

class TestHang(unittest.TestCase):
  def test_report(self):
    iface = Interface()
    report = collect_hang_report(iface)
    for text in ("CP (8, 8) WPTR=5 RPTR=4 READY=1", "DMA (8, 9) WPTR=0 RPTR=3 READY=1", "1 idle, 2 stuck", "(1, 3)", "(1, 4)",
                 "STEP_EPOCH=0x80000002", "NCRISC_GO=0x100", "TRISC_BOOT=1", "SOFT_RESET=0", "0x50fc=7", "0x5000=2"):
      self.assertIn(text, report)
    self.assertNotIn("0x5004=", report)
    self.assertNotIn((iface.workers[0], KERNEL_CTRL), iface.reads)
    self.assertFalse(any(cfg.PC_BUF <= a < cfg.PC_BUF+64 for _,a in iface.reads))

  def test_limit_and_local_semaphores(self):
    iface = Interface()
    iface.read_trisc32 = iface.read32
    iface.values[iface.workers[1], 0xffe8003c] = 4
    report = collect_hang_report(iface, max_workers=1)
    self.assertIn("sem7=4", report)
    self.assertIn("other stuck: (1, 4)", report)
    self.assertNotIn((iface.workers[2], KERNEL_CTRL), iface.reads)
    self.assertNotIn((iface.workers[1], 0x5100), iface.reads)

  def test_read_errors(self):
    iface = Interface()
    iface.read_trisc32 = iface.read32
    iface.fail = {(iface.cp, 0x80), (iface.workers[0], 0x38), (iface.workers[1], 0x5000), (iface.workers[1], cfg.PC_BUF_SEM)}
    report = collect_hang_report(iface)
    for text in ("WPTR=? RPTR=4", "2 stuck, 1 unknown", "0x50fc=7", "sem0=?", "0x5000=2", "4 read errors"):
      self.assertIn(text, report)
