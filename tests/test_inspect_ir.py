"""Offline checks for the Choreography + 5-Stream/Channel IR and inspector views."""
import unittest

from examples.inspect_ir import choreography_dot, guarded, matmul, streams_dot
from tinybh import Tile, bf16, f32, dram, dst, fpu, kernel, loop, noc, pack, unpack
from tinybh.kernel import (BRISC, MATH, PACK, UNPACK, BankTransport, CounterTransport, Release, Scope, SemTransport,
                           ZeroDst, emit_program, iter_stmts, lower_kernel, render_kernel, render_streams)


class TestStreamsIR(unittest.TestCase):
  def test_choreography_is_pure(self):
    ir = matmul.trace()
    ops = iter_stmts(ir.body)
    # Layer 1 Choreography has no hardware-synthesized Release or ZeroDst ops
    self.assertFalse(any(isinstance(s, (Release, ZeroDst)) for s in ops))
    self.assertTrue(any(isinstance(x, Scope) and x.is_loop for x in ir.body))
    text = render_kernel(ir)
    self.assertIn("for i0 in 0..8:", text)
    self.assertNotIn("yield", text)

  def test_channels_and_provenance(self):
    prog = lower_kernel(matmul.trace())
    kinds = {ch.kind for ch in prog.channels}
    self.assertTrue({"ring", "bank", "dst"} <= kinds)
    # Channels separate logical protocol from physical transport
    self.assertTrue(any(isinstance(ch.transport, CounterTransport) and ch.producer == BRISC and ch.consumer == UNPACK
                        for ch in prog.channels))
    self.assertTrue(any(isinstance(ch.transport, CounterTransport) and ch.lag == 2 for ch in prog.channels))
    self.assertTrue(any(isinstance(ch.transport, BankTransport) and ch.producer == UNPACK and ch.consumer == MATH
                        for ch in prog.channels))
    self.assertTrue(any(isinstance(ch.transport, SemTransport) and ch.producer == MATH and ch.consumer == PACK
                        for ch in prog.channels))
    # Derived value provenance tracks every lowered statement without mutating the IR
    mvmul = next(s for s in iter_stmts(prog.lowered.body) if type(s).__name__ == "Mvmul")
    self.assertTrue(prog.provenance.reads[mvmul])
    self.assertTrue(prog.provenance.writes[mvmul])
    # Pretty 5-stream text rendering shows channels and all five RISC streams
    rendered = render_streams(prog)
    self.assertIn("channels:", rendered)
    self.assertIn("stream BRISC:", rendered)
    self.assertIn("stream TRISC1 math:", rendered)
    self.assertIn("2 DMA streams", rendered)
    self.assertEqual(emit_program(prog)[0], matmul.compile())

  def test_guard_hoisting_and_dot_views(self):
    ir = guarded.trace()
    prog = lower_kernel(ir)
    before = choreography_dot(ir)
    after = choreography_dot(ir, prog)
    self.assertLess(before.index("LOOP"), before.index("GUARD"))
    self.assertLess(after.index("GUARD"), after.index("LOOP"))
    m_prog = lower_kernel(matmul.trace())
    self.assertIn("ZeroDst", choreography_dot(m_prog.kernel, m_prog))
    sync = streams_dot(m_prog)
    self.assertIn("2 DMA streams", sync)
    for ch in m_prog.channels:
      if isinstance(ch.transport, CounterTransport): self.assertIn(hex(ch.transport.addr), sync)
    from tinybh.viz import render_swimlane_svg
    svg = render_swimlane_svg(m_prog)
    self.assertIn("<svg", svg)
    self.assertIn("TRISC1 MATH", svg)
    self.assertIn("sem0", svg)
    self.assertIn("FW_STREAM", svg)

  def test_inspector(self):
    from dataclasses import replace
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from xml.etree import ElementTree
    from tinybh import viz
    from tinybh.helpers import Context
    with Context(VIZ=1), patch.object(viz,"_ensure_hook"), patch.object(viz,"_KERNELS",{}):
      image = emit_program(lower_kernel(matmul.trace()))[0]
      v = viz._KERNELS[image.pid]
    stages = {s.name.split("_",1)[1]:s for s in v.stages}
    self.assertIn("fill(",v.ir)
    for text in ("Peak L1 scratch","Peak Dst","ring ×2","4 bf16 faces × 512 B","2 phases","releases A,B","inspect_ir.py:"):
      self.assertIn(text,v.explanation)
    self.assertIn("zeroacc(",stages["lower_fills"].text)
    self.assertIn("rel=ab",stages["infer_releases"].diff(stages["seed_dst_validity"]))
    self.assertIn(", p2)",v.ir)
    self.assertIn("for i0", "".join(ElementTree.fromstring(v.svg).itertext()))
    data = dict(events=[],offline=True,kernels={v.pid:v, 1:replace(v,pid=1)})
    with TemporaryDirectory() as tmp, patch.object(viz,"_load_trace",return_value=data), patch("builtins.print"):
      viz.main(["--svg",tmp])
      self.assertEqual(len(list(Path(tmp).glob("*.svg"))),2)
      dest = Path(tmp)/"test.html"
      viz.main(["--html",str(dest)])
      html = dest.read_text()
      for part in ("Changes only","infer releases","FW_STREAM","TRISC1 math","Hardware","Peak Dst"): self.assertIn(part,html)

  def test_varying_nested_scope(self):
    @kernel(cores=1)
    def varying(x:Tile[bf16,1]):
      a, d, y = noc.read(x), dst.alloc(Tile[f32,1], 0.), dram.alloc(Tile[f32,1])
      for i in loop(3):
        for _ in loop(i): fpu.mvmul(d, unpack.b(a), unpack.a(a))
      noc.write(pack(d), to=y)
      return y
    prog = lower_kernel(varying.trace())
    self.assertEqual(emit_program(prog)[0], varying.compile())
