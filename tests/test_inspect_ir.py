"""Offline checks for the RANGE/END projection. No Graphviz dependency."""
import unittest
from dataclasses import replace

from examples.inspect_ir import End, Range, dataflow, flatten, guarded, handoffs, matmul, structure
from tinybh import Tile, bf16, f32, full, kernel, load, loop, mm, output
from tinybh.kernel import TileEmitter, render_kernel


class TestRanges(unittest.TestCase):
  def test_round_trip(self):
    @kernel(cores=1)
    def varying(x:Tile[bf16,1]):
      a, d, y = load(x), full(Tile[f32,1],0.), output(Tile[f32,1])
      for i in loop(3):
        for _ in loop(i): d += mm(a,a)
      y[...] = d
      return y

    for fn in (matmul, guarded, varying):
      ir = fn.trace()
      with self.subTest(kernel=ir.name):
        rebuilt = replace(ir, body=structure(flatten(ir.body)))
        self.assertEqual(render_kernel(ir), render_kernel(rebuilt))
        self.assertEqual(TileEmitter(rebuilt).compile()[0], fn.compile())

  def test_scope(self):
    events = list(flatten(guarded.trace().body))
    outer, inner = [e for e in events if isinstance(e,Range)]
    self.assertIsNone(inner.index)
    self.assertTrue(inner.bound.is_bool)
    self.assertIsInstance(events[-2],End)
    self.assertIs(events[-2].start,inner)
    with self.assertRaisesRegex(ValueError,"unmatched"): structure([outer, inner, events[-1]])
    with self.assertRaisesRegex(ValueError,"unclosed"): structure(events[:-1])

  def test_pass_views(self):
    ir = guarded.trace()
    trace, placed = dataflow(ir), dataflow(ir,TileEmitter(ir))
    self.assertLess(trace.index("RANGE"), trace.index("GUARD"))
    self.assertLess(placed.index("GUARD"), placed.index("RANGE"))
    plan = TileEmitter(matmul.trace())
    self.assertIn("ZeroDst", dataflow(plan.kernel,plan))
    sync = handoffs(plan)
    self.assertIn("2 DMA streams", sync)
    for addr in plan.ctr.values(): self.assertIn(hex(addr), sync)
