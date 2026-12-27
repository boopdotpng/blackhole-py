import json
import struct
import tempfile
import unittest
from pathlib import Path

import tinybh as bh
from tinybh import dtypes
from tests.kernels import PRODUCTS, activate, activation_args, attention, attention_args, two_products
from tinybh.tools import pmc, viz


class TestViz(unittest.TestCase):
  def tearDown(self):
    viz.reset()

  def test_offline_compiler_passes_and_html(self):
    viz.reset()
    with bh.Context(VIZ=1):
      p1 = two_products.lower(*PRODUCTS)
      p2 = activate.lower(*activation_args(11))
      p3 = attention.lower(*attention_args(8))

    self.assertIn(p1.binary.pid, viz._KERNELS)
    self.assertIn(p2.binary.pid, viz._KERNELS)
    self.assertIn(p3.binary.pid, viz._KERNELS)

    vk = viz._KERNELS[p3.binary.pid]
    self.assertEqual([s["name"] for s in vk.stages], ["trace", "select", "place", "streams", "emit"])
    self.assertTrue(len(vk.slots) > 0)
    self.assertTrue(len(vk.channels) > 0)
    self.assertEqual(len(vk.streams), 5)
    # Attention unpacks f32 probabilities to SrcB for MVMUL -> HW TF32 info note (not a truncation warning).
    self.assertTrue(any(n["kind"] == "info" and "tf32" in n["msg"] for n in vk.stats["precisions"]))
    # Full static precision report is attached by default under VIZ=1/2.
    self.assertIsNotNone(vk.stats.get("precision"))
    self.assertIn("bits_off", vk.stats["precision"])
    self.assertIn("ops", vk.stats["precision"])
    # Loop-scoped TRISC<->TRISC channels now use HW semaphores instead of L1 spin-poll counters!
    self.assertTrue(any(c["transport"] == "sem" and c["scope"] for c in vk.channels))

    data = {"version": 3, "level": 1, "kernels": dict(viz._KERNELS), "events": [], "markers": []}
    rows = viz._group_rows(data)
    overview = viz.render_overview(rows)
    self.assertIn("Offline compiler trace", overview)
    self.assertIn("attention", overview)
    self.assertIn("prec", overview)

    detail = viz.render_detail(rows[0], stage="all", diff=True, show_mem=True, show_kpn=True, asm_filter="trisc1")
    self.assertIn("[L1 & Dst Slots]", detail)
    self.assertIn("[5-RISC KPN Channels]", detail)
    self.assertIn("[Stage: place", detail)
    self.assertIn("TRISC1", detail)
    self.assertIn("precision  bits_off=", detail)

    payload = viz.build_payload(data)
    self.assertTrue(payload["meta"]["offline"])
    self.assertEqual(payload["meta"]["kernel_count"], 3)
    self.assertIn("precision", payload["meta"])
    html = viz.render_html(data)
    self.assertIn("BLACKHOLE // VIZ", html)
    self.assertIn("6. Precision", html)
    self.assertNotIn("__TINYBH_VIZ_DATA__", html)
    # Verify embedded JSON parses cleanly.
    marker = "const EMBEDDED_DATA = "
    start = html.index(marker) + len(marker)
    end = html.index(";\nconst ROLE_COLORS", start)
    parsed = json.loads(html[start:end])
    self.assertEqual(parsed["meta"]["kernel_count"], 3)

  def test_raw_kernel_capture(self):
    from tinybh.autogen import tensix as tt
    viz.reset()

    @bh.raw_kernel(cores=2)
    def raw_nop(s):
      s.math.tx(tt.NOP())

    with bh.Context(VIZ=1):
      prog = raw_nop.compile()
    self.assertIn(prog.pid, viz._KERNELS)
    vk = viz._KERNELS[prog.pid]
    self.assertEqual(vk.name, "raw_nop")
    self.assertEqual(vk.cores, 2)

  def test_pmc_v2_decoding_and_grid(self):
    viz.reset()
    with bh.Context(VIZ=2):
      p = activate.lower(*activation_args(11))
      names, _ = pmc.selection(0, "")
      row_words = pmc.row_bytes(names) // 4
      cols = {n: i for i, n in enumerate(names)}
      buf = bytearray()
      for wid in range(4):
        vals = [0] * row_words
        cyc = 1000 + wid * 250
        for name, idx in cols.items():
          if name.endswith("_CYCLES"):
            vals[idx] = cyc
        vals[cols["FPU"]] = int(cyc * 0.72)
        vals[cols["SFPU"]] = int(cyc * 0.15)
        vals[cols["PACKER_BUSY"]] = int(cyc * 0.30)
        vals[-1] = 1  # valid readback marker
        buf += struct.pack(f"<{row_words}I", *vals)
      viz.record_event("TT0", "exec", "activate", p.binary.pid, 4, 12.5, names, bytes(buf), start_us=100.0, queue="compute")

    with tempfile.TemporaryDirectory() as td:
      out = Path(td) / "trace.pkl"
      viz.save(out, level=2)
      loaded = viz.load(out)

    rows = viz._group_rows(loaded, per_worker=True)
    self.assertEqual(len(rows), 1)
    m = rows[0]["pmc"]
    self.assertAlmostEqual(m["FPU"], 72.0, delta=0.5)
    self.assertAlmostEqual(m["SFPU"], 15.0, delta=0.5)
    self.assertEqual(m["cyc_min"], 1000)
    self.assertEqual(m["cyc_max"], 1750)
    self.assertEqual(m["skew"], 1.75)
    self.assertIn("FPU-bound", m["diagnosis"])
    self.assertIn("worker skew", m["diagnosis"])
    self.assertEqual(len(rows[0]["workers"]), 4)

    payload = viz.build_payload(loaded)
    self.assertTrue(payload["meta"]["has_pmc"])
    self.assertEqual(payload["events"][0]["queue"], "compute")
    self.assertEqual(payload["events"][0]["start_us"], 0.0)

  def test_viz_graph_precision_detects_cross_kernel_intermediate(self):
    from tinybh.runtime.card import Mem
    from tinybh.runtime.graph import CommandGraph

    class _FakeCard:
      name = "fake0"
      grid = bh.P150
      workers = tuple(range(bh.P150.workers))

    card = _FakeCard()

    @bh.kernel(cores=1)
    def prod(g, x):
      value = x.read().silu().pack(dtypes.bf16)
      result = g.dram(value)
      result[...] = value
      return result

    @bh.kernel(cores=1)
    def cons(g, x):
      value = x.read().pack(dtypes.f32)
      result = g.dram(value)
      result[...] = value
      return result

    viz.reset()
    with bh.Context(VIZ=1):
      p1 = prod.lower(bh.Buffer((1, 16, 16)), grid=bh.P150, to="emit")
      p2 = cons.lower(bh.Buffer((1, 16, 16), dtypes.bf16), grid=bh.P150, to="emit")
      # Standalone prod looks like final BF16 output (0.0b off)
      self.assertEqual(viz._KERNELS[p1.binary.pid].stats["precision"]["bits_off"], 0.0)
      g = CommandGraph()
      m_in = Mem(card, 0x10000, 2048, "dram")
      m_mid = g.alloc_dram(card, 1024)
      m_out = Mem(card, 0x20000, 2048, "dram")
      g.exec(card, p1.binary, [m_in, m_mid], reads=[m_in], writes=[m_mid], _kernel=p1)
      g.exec(card, p2.binary, [m_mid, m_out], reads=[m_mid], writes=[m_out], _kernel=p2)
      viz.record_graph_precision(g)
      self.assertAlmostEqual(viz._KERNELS[p1.binary.pid].stats["precision"]["bits_off"], 16.0, places=4)
      self.assertEqual(viz._KERNELS[p1.binary.pid].stats["precision"]["graph_intermediate_outputs"], [0])


if __name__ == "__main__":
  unittest.main()
