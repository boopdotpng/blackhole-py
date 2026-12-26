import json
import struct
import tempfile
import unittest
from pathlib import Path

from examples.activate import activate
from examples.online_softmax import attention
from examples.two_products import two_products
from tinybh import Context
from tinybh.autogen import tensix as tt
from tinybh.compiler import FiveStreams
from tinybh.tools import pmc, viz


class TestViz(unittest.TestCase):
  def tearDown(self):
    viz.reset()

  def test_offline_compiler_passes_and_html(self):
    viz.reset()
    with Context(VIZ=1):
      p1 = two_products.lower()
      p2 = activate.lower(n=11)
      p3 = attention.lower(n=8)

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
    # Loop-scoped TRISC<->TRISC channels now use HW semaphores instead of L1 spin-poll counters!
    self.assertTrue(any(c["transport"] == "sem" and c["scope"] for c in vk.channels))

    data = {"version": 3, "level": 1, "kernels": dict(viz._KERNELS), "events": [], "markers": []}
    rows = viz._group_rows(data)
    overview = viz.render_overview(rows)
    self.assertIn("Offline compiler trace", overview)
    self.assertIn("attention", overview)

    detail = viz.render_detail(rows[0], stage="all", diff=True, show_mem=True, show_kpn=True, asm_filter="trisc1")
    self.assertIn("[L1 & Dst Slots]", detail)
    self.assertIn("[5-RISC KPN Channels]", detail)
    self.assertIn("[Stage: place", detail)
    self.assertIn("TRISC1", detail)

    payload = viz.build_payload(data)
    self.assertTrue(payload["meta"]["offline"])
    self.assertEqual(payload["meta"]["kernel_count"], 3)
    html = viz.render_html(data)
    self.assertIn("BLACKHOLE // VIZ", html)
    self.assertNotIn("__TINYBH_VIZ_DATA__", html)
    # Verify embedded JSON parses cleanly.
    marker = "const EMBEDDED_DATA = "
    start = html.index(marker) + len(marker)
    end = html.index(";\nconst ROLE_COLORS", start)
    parsed = json.loads(html[start:end])
    self.assertEqual(parsed["meta"]["kernel_count"], 3)

  def test_raw_five_streams_capture(self):
    viz.reset()
    s = FiveStreams()
    s.math.ten(tt.NOP())
    with Context(VIZ=1):
      prog = s.compile(cores=2, name="raw_nop")
    self.assertIn(prog.pid, viz._KERNELS)
    vk = viz._KERNELS[prog.pid]
    self.assertEqual(vk.name, "raw_nop")
    self.assertEqual(vk.cores, 2)

  def test_pmc_v2_decoding_and_grid(self):
    viz.reset()
    with Context(VIZ=2):
      p = activate.lower(n=11)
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


if __name__ == "__main__":
  unittest.main()
