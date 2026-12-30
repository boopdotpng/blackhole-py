"""Offline compiler trace visualization, X280 OOB profiling, and graph precision tracking tests."""
from __future__ import annotations

import json

import pytest

import tinybh as bh
from tinybh import dtypes
from tinybh.helpers import Context
from tinybh.runtime import P150, Queue
from tinybh.runtime.card import Mem
from tinybh.tools import viz


def _act_args(n): return bh.Buffer((n, 16, 16), dtypes.bf16), bh.Buffer((1, 16, 16))


@bh.kernel(cores=4)
def _activate(g, x, bias):
  out, b = g.dram(x), bias.read()
  for i in g.shard(x.shape[0]): out[i] = (x[i].read(depth=2) + b).silu()
  return out


@bh.kernel(cores=1)
def _attention(g, query, keys_t, values, initial_max):
  q = query[0].read()
  for k, s in g.loop(keys_t.shape[0], carry=dict(m=initial_max[0].read(), l=bh.zeros((16, 16)), o=bh.zeros((16, 16)))):
    scores = q @ keys_t[k].read()
    peak = s.m.maximum(scores.max(over=bh.cols))
    scale, p = (s.m - peak).exp2(), (scores - peak).exp2()
    s.next(m=peak, l=s.l * scale + p.sum(over=bh.cols), o=s.o * scale + p.pack() @ values[k].read())
  result = g.dram((16, 16))
  result[...] = s.o / s.l
  return result


@pytest.fixture(autouse=True)
def _reset_viz():
  yield
  viz.reset()


def test_offline_compiler_passes_and_html():
  q, m = _act_args(1)
  kv = bh.Buffer((8, 16, 16), dtypes.bf16)
  with Context(VIZ=1):
    p1 = _activate.lower(*_act_args(11))
    p2 = _attention.lower(q, kv, kv, m)
  assert p1.binary.pid in viz._KERNELS
  vk = viz._KERNELS[p2.binary.pid]
  assert [s["name"] for s in vk.stages] == ["trace", "select", "place", "streams", "emit"]
  assert {"bits_off", "ops"} <= set(vk.stats["precision"])

  data = {"version": 5, "kernels": dict(viz._KERNELS), "events": [], "x280": {}}
  rows = viz._group_rows(data)
  overview = viz.render_overview(rows)
  for token in ("Offline compiler trace", "_attention", "prec"): assert token in overview
  detail = viz.render_detail(rows[0], stage="all", diff=True, asm_filter="trisc1")
  for token in ("[Stage: place", "TRISC1", "precision  bits_off="): assert token in detail

  payload = viz.build_payload(data)
  assert payload["meta"]["offline"] and payload["kernels"][0]["disasm"]
  assert payload["meta"]["kernel_count"] == 2
  html = viz.render_html(data)
  assert "BLACKHOLE // VIZ" in html and "__TINYBH_VIZ_DATA__" not in html
  marker = "const EMBEDDED_DATA = "
  start = html.index(marker) + len(marker)
  assert json.loads(html[start:html.index(";\nconst COLORS", start)])["meta"]["kernel_count"] == 2


def test_viz_oob_profile_aggregation_cli_and_html(tmp_path):
  with Context(VIZ=1):
    p = _activate.lower(*_act_args(11))
    oob = {
      "summary": {
        "mode": "full", "n_tiles": 4, "samples_total": 4000, "samples_retained": 4000,
        "duration_us": 200.0, "active_us": 195.0, "rate_khz": 20000.0, "per_tile_khz": 5000.0,
        "fpu_pct": 82.5, "stall_pct": 14.0, "noc0_rd_kib": 512.0, "noc0_wr_kib": 0.0,
        "noc1_rd_kib": 0.0, "noc1_wr_kib": 128.0, "noc0_rd_gbps": 2.6, "noc1_wr_gbps": 0.65,
        "cyc_min": 1000, "cyc_med": 1375, "cyc_max": 1750, "skew": 1.75,
        "diagnosis": "FPU-bound (82.5%) · worker skew 1.75x",
        "cycles": {0: 1000, 1: 1250, 2: 1500, 3: 1750},
        "workers": {w: {"cycles": 1000 + w * 250, "fpu_pct": 80.0 + w, "stall_pct": 14.0,
                        "noc0_rd_kib": 128.0, "noc1_wr_kib": 32.0} for w in range(4)},
      },
      "hotspots": {
        "BRISC": [{"pc": "0x0358", "pct": 40.0, "count": 400, "asm": "0x0358  [fw] fw_wait+0xdc", "cat": "noc_wait"}],
        "NCRISC": [], "TRISC0": [],
        "TRISC1": [{"pc": "0x6bf8", "pct": 65.0, "count": 650, "asm": "0x6bf8  addi t6, t6, 1", "cat": "compute", "rel_pc": "0bf8"}],
        "TRISC2": [],
      },
      "pc_profile": {
        "BRISC": {"total": 1000, "pcs": {}, "fw": [{"sym": "fw_wait", "cat": "noc_wait", "pct": 95.0, "count": 950}],
                  "cats": {"noc_wait": 95.0, "noc_issue": 5.0}, "loops": []},
        "TRISC1": {"total": 1000, "pcs": {f"{p.binary.entries[3]:04x}": {"pct": 65.0, "count": 650, "cat": "compute"}},
                   "fw": [], "cats": {"compute": 98.0, "scalar": 2.0},
                   "loops": [{"range": "L_400..0440", "pc": f"{p.binary.entries[3]:04x}", "cat": "compute", "pct": 98.0, "count": 980, "desc": "tt.SFPMAD loop"}]},
      },
      "timeseries": [
        {"t0_us": 0.0, "t1_us": 100.0, "fpu_pct": 81.0, "stall_pct": 15.0, "noc0_rd_kib": 256.0, "noc1_wr_kib": 0.0, "trisc1_pc": "0x6bf8"},
        {"t0_us": 100.0, "t1_us": 195.0, "fpu_pct": 84.0, "stall_pct": 13.0, "noc0_rd_kib": 256.0, "noc1_wr_kib": 128.0, "trisc1_pc": "0x6cd8"},
      ],
    }
    viz.record_event("TT0", "exec", "_activate", p.binary.pid, 4, 12.5, oob=oob, start_us=100.0, queue="x280")
    viz.record_x280("TT0", {"khz": 1750000, "n_workers": 140, "cp_exec_count": 1, "cp_launch_us": 1.0,
                            "cp_code_us": 0.5, "cp_wait_us": 12.0, "dma_copy_count": 0, "dma_bytes": 0,
                            "cpu_call_count": 0, "cpu_call_us": 0.0}, [])

  out = tmp_path / "trace.pkl"
  viz.save(out)
  loaded = viz.load(out)
  rows = viz._group_rows(loaded)
  pr = rows[0]["profile"]
  assert pr["fpu_pct"] == pytest.approx(82.5)
  assert (len(rows), pr["cyc_min"], pr["cyc_max"], pr["skew"], len(rows[0]["workers"])) == (1, 1000, 1750, 1.75, 4)
  assert "FPU-bound" in pr["diagnosis"] and "worker skew" in pr["diagnosis"]

  overview = viz.render_overview(rows, loaded["x280"])
  for tok in ("FPU%", "82.5%", "1.75x", "X280 (TT0)"): assert tok in overview
  detail = viz.render_detail(rows[0], grid=True, asm_filter="trisc1", hot_only=True)
  for tok in ("Per-RISC Activity Breakdown", "noc_wait=95.0%", "compute=98.0%", "Live 5-RISC PC Hotspots",
              "Phase Time-Series", "Worker FPU% Grid", "addi t6, t6, 1", "65.0% [#####"): assert tok in detail

  payload = viz.build_payload(loaded)
  assert (payload["meta"]["has_profile"], payload["meta"]["has_x280"], payload["events"][0]["queue"], payload["events"][0]["start_us"]) == (True, True, "x280", 0.0)
  assert payload["kernels"][0]["pc_profile"]["TRISC1"]["cats"]["compute"] == 98.0
  html = viz.render_html(loaded)
  assert "5-RISC Pipeline Activity Breakdown" in html and "addi t6, t6, 1" in html and "X280 OOB Rate" not in html

  from tinybh.tools.disasm import analyze_image, symbolize_fw_pc, worker_symbols
  fw_wait_pc = next(a + 4 for a, _, name, _ in worker_symbols()[1] if name == "fw_wait")
  sym, label, cat = symbolize_fw_pc(fw_wait_pc)
  assert sym == "fw_wait" and cat == "noc_wait" and "fw_wait" in label
  analysis = analyze_image(p.binary.image)
  assert len(analysis) == 5 and analysis[3]["insts"]


def test_viz_graph_precision_detects_cross_kernel_intermediate():
  card = type("_FakeCard", (), {"name": "fake0", "grid": P150, "workers": tuple(range(P150.workers))})()

  @bh.kernel(cores=1)
  def prod(g, x):
    v = x.read().silu().pack(dtypes.bf16)
    out = g.dram(v)
    out[...] = v
    return out

  @bh.kernel(cores=1)
  def cons(g, x):
    v = x.read().pack(dtypes.f32)
    out = g.dram(v)
    out[...] = v
    return out

  with Context(VIZ=1):
    p1 = prod.lower(bh.Buffer((1, 16, 16)), grid=P150, to="emit")
    p2 = cons.lower(bh.Buffer((1, 16, 16), dtypes.bf16), grid=P150, to="emit")
    assert viz._KERNELS[p1.binary.pid].stats["precision"]["bits_off"] == 0.0
    g = Queue()
    m_in, m_mid, m_out = Mem(card, 0x10000, 2048, "dram"), Mem(card, 0x18000, 1024, "dram"), Mem(card, 0x20000, 2048, "dram")
    g.exec(card, p1.binary, [m_in, m_mid], reads=[m_in], writes=[m_mid], _kernel=p1)
    g.exec(card, p2.binary, [m_mid, m_out], reads=[m_mid], writes=[m_out], _kernel=p2)
    viz.record_graph_precision(g)
    assert viz._KERNELS[p1.binary.pid].stats["precision"]["bits_off"] == pytest.approx(16.0, abs=1e-4)
    assert viz._KERNELS[p1.binary.pid].stats["precision"]["graph_intermediate_outputs"] == [0]


def test_viz_flush_auto_serves_interactive(monkeypatch, tmp_path):
  out = tmp_path / "trace.pkl"
  monkeypatch.setenv("VIZ_OUT", str(out))
  served = []
  monkeypatch.setattr(viz, "serve", lambda p, *, host="0.0.0.0", port=8000: served.append((str(p), host, port)))
  with Context(VIZ=1):
    _activate.lower(*_act_args(4))
    monkeypatch.setattr(viz.sys.stdout, "isatty", lambda: True)
    viz._flush()
  assert out.exists() and served == [(str(out), "0.0.0.0", 8000)]

  served.clear()
  with Context(VIZ=-1):
    monkeypatch.setattr(viz.sys.stdout, "isatty", lambda: True)
    viz._flush()
  assert served == []

  with Context(VIZ=1):
    monkeypatch.setattr(viz.sys.stdout, "isatty", lambda: False)
    monkeypatch.setattr(viz.sys.stderr, "isatty", lambda: False)
    viz._flush()
  assert served == []
