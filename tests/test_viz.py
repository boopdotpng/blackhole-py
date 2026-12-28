"""Offline compiler trace visualization, PMC v2 decoding, and graph precision tracking tests."""
from __future__ import annotations

import json
import struct

import pytest

import tinybh as bh
from tinybh import dtypes
from tinybh.helpers import Context
from tinybh.runtime import Mem, P150, Queue
from tinybh.tools import pmc, viz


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

  data = {"version": 4, "level": 1, "kernels": dict(viz._KERNELS), "events": [], "markers": []}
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


def test_pmc_v2_decoding_and_grid(tmp_path):
  with Context(VIZ=2):
    p = _activate.lower(*_act_args(11))
    names, _ = pmc.selection(0, "")
    row_words = pmc.row_bytes(names) // 4
    cols = {n: i for i, n in enumerate(names)}
    buf = bytearray()
    for wid in range(4):
      vals, cyc = [0] * row_words, 1000 + wid * 250
      for name, idx in cols.items():
        if name.endswith("_CYCLES"): vals[idx] = cyc
      vals[cols["FPU"]], vals[cols["SFPU"]], vals[cols["PACKER_BUSY"]], vals[-1] = int(cyc * 0.72), int(cyc * 0.15), int(cyc * 0.30), 1
      buf += struct.pack(f"<{row_words}I", *vals)
    viz.record_event("TT0", "exec", "_activate", p.binary.pid, 4, 12.5, names, bytes(buf), start_us=100.0, queue="compute")

  out = tmp_path / "trace.pkl"
  viz.save(out, level=2)
  loaded = viz.load(out)
  rows = viz._group_rows(loaded, per_worker=True)
  m = rows[0]["pmc"]
  assert m["FPU"] == pytest.approx(72.0, abs=0.5)
  assert m["SFPU"] == pytest.approx(15.0, abs=0.5)
  assert (len(rows), m["cyc_min"], m["cyc_max"], m["skew"], len(rows[0]["workers"])) == (1, 1000, 1750, 1.75, 4)
  assert "FPU-bound" in m["diagnosis"] and "worker skew" in m["diagnosis"]
  payload = viz.build_payload(loaded)
  assert (payload["meta"]["has_pmc"], payload["events"][0]["queue"], payload["events"][0]["start_us"]) == (True, "compute", 0.0)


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
    m_in, m_mid, m_out = Mem(card, 0x10000, 2048, "dram"), g._alloc_dram(card, 1024), Mem(card, 0x20000, 2048, "dram")
    g.exec(card, p1.binary, [m_in, m_mid], reads=[m_in], writes=[m_mid], _kernel=p1)
    g.exec(card, p2.binary, [m_mid, m_out], reads=[m_mid], writes=[m_out], _kernel=p2)
    viz.record_graph_precision(g)
    assert viz._KERNELS[p1.binary.pid].stats["precision"]["bits_off"] == pytest.approx(16.0, abs=1e-4)
    assert viz._KERNELS[p1.binary.pid].stats["precision"]["graph_intermediate_outputs"] == [0]
