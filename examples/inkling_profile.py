"""Per-kernel profile of Inkling 2 Mini as the inference server runs it: decode steps at many batch sizes and context
lengths, prefill chunks at short to long start positions, each kernel timed in place (whole-step graph, CP timestamps)
and replayed alone with Tensix + NoC hardware counters (tinybh.counters).

  TINYBH_PERF_COUNTERS=1 python examples/inkling_profile.py --out prof/          # writes prof/*.json, then
  python examples/inkling_profile_report.py prof/                                # tables + classification

Context comes from real text: slot 0 prefills a long document (profiling the chunks at --prefill-starts on the way), so
KV, sliding rings and MoE routing see real activations. Decode at batch B and context C points every slot's full KV
at slot 0's prefix and copies slot 0's rings and histories to the other slots (same bytes moved as B distinct
sequences; only DRAM addresses differ). Configs with B * C beyond the server's KV pool are skipped.
"""
from __future__ import annotations

import os
os.environ.setdefault("TINYBH_PERF_COUNTERS", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tinybh as bh
from tinybh.hcq import ACTIVE_GRAPH, Graph

import inkling as ink

ROOT = Path(__file__).resolve().parents[2]


def corpus_tokens(tok, n: int) -> list[int]:
  """~n tokens of real text: docs and source from the sibling repos, in a fixed order."""
  dirs = ["tt-isa-documentation", "boop-docs", "tinygrad/docs", "blackhole-py", "tinygrad/tinygrad"]
  ids: list[int] = []
  for d in dirs:
    for p in sorted((ROOT / d).rglob("*")):
      if p.suffix not in (".md", ".py", ".txt", ".rst") or not p.is_file() or ".venv" in p.parts: continue
      try: text = p.read_text(errors="ignore")
      except OSError: continue
      ids += tok.encode(f"\n\n# {p.relative_to(ROOT)}\n{text}", add_special_tokens=False).ids
      if len(ids) >= n: return ids[:n]
  raise RuntimeError(f"corpus has only {len(ids)} tokens")


# ---- capture kernel arguments per launch (for the DRAM dataflow / fusion analysis) ----
_orig_call = bh.Kernel.__call__
def _call(self, *args, dev=None, cores=None, tag=None, **kw):
  cap = ACTIVE_GRAPH.get()
  if cap is not None:
    d = dev or next(v.device for v in kw.values() if isinstance(v, bh.Buffer))
    g = cap.graphs.setdefault(d, Graph(d, profile=cap.profile))
    bufs = {k: (int(v.addr), int(v.nbytes)) for k, v in kw.items() if hasattr(v, "addr") and hasattr(v, "nbytes") and not v.host}
    hostb = [k for k, v in kw.items() if hasattr(v, "host") and v.host]
    ints = {k: v for k, v in kw.items() if isinstance(v, int)}
    g.__dict__.setdefault("_argbufs", []).append({"bufs": bufs, "host": hostb, "ints": ints, "kernel": self.name})
  return _orig_call(self, *args, dev=dev, cores=cores, tag=tag, **kw)
bh.Kernel.__call__ = _call


def describe(g: Graph) -> list[dict]:
  out = []
  argbufs = g.__dict__.get("_argbufs", [])
  for i, (name, kern, _b, _p, cores) in enumerate(g.launches):
    workers, _ = g.device._launch_layout(cores)
    a = argbufs[i] if i < len(argbufs) else {}
    out.append({"i": i, "name": name, "kernel": kern.name, "workers": len(workers), "prog_bytes": kern.prog_bytes,
                "bufs": a.get("bufs", {}), "ints": a.get("ints", {})})
  return out


def sample_record(s) -> dict:
  return {
      "i": s.index, "name": s.name, "iso_us": s.us, "nworkers": len(s.workers),
      "cyc_mean": float(s.cycles.mean()), "cyc_max": int(s.cycles.max()), "cyc_min": int(s.cycles.min()),
      "cyc_sum": int(s.cycles.sum()), "ev": {k: int(v.sum()) for k, v in s.ev.items()},
      "ev_max": {k: int(v.max()) for k, v in s.ev.items()},
      "dram_rd": s.dram_rd_bytes, "dram_wr": s.dram_wr_bytes,
      "dram_rd_ports": (s.dram["slv_rd_words"].sum(0) * 64).tolist(),
      "noc_rd": s.noc_rd_bytes, "noc_wr": s.noc_wr_bytes, "l1_served": s.l1_served_bytes,
      "noc_rd_max_core": int(s.noc["rd_words"].sum(0).max()) * 64,
      "noc_rd_reqs": int(s.noc["rd_reqs"].sum()), "noc_wr_reqs": int((s.noc["np_wr_reqs"] + s.noc["p_wr_reqs"]).sum()),
      "dram_rd_reqs": int(s.dram["slv_rd_reqs"].sum()),
    }


def counter_records(g: Graph, hc) -> list[dict]:
  from tinybh.counters import step_graph
  return [sample_record(s) for s in step_graph(g, hc)]


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--device", type=int, default=0)
  ap.add_argument("--tp2", type=int, default=None, metavar="PEER")
  ap.add_argument("--slots", type=int, default=32)
  ap.add_argument("--ctx", type=int, default=131072)
  ap.add_argument("--prefill-chunk", type=int, default=512)
  ap.add_argument("--experts", default="bfp4", choices=("bfp4", "bfp8"))
  ap.add_argument("--batches", default="1,2,4,8,16,32")
  ap.add_argument("--contexts", default="512,2048,4096,8192,16384,32768,65536,131072")
  ap.add_argument("--prefill-starts", default="0,2048,8192,16384,32768,65536,130560")
  ap.add_argument("--fill", type=int, default=None, help="tokens of real text to prefill into slot 0 (default: max context)")
  ap.add_argument("--reps", type=int, default=5)
  ap.add_argument("--max-tokens", type=int, default=None, help="cap B * C (default: the KV pool)")
  ap.add_argument("--no-counters", action="store_true")
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  tok = ink.load_tokenizer()
  batches = [int(x) for x in args.batches.split(",")]
  contexts = [int(x) for x in args.contexts.split(",")]
  pstarts = sorted(int(x) for x in args.prefill_starts.split(","))
  P = args.prefill_chunk
  fill = args.fill or min(args.ctx, max(contexts + [s + P for s in pstarts]))

  kw = dict(slots=args.slots, max_ctx=args.ctx, prefill_chunk=P, experts=args.experts, pool_tokens=0)
  if args.tp2 is None:
    devs = [bh.Device(args.device)]
    m = ink.Inkling(devs[0], **kw)
  else:
    from inkling_tp import InklingTP
    devs = [bh.Device(args.device), bh.Device(args.tp2)]
    m = InklingTP(devs, **kw)
  m.profile = True
  ranks = getattr(m, "ranks", [m])
  hcs = None
  if not args.no_counters:
    from tinybh.counters import HwCounters
    hcs = [HwCounters(r.dev) for r in ranks]
  pool = ranks[0].pool_blocks * 32
  if args.max_tokens: pool = min(pool, args.max_tokens)
  meta = {"slots": args.slots, "ctx": args.ctx, "prefill_chunk": P, "experts": args.experts, "pool_tokens": pool,
          "aiclk_mhz": devs[0].aiclk_mhz, "tp": len(devs), "dram_banks": devs[0].dram_banks, "workers": len(devs[0].workers),
          "model": {k: getattr(ink, k) for k in ("H", "KV", "HD", "HT", "WINDOW", "EXPERTS", "TOP_K", "DT", "INTER")},
          "block_bytes": ranks[0].BLOCK_BYTES, "full_keys": [list(k) for k in ranks[0].full_keys], "ring_nblk": ranks[0].ring_nblk,
          "n_layers": ranks[0].n_layers, "sliding": ranks[0].sliding, "vocab": ranks[0].vocab}
  print("meta", meta, flush=True)
  (args.out / "meta.json").write_text(json.dumps(meta))

  def graphs_of(graph, *key):
    """(rank graphs) for a captured step: single Graph, or the per-rank graphs of a MultiGraph."""
    g = graph.capture(*key)
    return list(g.graphs) if hasattr(g, "graphs") else [g]

  def record(tag: str, gs: list[Graph], run, extra: dict):
    t0 = time.time()
    rec = dict(extra, tag=tag, ranks=[])
    walls = []
    for r, g in enumerate(gs):
      rec["ranks"].append({"launches": describe(g)})
    # whole-step timing: all ranks replay together
    accs = [None] * len(gs)
    run(); run()
    for _ in range(args.reps):
      t1 = time.perf_counter(); run(); walls.append(time.perf_counter() - t1)
      for r, g in enumerate(gs):
        us = np.array([e.us for e in g.timings()])
        accs[r] = us if accs[r] is None else accs[r] + us
    rec["wall_ms"] = float(np.mean(walls)) * 1e3
    for r, g in enumerate(gs):
      rec["ranks"][r]["graph_us"] = (accs[r] / args.reps).tolist()
      if hcs is not None and len(gs) == 1:
        rec["ranks"][r]["counters"] = counter_records(g, hcs[r])
    if hcs is not None and len(gs) > 1:
      from tinybh.counters import step_multigraph
      per_rank: list[list[dict]] = [[] for _ in gs]
      for samples in step_multigraph(gs, hcs):
        for r, smp in enumerate(samples): per_rank[r].append(sample_record(smp))
      for r, recs in enumerate(per_rank): rec["ranks"][r]["counters"] = recs
    (args.out / f"{tag}.json").write_text(json.dumps(rec))
    tot = sum(rec["ranks"][0]["graph_us"])
    print(f"{tag}: {tot / 1e3:.2f} ms/step on device, {rec['wall_ms']:.2f} ms wall, {len(gs[0].launches)} launches "
          f"({time.time() - t0:.0f}s)", flush=True)

  tp = len(ranks) > 1
  def prefill_run(slot, pos, chunk, with_head):
    if tp: m.forward_prefill(slot, pos, chunk, with_head=with_head)
    else: m.launch_prefill(slot, pos, chunk, with_head=with_head).wait(120)
  def decode_run(rows):
    if tp: m.decode(rows)
    else: m.launch(rows, prompt=False).wait(60)
  def experts_used(buf) -> int: return int(buf.numpy().reshape(-1).view(np.uint32)[0])
  def decode_experts() -> int:  # decode keeps the last layer's MoE plan resident in L1 (count of active experts first)
    return int.from_bytes(ranks[0].dev.card.read(ranks[0].dev.workers[0], ink.ROUTE_L1, 4), "little")

  # ---- 1. fill slot 0 with real text, profiling prefill chunks on the way ----
  ids = corpus_tokens(tok, max(fill, pool))
  print(f"filling slot 0 with {fill} tokens", flush=True)
  t0, pos = time.time(), 0
  todo = list(pstarts)
  while pos < fill:
    chunk = ids[pos:min(pos + P, fill)]
    if todo and pos >= todo[0]:
      while todo and pos >= todo[0]: todo.pop(0)
      tau = pos + len(chunk) > ranks[0].tau_floor
      for with_head in (False, True):
        prefill_run(0, pos, chunk, with_head)
        gs = graphs_of(m.prefill_step, with_head, tau)
        record(f"prefill_s{pos}{'_head' if with_head else ''}", gs, lambda: prefill_run(0, pos, chunk, with_head),
               {"kind": "prefill", "start": pos, "head": with_head, "tokens": len(chunk),
                "experts_last_layer": experts_used(ranks[0].exp_plan)})
    prefill_run(0, pos, chunk, False)
    pos += len(chunk)
    if pos % (32 * P) == 0: print(f"  {pos} tokens, {pos / (time.time() - t0):.0f} tok/s", flush=True)
  print(f"filled {pos} tokens in {time.time() - t0:.0f}s", flush=True)

  # ---- 2. decode at batch B, context C: B slots each holding a distinct real document of >= C tokens ----
  # The KV pool holds B * C tokens at most (the server's constraint too). Slot s's document is ids[s*L : (s+1)*L] for
  # the current layout's per-slot length L, so slot 0 always keeps its prefix (the fill above) and only slots >= 1 are
  # refilled when a larger batch needs a new layout. Contexts run longest first.
  layout = {"L": fill, "slots": 1}
  def ensure(B: int, C: int):
    if layout["slots"] >= B and layout["L"] >= C: return
    nb = -(-C // 32)
    t1 = time.time()
    for r in ranks:
      for s_ in range(args.slots): r.kv_base[s_] = s_ * nb if s_ < B else 0
    for s_ in range(1, B):
      doc = ids[s_ * C:(s_ + 1) * C]
      for p0 in range(0, C, P): prefill_run(s_, p0, doc[p0:p0 + P], False)
    layout.update(L=C, slots=B)
    print(f"layout: {B} slots x {C} tokens (refilled {(B - 1) * C} tokens in {time.time() - t1:.0f}s)", flush=True)

  for C in sorted(contexts, reverse=True):
    if C > fill: print(f"skip ctx {C}: only {fill} tokens filled"); continue
    want = [B for B in batches if B <= args.slots and (B == 1 or B * C <= pool)]
    for B in batches:
      if B not in want: print(f"skip B={B} ctx={C}: {B * C} tokens > pool {pool}")
    if not want: continue
    ensure(max(want), C)
    for B in want:
      docs = [ids[s_ * layout["L"]:(s_ + 1) * layout["L"]] if s_ else ids for s_ in range(B)]
      rows = [(C - 1, s_, int(docs[s_][C - 1])) for s_ in range(B)]
      decode_run(rows)
      tau = C - 1 >= ranks[0].tau_floor
      gs = graphs_of(m.step, False, tau, ink.decode_tile_rows(False, B))
      record(f"decode_b{B}_c{C}", gs, lambda: decode_run(rows),
             {"kind": "decode", "batch": B, "ctx": C, "experts_last_layer": decode_experts()})
  for d in devs: d.close()


if __name__ == "__main__":
  main()
