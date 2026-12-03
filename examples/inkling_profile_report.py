"""Tables and per-kernel bottleneck classification from examples/inkling_profile.py output.

  python examples/inkling_profile_report.py prof/tp1 > tables.md
"""
from __future__ import annotations

import collections
import json
import math
import re
import sys
from pathlib import Path

DRAM_PEAK = 512e9      # p150a GDDR6, 8 banks
DRAM_PRACTICAL = 480e9  # best sustained read rate seen in these runs (lm_head ~486 GB/s)


def load(d: Path):
  meta = json.loads((d / "meta.json").read_text())
  runs = {}
  for p in sorted(d.glob("*.json")):
    if p.name == "meta.json": continue
    r = json.loads(p.read_text())
    runs[r["tag"]] = r
  return meta, runs


def op(name: str) -> str:
  """Group launch names into ops (drop per-layer variants that don't change the kernel)."""
  return name


def experts_touched(rows: int, E: int, K: int) -> float:
  return E * (1 - (1 - K / E) ** rows)


def ideal_bytes(meta, run, L, rank=0) -> float | None:
  """Minimum DRAM bytes a launch must move (weights it uses once, KV it attends over once); None if not modeled."""
  m, bb = meta["model"], meta["block_bytes"]  # bb: one 32-token block of one K or V cache on this card
  b, ints, name = L["bufs"], L["ints"], L["name"]
  kind = run["kind"]
  rows = run.get("batch", 1) if kind == "decode" else run.get("tokens", 512)
  pos = run["ctx"] - 1 if kind == "decode" else run["start"] + run.get("tokens", 512) - 1
  def nb(k): return b[k][1] if k in b else 0
  if "embed" in name: return None
  if "attn" in name and "mix" not in name and ("fused" in name or name.startswith("pf:attn_")):
    sliding = bool(ints.get("sliding", 0))
    toks = pos + 1
    if sliding: toks = min(toks, m["WINDOW"] + (run.get("tokens", 0) if kind == "prefill" else 32))
    blocks = math.ceil(toks / 32)
    seqs = rows if kind == "decode" else 1
    return seqs * blocks * 2 * bb
  if "moe_w13" in name or "moe_w2" in name:
    key = "w13" if "w13" in name else "w2"
    toks = rows if kind == "decode" else run.get("tokens", 512)
    return nb(key) * experts_touched(toks, m["EXPERTS"], m["TOP_K"]) / m["EXPERTS"]
  for k in ("weights", "wq", "w13", "w2"):
    if k in b:
      tot = sum(nb(x) for x in ("weights", "wq", "wk", "wv") if x in b)
      return tot
  if "kv_conv_hn" in name or "conv_hn" in name:
    return nb("wk") + nb("wv") + nb("weights")
  return None


def classify(t_us, dram, ideal, fpu, sfpu, active, workers, mathbusy) -> list[str]:
  tags = []
  bw = dram / (t_us * 1e-6) if t_us else 0
  if ideal and dram > 1.5 * ideal and dram - ideal > 2e6: tags.append(f"dup-fetch x{dram / ideal:.1f}")
  if bw >= 0.7 * DRAM_PRACTICAL: tags.append("DRAM-bound")
  if fpu >= 0.5: tags.append("FPU-bound")
  if sfpu >= 0.5: tags.append("SFPU-bound")
  if active < 0.6: tags.append(f"imbalanced ({active:.0%} active)")
  if not tags or (tags and all(t.startswith("imbalanced") or t.startswith("dup") for t in tags) and bw < 0.5 * DRAM_PRACTICAL):
    if max(fpu, sfpu) < 0.3 and bw < 0.5 * DRAM_PRACTICAL: tags.append("latency/sync-bound")
    elif not tags: tags.append("mixed")
  return tags


def per_op(meta, run, rank=0):
  R = run["ranks"][rank]
  L, g, C = R["launches"], R["graph_us"], R.get("counters")
  mhz = meta["aiclk_mhz"]
  agg = collections.OrderedDict()
  for i, (l, us) in enumerate(zip(L, g)):
    k = op(l["name"])
    a = agg.setdefault(k, collections.Counter())
    a["n"] += 1; a["us"] += us
    idl = ideal_bytes(meta, run, l, rank)
    if idl is not None: a["ideal"] += idl; a["has_ideal"] = 1
    if C:
      c = C[i]
      a["iso"] += c["iso_us"]; a["dram_rd"] += c["dram_rd"]; a["dram_wr"] += c["dram_wr"]; a["noc_rd"] += c["noc_rd"]
      a["noc_wr"] += c["noc_wr"]; a["l1_served"] += c["l1_served"]
      for e, v in c["ev"].items(): a["ev_" + e] += v
      a["cyc"] += c["cyc_sum"]; a["cycmax"] += c["cyc_max"]; a["w"] += c["nworkers"]
      a["kcyc_w"] += us * mhz * c["nworkers"]
  rows = []
  tot = sum(g)
  for k, a in agg.items():
    cyc = max(1, a["cyc"])
    r = dict(name=k, n=a["n"], us=a["us"], pct=100 * a["us"] / tot, per=a["us"] / a["n"])
    if C:
      r.update(dram=a["dram_rd"] + a["dram_wr"], dram_rd=a["dram_rd"], dram_wr=a["dram_wr"], noc_rd=a["noc_rd"],
               l1_served=a["l1_served"],
               bw=(a["dram_rd"] + a["dram_wr"]) / (a["us"] * 1e-6) / 1e9,
               fpu=a["ev_fpu"] / cyc, sfpu=a["ev_sfpu"] / cyc, unpack=a["ev_unpack0_busy"] / cyc,
               pack=a["ev_pack_busy"] / cyc, active=a["cyc"] / max(1, a["kcyc_w"]),
               imb=a["cycmax"] / max(1, a["cyc"] / max(1, a["w"])) if a["w"] else 1,
               workers=a["w"] / a["n"],
               wait_sem=(a["ev_wait_sem_t0"] + a["ev_wait_sem_t1"] + a["ev_wait_sem_t2"]) / cyc / 3,
               wait_src=(a["ev_wait_srca_valid"] + a["ev_wait_srcb_valid"]) / cyc,
               t1_stall=a["ev_stall_t1"] / cyc, mathinst=a["ev_math_instr_started"])
      r["ideal"] = a["ideal"] if a["has_ideal"] else None
      r["tags"] = classify(a["us"], r["dram"], r["ideal"], r["fpu"], r["sfpu"], r["active"], r["workers"], 0)
    rows.append(r)
  rows.sort(key=lambda r: -r["us"])
  return rows, tot


def fmt_bytes(b):
  if b is None: return "-"
  return f"{b / 1e6:.1f}"


def op_table(meta, run, rank=0, top=25) -> str:
  rows, tot = per_op(meta, run, rank)
  out = ["| kernel | calls | ms/step | % | µs/call | DRAM GB/s | DRAM MB/call | ideal MB/call | FPU | SFPU | unpack | active | verdict |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
  for r in rows[:top]:
    if "dram" not in r:
      out.append(f"| `{r['name']}` | {r['n']} | {r['us'] / 1e3:.2f} | {r['pct']:.1f} | {r['per']:.1f} | | | | | | | | |")
      continue
    ideal = fmt_bytes(r["ideal"] / r["n"]) if r["ideal"] is not None else "-"
    out.append(f"| `{r['name']}` | {r['n']} | {r['us'] / 1e3:.2f} | {r['pct']:.1f} | {r['per']:.1f} | {r['bw']:.0f} | "
               f"{r['dram'] / r['n'] / 1e6:.1f} | {ideal} | {r['fpu']:.0%} | {r['sfpu']:.0%} | {r['unpack']:.0%} | "
               f"{r['active']:.0%} | {', '.join(r['tags'])} |")
  out.append(f"| **total** | {sum(r['n'] for r in rows)} | **{tot / 1e3:.2f}** | | | | | | | | | | |")
  return "\n".join(out)


def main():
  d = Path(sys.argv[1])
  meta, runs = load(d)
  print(f"# {d}\n\nmeta: `{json.dumps({k: meta[k] for k in ('slots', 'ctx', 'prefill_chunk', 'experts', 'pool_tokens', 'aiclk_mhz', 'tp')})}`\n")
  dec = {(r["batch"], r["ctx"]): r for r in runs.values() if r["kind"] == "decode"}
  pre = {(r["start"], r["head"]): r for r in runs.values() if r["kind"] == "prefill"}
  bs = sorted({b for b, _ in dec}); cs = sorted({c for _, c in dec})
  print("## Decode step time (ms) / throughput (tok/s)\n")
  print("| ctx \\ batch | " + " | ".join(str(b) for b in bs) + " |")
  print("|---|" + "---:|" * len(bs))
  for c in cs:
    cells = []
    for b in bs:
      r = dec.get((b, c))
      if r is None: cells.append("—"); continue
      ms = sum(r["ranks"][0]["graph_us"]) / 1e3
      cells.append(f"{ms:.1f} / {b / ms * 1e3:.0f}")
    print(f"| {c} | " + " | ".join(cells) + " |")
  print("\n## Prefill chunk time\n")
  print("| start | chunk ms | tok/s | with LM head ms |")
  print("|---:|---:|---:|---:|")
  for s in sorted({s for s, _ in pre}):
    a, h = pre.get((s, False)), pre.get((s, True))
    ms = sum(a["ranks"][0]["graph_us"]) / 1e3 if a else float("nan")
    hm = sum(h["ranks"][0]["graph_us"]) / 1e3 if h else float("nan")
    print(f"| {s} | {ms:.1f} | {a['tokens'] / ms * 1e3 if a else 0:.0f} | {hm:.1f} |")
  print("\n## Where the time goes, by bottleneck class (ms/step)\n")
  print("Each kernel (summed over its calls in a step) gets its first verdict. `roofline` = the step's measured DRAM bytes / 480 GB/s.\n")
  print("| config | step ms | DRAM GB/step | roofline ms | DRAM-bound | dup-fetch | FPU/SFPU-bound | imbalanced | latency/sync | mixed | experts (last layer) |")
  print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
  order = sorted(runs.values(), key=lambda r: (r["kind"] != "decode", r.get("ctx", 0), r.get("batch", 0), r.get("start", 0), r.get("head", False)))
  for r in order:
    if not r["ranks"][0].get("counters"): continue
    rows_, tot_ = per_op(meta, r)
    buckets = collections.Counter()
    for x in rows_:
      t = x["tags"][0]
      key = ("dup-fetch" if t.startswith("dup") else "imbalanced" if t.startswith("imbalanced") else
             "FPU/SFPU-bound" if t in ("FPU-bound", "SFPU-bound") else t)
      buckets[key] += x["us"] / 1e3
    db = sum(x["dram"] for x in rows_)
    print(f"| {r['tag']} | {tot_ / 1e3:.1f} | {db / 1e9:.2f} | {db / DRAM_PRACTICAL * 1e3:.1f} | " +
          " | ".join(f"{buckets[k]:.1f}" for k in ("DRAM-bound", "dup-fetch", "FPU/SFPU-bound", "imbalanced", "latency/sync-bound", "mixed")) +
          f" | {r.get('experts_last_layer', '-')} |")
  # kernel scaling tables
  def scaling(title, keys, label, getrun):
    names = collections.Counter()
    for k in keys:
      r = getrun(k)
      if r:
        for row in per_op(meta, r)[0][:12]: names[row["name"]] += row["us"]
    top = [n for n, _ in names.most_common(14)]
    print(f"\n## {title} (ms/step per kernel)\n")
    print(f"| kernel | " + " | ".join(f"{label}{k}" for k in keys) + " |")
    print("|---|" + "---:|" * len(keys))
    tabs = {k: {row["name"]: row for row in per_op(meta, getrun(k))[0]} for k in keys if getrun(k)}
    for n in top:
      print(f"| `{n}` | " + " | ".join(f"{tabs[k][n]['us'] / 1e3:.2f}" if k in tabs and n in tabs[k] else "-" for k in keys) + " |")
    print("| **total** | " + " | ".join(f"**{sum(r['us'] for r in tabs[k].values()) / 1e3:.2f}**" if k in tabs else "-" for k in keys) + " |")
  c0 = 2048 if 2048 in cs else cs[0]
  scaling(f"Decode vs batch at ctx {c0}", [b for b in bs if (b, c0) in dec], "B=", lambda b: dec.get((b, c0)))
  scaling("Decode vs context at batch 1", [c for c in cs if (1, c) in dec], "c=", lambda c: dec.get((1, c)))
  scaling("Prefill chunk vs start position", sorted({s for s, h in pre if not h}), "s=", lambda s: pre.get((s, False)))
  for tag in sorted(runs, key=lambda t: (runs[t]["kind"], runs[t].get("batch", 0), runs[t].get("ctx", 0), runs[t].get("start", 0))):
    r = runs[tag]
    print(f"\n## {tag}\n")
    print(op_table(meta, r, 0, top=40))
    if meta.get("tp", 1) > 1:
      print(f"\nrank 1:\n")
      print(op_table(meta, r, 1, top=40))


if __name__ == "__main__":
  main()
