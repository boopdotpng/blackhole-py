"""Inspect v4 functional SSA compiler passes, 5-RISC KPN channels, L1/Dst layout, and Blackhole VIZ.

Run `python3 -m examples.inspect_ir` to print the pass summary & KPN channels,
`python3 -m examples.inspect_ir --html /tmp/bh_viz.html` to export a standalone Blackhole VIZ report,
or `python3 -m examples.inspect_ir --serve` to open the live Blackhole VIZ HUD.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from examples.activate import activate, sum_exp
from examples.fold_matmul import matmul
from examples.online_softmax import attention, online_softmax
from examples.two_products import two_products
from tinybh import Buffer, Context, f32
from tinybh.tools import viz


def build_sample_trace():
  viz.reset()
  with Context(VIZ=1):
    two_products.lower()
    activate.lower(n=11)
    sum_exp.lower(Buffer((1, 7), f32, face=1, valid=(1, 100)))
    matmul.lower(k=8)
    online_softmax.lower(n=8)
    attention.lower(n=8)
  return {"version": 3, "level": 1, "kernels": dict(viz._KERNELS), "events": list(viz._EVENTS), "markers": list(viz._MARKERS)}


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--html", type=Path, help="write standalone Blackhole VIZ HTML report")
  p.add_argument("--serve", action="store_true", help="serve Blackhole VIZ HUD on localhost")
  p.add_argument("--port", type=int, default=8000)
  args = p.parse_args()

  data = build_sample_trace()
  if args.html:
    args.html.write_text(viz.render_html(data), encoding="utf-8")
    print(f"wrote {args.html}")
    return
  if args.serve:
    path = Path("/tmp/tinybh_inspect_viz.pkl")
    viz.save(path, level=1)
    viz.serve(path, port=args.port)
    return
  rows = viz._group_rows(data)
  print(viz.render_overview(rows))
  print()
  for row in rows[:2]:
    print(viz.render_detail(row, stage="place", show_mem=True, show_kpn=True))
    print("=" * 72)


if __name__ == "__main__":
  main()
