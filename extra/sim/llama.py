import argparse
import json

import numpy as np

import tinybh as b
from tinybh import dtypes
from examples import train_llama3 as t
from tinybh.runtime.abi import WALL_CLOCK_HZ
from tinybh.runtime.card import visible_cards


def cases():
  for n in (
    8,
    16,
    32,
    48,
    64,
    96,
    112,
    128,
    140,
    160,
    192,
    224,
    256,
    288,
    320,
    352,
    384,
    416,
    448,
    480,
    544,
    576,
  ):
    for g in (4, 8, 12, 16, 24, 32, 48, 64, 96, 128):
      for op in ("swiglu_bwd", "swiglu_fwd", "rms", "rms_saved"):
        if op.startswith("rms") and g > 64:
          continue
        yield {"op": op, "tiles": n, "groups": g}
  for bs in (1, 2, 3, 4, 6, 8, 12, 14, 15, 17, 18, 20):
    for st in (8, 16, 24, 32, 48, 64):
      if bs * st == 512:
        continue
      for heads in (8, 16, 32):
        yield {"op": "rope", "tiles": bs * st, "groups": heads, "seq": st}


def params(r):
  n, g, op = r["tiles"], r["groups"], r["op"]
  if op == "rope":
    st = r["seq"]
    args = [b.Buffer((n // st, st, g, 2, 2, 16, 16), dtypes.bf16)] + [b.Buffer((st, 2, 16, 16), dtypes.f32)] * 2
    return b.kernel(t.rope, cores=min(140, n * g)), args, {}
  if op.startswith("rms"):
    args = [b.Buffer((n, g, 4, 16, 16), dtypes.f32), b.Buffer((g, 4, 1, 16), dtypes.f32)]
    return (
      b.kernel(t.rmsnorm_fwd, cores=min(140, n), save_transpose=op == "rms_saved", eps=1e-5),
      args,
      {},
    )
  k = t.swiglu_bwd if op == "swiglu_bwd" else t.swiglu_fwd
  return (
    b.kernel(k, cores=min(140, n * g)),
    [b.Buffer((n, g, 4, 16, 16), dtypes.bf16)] * (3 if op == "swiglu_bwd" else 2),
    {},
  )


def lower(r):
  k, args, kw = params(r)
  return k.lower(*args, **kw, to="place")


def collect(card, out):
  buffers = [card.alloc_dram(160 << 20) for _ in range(3)]
  for i, buf in enumerate(buffers):
    card.copy_host(True, buf.addr, np.full(buf.nbytes // 4, 0.25 + i / 16, np.float32))
  for idx, r in enumerate(cases()):
    k, args, kw = params(r)
    graph = b.Queue()
    args = [x.replace(mem=mem.view(0, x.nbytes)) for x, mem in zip(args, buffers)]
    y = k.enqueue(graph, *args, **kw, timed=True)
    batch = graph.compile()
    ts = []
    for j in range(9):
      batch.run(wait=True)
      if j >= 2:
        ts.append(round(batch.timings_us()[0][1] * WALL_CLOCK_HZ))
    for a in y if isinstance(y, tuple) else (y,):
      a.free()
    print(json.dumps(dict(**r, cycles=ts)), file=out, flush=True)
    if idx % 150 == 0:
      print(idx, flush=True)
  for buf in buffers:
    buf.free()


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("output")
  args = ap.parse_args()
  from tinybh.helpers import VIZ
  assert visible_cards()[1] == 1 and not VIZ
  with open(args.output, "x") as f:
    card = b.runtime.Card(1)
    try:
      assert len(card.workers) == 140
      collect(card, f)
    finally:
      card.close()
