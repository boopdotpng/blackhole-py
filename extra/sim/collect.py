import argparse
import hashlib
import json
from functools import cache

import numpy as np

import tinybh as b
from tinybh import dtypes
from tinybh.runtime.abi import WALL_CLOCK_HZ
from tinybh.runtime.card import visible_cards


@cache
def pipeline(cores):
  @b.kernel(cores=cores)
  def stream(graph, x, *, depth, op):
    _, trips, faces = x.tiles

    def read(i):
      return x[graph.core.id, i].read(depth=depth)

    if op == "sum":
      acc = b.zeros((faces, 16, 16))
      for i, state in graph.loop(trips, carry=dict(acc=acc)): state.next(acc=state.acc + read(i))
      acc = state.acc
      if cores != 1: return store(graph, acc, cores, faces)
      value = acc.pack()
      result = graph.dram(value)
      result[...] = value
      return result
    if op in ("serial", "prefetch", "live"):
      y, z = graph.dram(x), graph.dram(x)
      for i in graph.loop(trips):
        a = x[graph.core.id, i].read(depth=depth)
        if op != "serial":
          w = x[graph.core.id, trips - 1 - i].read(depth=depth)
        first = -a
        if op == "live":
          second = -w
        y[graph.core.id, i] = first.pack()
        if op == "serial":
          w = x[graph.core.id, trips - 1 - i].read(depth=depth)
        if op != "live":
          second = -w
        z[graph.core.id, i] = second.pack()
      return y, z
    y = graph.dram(x)
    for i in graph.loop(trips):
      v = read(i)
      if op == "neg":
        v = -v
      if op == "silu":
        v = v.silu()
      if op == "square":
        v = v * v
      y[graph.core.id, i] = v.pack()
    return y

  return stream


def store(graph, acc, cores, faces):
  y = graph.dram((cores, faces, 16, 16), dtypes.f32)
  y[graph.core.id] = acc.pack()
  return y


def cases(dual=False, validation=False):
  for cores in (32, 96) if validation else (1, 16, 64, 140):
    for trips in (12, 24, 48) if validation else (4, 8, 16, 32, 64):
      for faces in (1, 2, 4, 8):
        for op in ("serial", "prefetch", "live") if dual else ("sum", "copy", "neg", "square", "silu"):
          for depth in (1, 2, 3, 4):
            yield {
              "cores": cores,
              "trips": trips,
              "faces": faces,
              "op": op,
              "depth": depth,
            }


def lower(case):
  c, n, f = (case[k] for k in ("cores", "trips", "faces"))
  return pipeline(c).specialize(depth=case["depth"], op=case["op"]).lower(b.Buffer((c, n, f, 16, 16), dtypes.f32), to="place")


def collect(card, out, smoke, dual, validation):
  x = prev = None
  for index, case in enumerate(cases(dual, validation)):
    c, n, f = (case[k] for k in ("cores", "trips", "faces"))
    if smoke and (n not in (8, 12) or f != 4):
      continue
    if prev != (c, n, f):
      if x is not None:
        x.free()
      host = np.random.default_rng(42).uniform(-0.5, 0.5, (c, n, f, 16, 16)).astype(np.float32)
      x = b.Buffer.from_numpy(host, layout=b.TILED, device=card)
      prev = c, n, f
    g = b.Queue()
    y = pipeline(c).specialize(depth=case["depth"], op=case["op"]).enqueue(g, x, timed=True)
    batch = g.compile()
    times = []
    for i in range(12):
      batch.run(wait=True)
      if i >= 3:
        times.append(round(batch.timings_us()[0][1] * WALL_CLOCK_HZ))
    results = y if isinstance(y, tuple) else (y,)
    h = hashlib.sha256()
    for a in results:
      h.update(a.numpy(raw=True))
    digest = h.hexdigest()
    if case["depth"] == 1 and (not dual or case["op"] == "serial"):
      reference = digest
    assert digest == reference, case
    print(json.dumps(dict(**case, cycles=times, digest=digest)), file=out, flush=True)
    if index % 100 == 0:
      print(index, case, np.median(times), flush=True)
    for a in results:
      a.free()
  if x is not None:
    x.free()


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("output")
  ap.add_argument("--smoke", action="store_true")
  ap.add_argument("--dual", action="store_true")
  ap.add_argument("--validation", action="store_true")
  args = ap.parse_args()
  from tinybh.helpers import VIZ
  assert visible_cards()[1] == 1 and not VIZ
  with open(args.output, "x") as out:
    card = b.runtime.Card(1)
    try:
      assert len(card.workers) == 140
      collect(card, out, args.smoke, args.dual, args.validation)
    finally:
      card.close()
