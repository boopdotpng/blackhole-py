import argparse
import hashlib
import json
from functools import cache

import numpy as np

import tinybh as b
from tinybh import dtypes
from tinybh.runtime.abi import WALL_CLOCK_HZ
from tinybh.runtime.sys import visible_cards


@cache
def pipeline(cores):
  @b.kernel(cores=cores)
  def stream(x, *, depth, op):
    _, trips, faces = x.tiles

    def read(i):
      return x[b.core.id, i].read(depth=depth).unpack_dst()

    if op == "sum":
      acc = b.zeros((faces, 16, 16))
      for i in b.loop(trips): acc += read(i)
      if cores != 1: return store(acc, cores, faces)
      value = acc.pack()
      result = b.dram.empty(value)
      result[...] = value
      return result
    if op in ("serial", "prefetch", "live"):
      y, z = b.dram.empty(x), b.dram.empty(x)
      for i in b.loop(trips):
        a = x[b.core.id, i].read(depth=depth)
        if op != "serial":
          w = x[b.core.id, trips - 1 - i].read(depth=depth)
        first = -a.unpack_dst()
        if op == "live":
          second = -w.unpack_dst()
        y[b.core.id, i] = first.pack()
        if op == "serial":
          w = x[b.core.id, trips - 1 - i].read(depth=depth)
        if op != "live":
          second = -w.unpack_dst()
        z[b.core.id, i] = second.pack()
      return y, z
    y = b.dram.empty(x)
    for i in b.loop(trips):
      v = read(i)
      if op == "neg":
        v = -v
      if op == "silu":
        v = b.silu(v)
      if op == "square":
        v = v * v
      y[b.core.id, i] = v.pack()
    return y

  return stream


def store(acc, cores, faces):
  y = b.dram.empty((cores, faces, 16, 16), dtypes.f32)
  y[b.core.id] = acc.pack()
  return y


def cases(dual=False, validation=False):
  for cores in (32, 96) if validation else (1, 16, 64, 138):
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
  return pipeline(c).lower(b.Buffer((c, n, f, 16, 16), dtypes.f32), depth=case["depth"], op=case["op"], to="place")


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
    g = b.CommandGraph()
    y = pipeline(c).enqueue(g, x, depth=case["depth"], op=case["op"], timed=True)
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
  assert visible_cards()[1] == 1 and not b.VIZ
  with open(args.output, "x") as out:
    card = b.Card(1)
    try:
      assert len(card.workers) == 138
      collect(card, out, args.smoke, args.dual, args.validation)
    finally:
      card.close()
