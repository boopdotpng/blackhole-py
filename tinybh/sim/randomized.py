import argparse
import hashlib
import json
from functools import cache
from random import Random

import numpy as np

import tinybh as b
from tinybh import dtypes
from tinybh.runtime.abi import WALL_CLOCK_HZ
from tinybh.runtime.sys import visible_cards


@cache
def make(cores):
  @b.kernel(cores=cores)
  def pipeline(x, *, chain, fold, route, depth, root):
    _, n, f = x.tiles
    g = None
    source = 0
    if route == "replica":
      source = b.core.id
    elif route.startswith("all"):
      g = b.core.all.with_root(divmod(root, 10), noc=int(route[-1]))
    elif route.startswith("row"):
      source = b.core.y
      w = b.where(b.core.y < 8, 14, 13)
      g = b.rect(
        0,
        b.core.y,
        w,
        1,
        root=(b.core.y if root else 0, b.core.y),
        noc=int(route[-1]),
      )

    def step(i):
      v = (x[source, i].multicast(depth=depth, to=g) if g else x[source, i].read(depth=depth)).unpack_dst()
      for fn in chain:
        if fn == "silu":
          v = b.silu(v)
        elif fn == "neg":
          v = -v
        elif fn == "sq":
          v = v * v
        elif fn == "add":
          v = v + 0.125
        elif fn == "mul":
          v = v * 0.5
      return v

    if fold:
      y = b.dram.empty((cores, f, 16, 16), dtypes.f32)
      acc = b.zeros((f, 16, 16))
      for i in b.loop(n): acc += step(i)
      y[b.core.id] = acc.pack()
    else:
      y = b.dram.empty((cores, n, f, 16, 16), dtypes.f32)
      for i in b.loop(n):
        y[b.core.id, i] = step(i).pack()
    return y

  return pipeline


def params(r):
  return {
    "chain": tuple(r["chain"]),
    "fold": r["fold"],
    "route": r["route"],
    "depth": r["depth"],
    "root": r["root"],
  }


def lower(r):
  return make(r["cores"]).lower(b.Buffer((r["cores"], r["trips"], r["faces"], 16, 16), dtypes.f32), to="place", **params(r))


def groups(seed, count):
  rng = Random(seed)
  seen = set()
  while len(seen) < count:
    c = rng.choice([1, 8, 16, 48, 64, 112, 138, 138, 138, 138, 138])
    n = rng.choice([3, 5, 6, 7, 9, 10, 14, 18, 20, 22, 28, 30, 36, 40, 52, 56])
    f = rng.choice([1, 2, 4, 8])
    chain = tuple(rng.choices(["silu", "sq", "neg", "add", "mul"], k=rng.randint(1, 4)))
    fold = bool(rng.getrandbits(1))
    key = c, n, f, chain, fold
    if key in seen:
      continue
    seen.add(key)
    root = rng.choice((0, c - 1))
    routes = ["replica"]
    if c > 1:
      routes += ["shared"]
    if c == 138:
      routes += ["all0", "all1", "row0", "row1"]
    variants = [(r, d) for r in routes for d in (1, rng.choice((2, 3, 4)))]
    rng.shuffle(variants)
    yield [
      {
        "cores": c,
        "trips": n,
        "faces": f,
        "op": "random",
        "group": len(seen),
        "seed": seed,
        "chain": chain,
        "fold": fold,
        "root": root,
        "route": r,
        "depth": d,
      }
      for r, d in variants
    ]


def collect(card, out, groups):
  for rows in groups:
    r = rows[0]
    sample = np.random.default_rng(r["group"]).uniform(-0.25, 0.25, (r["trips"], r["faces"], 16, 16)).astype(np.float32)
    host = np.broadcast_to(sample, (r["cores"], *sample.shape)).copy()
    x = b.Buffer.from_numpy(host, layout=b.TILED, device=card)
    reference = None
    for r in rows:
      g = b.CommandGraph()
      y = make(r["cores"]).enqueue(g, x, timed=True, **params(r))
      batch = g.compile()
      times = []
      for i in range(10):
        batch.run(wait=True)
        if i >= 3:
          times.append(round(batch.timings_us()[0][1] * WALL_CLOCK_HZ))
      digest = hashlib.sha256(y.numpy(raw=True)).hexdigest()
      if reference is None:
        reference = digest
      assert digest == reference, r
      print(json.dumps(dict(**r, cycles=times, digest=digest)), file=out, flush=True)
      y.free()
    x.free()
    if r["group"] % 50 == 0:
      print(r["group"], flush=True)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("output")
  ap.add_argument("--count", type=int, default=600)
  ap.add_argument("--seed", type=int, default=712)
  ap.add_argument("--offline", action="store_true")
  args = ap.parse_args()
  cases = groups(args.seed, args.count)
  if args.offline:
    for rows in cases:
      for r in rows:
        lower(r).lower()
  else:
    assert visible_cards()[1] == 1 and not b.VIZ
    with open(args.output, "x") as out:
      card = b.Card(1)
      try:
        assert len(card.workers) == 138
        collect(card, out, cases)
      finally:
        card.close()
