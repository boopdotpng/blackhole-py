"""Gated DeltaNet decode. Run python3 -m examples.gdn --check under the device lock."""
import argparse

import numpy as np

import tinybh as bh

CORES = 64
SPECS = tuple(bh.Buffer(shape) for shape in ((16, 4, 4, 16, 16), (16, 4, 1, 16), (16, 4, 1, 16), (16, 4, 16, 16), (16, 1, 16)))


def gdn_step_sfpu(g, state, q, k, v, gates):
  """Split each head's 64 value rows over one, two or four workers. Each row spans four key faces."""
  if g.core.count not in (16, 32, 64): raise ValueError("expected 16, 32 or 64 GDN workers")
  if any(x.shape != s.shape or x.dtype != s.dtype for x, s in zip((state, q, k, v, gates), SPECS)):
    raise ValueError("expected tiled FP32 state, q, k, v and gates for 16 heads of width 64")
  blocks = 64 // g.core.count
  start = g.core.id * blocks
  h = start // 4
  next_state, out = g.dram(state), g.dram(v)

  def normalize(x):
    return (x * ((x * x).sum() + 1e-6).rsqrt()).bcast(row=0)

  def dot(x, weights):
    # A single block can fuse the four products into the sum. A staged vector favors one wide unpack.
    products = (a * b for a, b in zip(x, weights)) if blocks == 1 else x * weights
    return sum(products).sum(over=bh.cols)

  # Stage the vectors in L1 only when reused. Load q after the state write to avoid spilling four faces of old state.
  k = normalize(k[h].read())
  if blocks > 1: k, q = k.pack(), normalize(q[h].read()).pack()
  gate = gates[h].read()
  z, a, b = (gate.bcast(col=i) for i in range(3))
  decay = (-a.exp() * (z > 20.).where(z, (1. + z.exp()).log())).exp().bcast(row=0)
  beta = b.sigmoid().bcast(row=0)

  for i in g.loop(blocks) if blocks > 1 else (0,):
    block = start + i
    index = block // 4, block % 4
    old = state[index].read() * decay
    delta = beta * (v[index].read() - dot(old, k))
    new = old + delta * k
    next_state[index] = new
    out[index] = dot(new, g.eval(q) if blocks > 1 else normalize(q[h].read()))
  return next_state, out


def check(device=0):
  rng = np.random.default_rng(19)
  def normal(*shape): return rng.standard_normal(shape, dtype=np.float32)
  def upload(x): return bh.Buffer.from_numpy(x, layout=bh.TILED, device=device)

  state = normal(16, 64, 64) / 8
  s = bh.Buffer.from_numpy(state, tilize=True, device=device).view(16, 4, 4, 16, 16)
  step = bh.kernel(gdn_step_sfpu, cores=CORES)
  for _ in range(3):
    q, k, v, gates = normal(16, 64), normal(16, 64), normal(16, 64), normal(16, 1, 16)
    vectors = [upload(x.reshape(16, 4, 1, 16)) for x in (q, k)]
    values = upload(np.repeat(v.reshape(16, 4, 16, 1), 16, axis=3))
    previous, before = s, s.numpy()
    s, result = step(s, *vectors, values, upload(gates))
    np.testing.assert_array_equal(previous.numpy(), before)

    q, k = (x / np.sqrt((x * x).sum(1, keepdims=True) + 1e-6) for x in (q, k))
    z, a, b = gates[:, :, :3].transpose(2, 0, 1)
    state *= np.exp(-np.exp(a) * np.logaddexp(z, 0))[:, :, None]
    delta = (v - (state * k[:, None]).sum(2)) / (1 + np.exp(-b))
    state += delta[:, :, None] * k[:, None]
    out = (state * q[:, None]).sum(2)
    for name, got, want in (("state", s.view(16, 64, 64).numpy(), state), ("output", result.numpy(raw=True).reshape(16, 64, 16), out[:, :, None])):
      ref = np.broadcast_to(want, got.shape)
      rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
      print(f"{name} relative L2 error {rel:.3g}")
      assert rel < 1e-4, name


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--check", action="store_true")
  if parser.parse_args().check: check()
  else: bh.kernel(gdn_step_sfpu, cores=CORES).explain(*SPECS)
