"""Gated DeltaNet decode. Run python3 -m examples.gdn --check under the device lock."""
import argparse

import numpy as np

from tinybh import Buffer, TILED, cols, core, dram, exp, dtypes, log, loop, rsqrt, sigmoid, where
from tinybh.compiler.dsl import kernel


def normalize(x):
  v = x.read().unpack_dst()
  return (v * rsqrt((v * v).sum() + 1e-6)).bcast(row=0).pack()


def dot(state, weights):
  products = state * weights
  return sum(products).sum(over=cols)


@kernel(cores=16)
def gdn_step_sfpu(state: dram((16, 4, 4, 16, 16), dtypes.f32), q: dram((16, 4, 1, 16), dtypes.f32), k: dram((16, 4, 1, 16), dtypes.f32),
                  v: dram((16, 4, 16, 16), dtypes.f32), gates: dram((16, 1, 16), dtypes.f32)):
  """One head per worker. Each state block holds 16 value rows by 64 keys."""
  h = core.id
  next_state, out = dram.empty(state), dram.empty(v)
  q, k = normalize(q[h]), normalize(k[h])
  gate = gates[h].read().unpack_dst()
  z, a, b = (gate.bcast(col=i) for i in range(3))
  decay = exp(-exp(a) * where(z > 20., z, log(1. + exp(z)))).bcast(row=0)
  beta = sigmoid(b).bcast(row=0)

  for j in loop(4):
    old = state[h, j].read().unpack_dst() * decay
    kd = k.unpack_dst()
    pred = dot(old, kd)
    delta = beta * (v[h, j].read().unpack_dst() - pred)
    new = old + delta * kd
    next_state[h, j] = new.pack()
    out[h, j] = dot(new, q.unpack_dst()).pack()
  return next_state, out


def check(device=0):
  rng = np.random.default_rng(19)
  def normal(*shape): return rng.standard_normal(shape, dtype=np.float32)
  def upload(x): return Buffer.from_numpy(x, layout=TILED, device=device)

  state = normal(16, 64, 64) / 8
  s = Buffer.from_numpy(state, tilize=True, device=device).view(16, 4, 4, 16, 16)
  for _ in range(3):
    q, k, v, gates = normal(16, 64), normal(16, 64), normal(16, 64), normal(16, 1, 16)
    vectors = [upload(x.reshape(16, 4, 1, 16)) for x in (q, k)]
    values = upload(np.repeat(v.reshape(16, 4, 16, 1), 16, axis=3))
    previous, before = s, s.numpy()
    s, result = gdn_step_sfpu(s, *vectors, values, upload(gates))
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
  else: gdn_step_sfpu.explain()
