"""Gated DeltaNet decode. Run python3 -m examples.gdn --check under the device lock."""
import argparse

import numpy as np

from tinybh import Buffer, Row, TILED, Tile, cols, core, dram, exp, f32, kernel, log, loop, noc, pack, rows, rsqrt, sfpu, sigmoid, unpack, where


def normalize(x):
  v = unpack.dst(noc.read(x))
  return pack((v * rsqrt(sfpu.sum(v * v) + 1e-6)).bcast(rows))


def dot(state, weights):
  products = state * weights
  return sfpu.sum(sum(products), over=cols)


@kernel(cores=16)
def gdn_step_sfpu(state: Tile[f32, 16, 4, 4], q: Row[f32, 16, 4], k: Row[f32, 16, 4],
                  v: Tile[f32, 16, 4], gates: Row[f32, 16]):
  """One head per worker. Each state block holds 16 value rows by 64 keys."""
  h = core.id
  next_state, out = dram.alloc(state), dram.alloc(v)
  q, k = normalize(q[h]), normalize(k[h])
  gate = unpack.dst(noc.read(gates[h]))
  z, a, b = (gate.elem[i] for i in range(3))
  decay = exp(-exp(a) * where(z > 20., z, log(1. + exp(z)))).bcast(rows)
  beta = sigmoid(b).bcast(rows)

  for j in loop(4):
    old = unpack.dst(noc.read(state[h, j])) * decay
    kd = unpack.dst(k)
    pred = dot(old, kd)
    delta = beta * (unpack.dst(noc.read(v[h, j])) - pred)
    new = old + delta * kd
    next_state[h, j] = pack(new)
    out[h, j] = pack(dot(new, unpack.dst(q)))
  return next_state, out


def check(device=0):
  rng = np.random.default_rng(19)
  def normal(*shape): return rng.standard_normal(shape, dtype=np.float32)
  def upload(x): return Buffer.from_numpy(x, layout=TILED, device=device)

  state = normal(16, 64, 64) / 8
  s = Buffer.from_numpy(state, tilize=True, device=device)
  for _ in range(3):
    q, k, v, gates = normal(16, 64), normal(16, 64), normal(16, 64), normal(16, 1, 16)
    vectors = [Buffer.from_numpy(x, face=1, tilize=True, device=device) for x in (q, k)]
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
    for name, got, want in (("state", s.numpy(), state), ("output", result.numpy(raw=True).reshape(16, 64, 16), out[:, :, None])):
      ref = np.broadcast_to(want, got.shape)
      rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
      print(f"{name} relative L2 error {rel:.3g}")
      assert rel < 1e-4, name


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--check", action="store_true")
  if parser.parse_args().check: check()
  else: gdn_step_sfpu.explain()
