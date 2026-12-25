"""Gated DeltaNet decode on Blackhole. Run with --check under the device lock for a NumPy comparison."""
import argparse
import numpy as np
from tinybh import (Broadcast, Mut, Row, Tensor, Tile, cols, core, dst, exp, f32, kernel, l1, log, loop, noc,
                    pack, rsqrt, sfpu, sigmoid, unpack, where)

def softplus(x): return where(x > 20., x, log(1. + exp(x)))

@kernel(cores=16)
def gdn_step_sfpu(S: Mut[Tile[f32, 16, 4, 4]], q_in: Row[f32, 16, 4], k_in: Row[f32, 16, 4],
                  v_in: Tile[f32, 16, 4], gates: Row[f32, 16], o_out: Mut[Tile[f32, 16, 4]]):
  """1 head/core, Dk=64 (4 tiles), Dv=64 (4 tiles). Native SFPU FP32 throughout."""
  h = core.id
  q = unpack.dst(noc.read(q_in[h]))
  k = unpack.dst(noc.read(k_in[h]))
  gl = noc.read(gates[h])

  # L2-normalize q and k, broadcast across 16 v-rows once into L1 (4 KiB each)
  qn = q * rsqrt(sfpu.sum(q * q, over=all) + 1e-6)
  kn = k * rsqrt(sfpu.sum(k * k, over=all) + 1e-6)
  kb, qb = l1.alloc(Tile[f32, 4]), l1.alloc(Tile[f32, 4])
  for ki in range(4):
    pack(kn[ki].bcast(Broadcast.ROW), to=kb[ki])
    pack(qn[ki].bcast(Broadcast.ROW), to=qb[ki])

  # Compute each head's gates once, then reuse their broadcasts.
  decay = exp(-exp(gl.elem[1]) * softplus(gl.elem[0])).bcast(Broadcast.ROW)
  beta = sigmoid(gl.elem[2]).bcast(Broadcast.ROW)

  for vi in loop(4):
    st = unpack.dst(noc.read(S[h, vi], stages=2))      # 4 FP32 faces in Dst (16_v x 64_k)
    v = unpack.dst(noc.read(v_in[h, vi], stages=2))
    st *= decay                                        # S <- g * S

    # v_pred = S @ k  (Dst-backed accumulator + native SFPU column reduction)
    vp_acc = dst.alloc(Tile[f32])
    for ki in range(4): vp_acc += st[ki] * unpack.dst(kb[ki])
    v_pred = sfpu.sum(vp_acc, over=cols)

    # delta = beta * (v - v_pred)
    delta = beta * (v - v_pred)

    # Fused rank-1 state update S += delta * k^T + output dot o = S_new @ q
    o_acc = dst.alloc(Tile[f32])
    for ki in range(4):
      st[ki].set(st[ki] + delta * unpack.dst(kb[ki]))
      o_acc += st[ki] * unpack.dst(qb[ki])

    noc.write(pack(st), to=S[h, vi])
    noc.write(pack(sfpu.sum(o_acc, over=cols)), to=o_out[h, vi])

def check():
  rng = np.random.default_rng(19)
  def normal(*shape): return rng.standard_normal(shape, dtype=np.float32)
  def tiled(x): return x.reshape(16,4,16,4,16).swapaxes(2,3).copy()
  def vector(x): return np.repeat(x.reshape(16,4,16,1),16,axis=3)
  state = normal(16,64,64) / 8
  s = Tensor.from_numpy(tiled(state))
  result = Tensor.empty(Tile[f32,16,4])
  for _ in range(3):
    q, k, v, gates = normal(16,64), normal(16,64), normal(16,64), normal(16,1,16)
    gdn_step_sfpu(s, Tensor.from_numpy(q.reshape(16,4,1,16)), Tensor.from_numpy(k.reshape(16,4,1,16)),
                  Tensor.from_numpy(vector(v)), Tensor.from_numpy(gates), result)
    q, k = (a / np.sqrt((a*a).sum(1,keepdims=True)+1e-6) for a in (q,k))
    z, a, b = gates[:,:,:3].transpose(2,0,1)
    state = state * np.exp(-np.exp(a) * np.logaddexp(z,0))[:,:,None]
    delta = (v - (state * k[:,None]).sum(2)) / (1 + np.exp(-b))
    state += delta[:,:,None] * k[:,None]
    out = (state * q[:,None]).sum(2)
    for name,got,want in (("state",s.numpy(),tiled(state)), ("output",result.numpy(),vector(out))):
      rel = np.linalg.norm(got-want)/np.linalg.norm(want)
      print(f"{name} relative L2 error {rel:.3g}")
      assert rel < 1e-4, name

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--check", action="store_true")
  if parser.parse_args().check: check()
  else: gdn_step_sfpu.explain()
