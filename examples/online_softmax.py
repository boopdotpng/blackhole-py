"""One-pass online normalization over a stream of 16-column blocks."""

from tinybh import (
  Tile,
  bf16,
  dram,
  dst,
  f32,
  fold,
  fpu,
  kernel,
  noc,
  pack,
  sfpu,
  unpack,
)


@kernel(cores=1)
def online_softmax(scores: Tile[f32, "n"], values: Tile[f32, "n"], initial_max: Tile[f32]):  # noqa: F821
  def step(k, m, l, o):
    s = unpack.dst(noc.read(scores[k]))
    v = unpack.dst(noc.read(values[k]))
    peak = sfpu.maximum(m, sfpu.row_max(s))
    scale = sfpu.exp2(m - peak)
    p = sfpu.exp2(s - peak)
    return peak, l * scale + sfpu.row_sum(p), o * scale + sfpu.row_sum(p * v)

  m0 = unpack.dst(noc.read(initial_max[0]))
  m, l, o = fold(scores.tiles[0], (m0, dst.zeros(()), dst.zeros(())), step)
  out = dram.alloc((3,))
  out[0] = pack(m)
  out[1] = pack(l)
  out[2] = pack(o)
  return out


@kernel(cores=1)
def attention(query: Tile[bf16], keys_t: Tile[bf16, "n"], values: Tile[bf16, "n"], initial_max: Tile[f32]):  # noqa: F821
  q = noc.read(query[0])

  def step(k, m, l, o):
    s = fpu.mvmul(dst.zeros(()), unpack.b(q), unpack.a(noc.read(keys_t[k])))
    peak = sfpu.maximum(m, sfpu.row_max(s))
    scale = sfpu.exp2(m - peak)
    p = sfpu.exp2(s - peak)
    # SrcB receives TF32 probabilities. Keep the normalizer in full FP32.
    return peak, l * scale + sfpu.row_sum(p), fpu.mvmul(o * scale, unpack.b(pack(p)), unpack.a(noc.read(values[k])))

  m0 = unpack.dst(noc.read(initial_max[0]))
  _, l, o = fold(keys_t.tiles[0], (m0, dst.zeros(()), dst.zeros(())), step)
  out = dram.alloc((1,))
  out[0] = pack(o * sfpu.recip(l))
  return out
