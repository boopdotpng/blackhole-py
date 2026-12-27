import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import dsl


@dsl.kernel(cores=4)
def activate(x: bh.dram(("n", 16, 16), dtypes.bf16), bias: bh.dram((1, 16, 16), dtypes.f32)):
  out = bh.dram.empty(x)
  b = bias.read().unpack_dst()
  for i in bh.shard(x.shape[0]):
    out[i] = (x[i].read(depth=2).unpack_dst() + b).silu().pack(dtypes.bf16)
  return out


@dsl.kernel(cores=1)
def two_products(x: bh.l1((8, 1, 16), dtypes.bf16), w: bh.dram((2, 8, 4, 16, 16), dtypes.bf16)):
  a, b = bh.zeros((1, 64)), bh.zeros((1, 64))
  for k in bh.loop(8):
    left = x[k].unpack_b()
    a.mvmul(left, w[0, k].read().unpack_a())
    b.mvmul(left, w[1, k].read().unpack_a())
  out = bh.dram.empty((2, 1, 64))
  out[...] = bh.stack(a, b).pack()
  return out


@dsl.kernel(cores=1)
def attention(query: bh.dram((1, 16, 16), dtypes.bf16), keys_t: bh.dram(("n", 16, 16), dtypes.bf16),
              values: bh.dram(("n", 16, 16), dtypes.bf16), initial_max: bh.dram((1, 16, 16), dtypes.f32)):
  q = query[0].read()
  m, l, o = bh.var(initial_max[0].read().unpack_dst()), bh.zeros((16, 16)), bh.zeros((16, 16))
  for k in bh.loop(keys_t.shape[0]):
    s = bh.zeros((16, 16)).mvmul(q.unpack_b(), keys_t[k].read().unpack_a())
    peak = bh.maximum(m, s.max(over=bh.cols))
    scale, p = (m - peak).exp2(), (s - peak).exp2()
    m.set(peak)
    l.set(l * scale + p.sum(over=bh.cols))
    o *= scale
    o.mvmul(p.pack().unpack_b(), values[k].read().unpack_a())
  result = bh.dram.empty((16, 16))
  result[...] = (o / l).pack()
  return result
