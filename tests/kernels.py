import tinybh as bh
from tinybh import dtypes


def activation_args(n): return bh.Buffer((n, 16, 16), dtypes.bf16), bh.Buffer((1, 16, 16))


@bh.kernel(cores=4)
def activate(g, x, bias):
  out = g.dram(x)
  b = g.eval(bias.read())
  for i in g.shard(x.shape[0]):
    out[i] = (x[i].read(depth=2) + b).silu()
  return out


PRODUCTS = bh.l1((8, 1, 16), dtypes.bf16), bh.Buffer((2, 8, 4, 16, 16), dtypes.bf16)


@bh.kernel(cores=1)
def two_products(g, x, w):
  for k, s in g.loop(8, carry=dict(a=bh.zeros((1, 64)), b=bh.zeros((1, 64)))):
    a, b = (w[j, k].read().view(16, 64) for j in range(2))
    s.next(a=s.a + x[k] @ a, b=s.b + x[k] @ b)
  out = g.dram((2, 1, 64))
  out[...] = bh.stack(s.a, s.b)
  return out


def attention_args(n):
  q, m = activation_args(1)
  kv = bh.Buffer((n, 16, 16), dtypes.bf16)
  return q, kv, kv, m


@bh.kernel(cores=1)
def attention(g, query, keys_t, values, initial_max):
  q = query[0].read()
  for k, s in g.loop(keys_t.shape[0], carry=dict(m=initial_max[0].read(), l=bh.zeros((16, 16)), o=bh.zeros((16, 16)))):
    scores = q @ keys_t[k].read()
    peak = s.m.maximum(scores.max(over=bh.cols))
    scale, p = (s.m - peak).exp2(), (scores - peak).exp2()
    s.next(m=peak, l=s.l * scale + p.sum(over=bh.cols), o=s.o * scale + p.pack() @ values[k].read())
  result = g.dram((16, 16))
  result[...] = s.o / s.l
  return result
