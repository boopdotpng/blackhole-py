"""Inclusive prefix sums over two faces, storing the running result inside the loop."""
import tinybh as bh


@bh.kernel(cores=1)
def prefix(g, x):
  out = g.dram(x)
  for i, s in g.loop(x.shape[0], carry=dict(acc=bh.zeros((16, 16)))):
    y = s.acc + x[i].read()
    out[i] = y
    s.next(acc=y)
  return out


def reference(x): return x[:1].cat(x[:1] + x[1:])


def task():
  return bh.verify.obligation(prefix, reference, bh.Buffer((2, 16, 16)))
