"""Reverse the order of the four faces and distribute a scale over the inputs."""
import tinybh as bh


@bh.kernel(cores=4)
def reverse(g, x, y, scale):
  out = g.dram(x)
  i = g.core.id
  s = scale.read()
  out[3-i] = x[i].read()*s + y[i].read()*s
  return out


def reference(x, y, s): return (x+y).flip(0)*s


def task():
  return bh.verify.obligation(reverse, reference, bh.Buffer((4, 16, 16)), bh.Buffer((4, 16, 16)), bh.Buffer((16, 16)))
