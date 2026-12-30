"""Compose the Llama trainer's sum_loss with an in-place moving average."""
import tinybh as bh
from examples.train_llama3 import sum_loss


@bh.kernel(cores=1)
def update(g, ema, value):
  ema[...] = (ema.read() + value.read()) * 0.5
  return ema


def step(parts, ema):
  loss = bh.kernel(sum_loss, cores=1)(parts)
  return loss, update(ema, loss)


def reference(parts, ema):
  loss = parts.sum(0, keepdim=True) * (1. / (parts.shape[0] * 16))
  return loss, (ema + loss) * 0.5


def task(n=8):
  return bh.verify.obligation(step, reference, bh.Buffer((n, 1, 16)), bh.Buffer((1, 1, 16)))
