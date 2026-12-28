"""Logical state transition for the Gated DeltaNet decode kernel in examples/gdn.py."""
from tinybh.verify import Tensor
from tinybh.verify.tg import param

def step(state:Tensor, q:Tensor, k:Tensor, v:Tensor, gates:Tensor) -> tuple[Tensor, Tensor]:
  def normalize(x): return x * ((x*x).sum(-1, keepdim=True) + 1e-6).rsqrt()
  q, k = normalize(q), normalize(k)
  z, a, b = gates.chunk(3, dim=-1)
  state = state * (-a.exp() * z.softplus()).exp().unsqueeze(-1)
  delta = b.sigmoid() * (v - (state * k.unsqueeze(-2)).sum(-1))
  state = state + delta.unsqueeze(-1) * k.unsqueeze(-2)
  return state, (state * q.unsqueeze(-2)).sum(-1)

def reference():
  return step(param(0, (16,64,64)), *(param(i, (16,64)) for i in (1,2,3)), param(4, (16,3)))
