"""Uneven sharding, a two-slot read ring, and a masked reduction."""

from tinybh import (
  Tile,
  bf16,
  dram,
  exp,
  f32,
  kernel,
  noc,
  pack,
  sfpu,
  shard,
  silu,
  unpack,
)


@kernel(cores=4)
def activate(x: Tile[bf16, "n"], bias: Tile[f32], *, pin=None):  # noqa: F821
  out = dram.alloc(x)
  b = unpack.dst(noc.read(bias[0]))
  for i in shard(x.tiles[0]):
    v = unpack.dst(noc.read(x[i], stages=2))
    out[i] = pack(silu(v + b), dtype=bf16, pin=pin)
  return out


@kernel(cores=1)
def sum_exp(x):
  out = dram.alloc((1,), f32, face=1)
  v = unpack.dst(noc.read(x))
  out[0] = pack(sfpu.sum(exp(v), over=all))
  return out
