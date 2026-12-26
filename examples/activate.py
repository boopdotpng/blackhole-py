"""Uneven sharding, a two-slot read ring, and a masked reduction."""

from tinybh import Tile, bf16, dram, exp, f32, kernel, noc, pack, sfpu, shard, silu, unpack


@kernel(cores=4)
def activate(x: Tile[bf16, "n"], bias: Tile[f32]):  # noqa: F821
  out = dram.alloc(x)
  b = unpack.dst(noc.read(bias))
  for i in shard(x.tiles[0]):
    v = unpack.dst(noc.read(x[i], stages=2))
    out[i] = pack(silu(v + b), dtype=bf16)
  return out


@kernel(cores=1)
def sum_exp(x):
  v = unpack.dst(noc.read(x))
  return noc.write(pack(sfpu.sum(exp(v))))
