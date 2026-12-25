"""One 64x64 output block, keeping the whole K reduction symbolic."""

from tinybh import Tile, bf16, dram, dst, f32, fold, fpu, kernel, noc, pack, unpack


@kernel(cores=1)
def matmul(x: Tile[bf16, 4, "k"], w: Tile[bf16, "k", 4]):  # noqa: F821
  left, weights = noc.read(x), noc.read(w)
  acc = fold(x.tiles[1], dst.zeros((4, 4), f32), lambda k, acc: fpu.mvmul(acc, unpack.b(left[:, k]), unpack.a(weights[k])))
  out = dram.alloc((4, 4), f32)
  out[:] = pack(acc)
  return out
