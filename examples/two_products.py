"""Two projections borrow one SrcB across both multiplies."""

from tinybh import (
  L1,
  Row,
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
  unpack,
)
from tinybh.autogen import tensix as tt


def four_faces(p):
  for phase in range(3):
    for _ in range(3):
      p.tx(tt.MVMUL(dst=p.row, addr_mod=5))
    if phase < 2:
      p.tx(tt.MVMUL(dst=p.row, addr_mod=6))
    else:
      p.tx(tt.MVMUL(dst=p.row, addr_mod=2, release=p.release))


@kernel(cores=1)
def two_products(x: L1[Row[bf16, 8]], w: Tile[bf16, 2, 8, 4], *, impl=None):
  def step(k, a, b):
    left = unpack.b(x[k])
    return (
      fpu.mvmul(a, left, unpack.a(noc.read(w[0, k])), impl=impl),
      fpu.mvmul(b, left, unpack.a(noc.read(w[1, k])), impl=impl),
    )

  a, b = fold(8, (dst.zeros(Row[f32, 4]), dst.zeros(Row[f32, 4])), step)
  out = dram.alloc(Row[f32, 2, 4])
  out[0] = pack(a)
  out[1] = pack(b)
  return out


if __name__ == "__main__":
  p = two_products.lower()
  print(p.summary())
  assert p.binary.image == two_products.compile(impl=four_faces).image
