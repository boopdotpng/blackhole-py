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
  tx,
  unpack,
)
from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt


def four_faces(acc, b, a):
  """Handwritten Tensix MVMUL with the exact same call signature as fpu.mvmul."""
  with tx.math(b, a, update=acc) as t:
    t.cfg(cfg.MATH.fp32_dst_acc(1), *cfg.mvmul_addr_sets(3, 1, 1))
    for phase in range(3):
      for _ in range(3):
        t.emit(tt.MVMUL, dst=t.row(t.out), addr_mod=5)
      t.emit(tt.MVMUL, dst=t.row(t.out), addr_mod=6 if phase < 2 else 2, release=t.release if phase == 2 else 0)
  return t.out


@kernel(cores=1)
def two_products(x: L1[Row[bf16, 8]], w: Tile[bf16, 2, 8, 4], *, mm=fpu.mvmul):
  def step(k, a, b):
    left = unpack.b(x[k])
    return (
      mm(a, left, unpack.a(noc.read(w[0, k]))),
      mm(b, left, unpack.a(noc.read(w[1, k]))),
    )

  a, b = fold(8, (dst.zeros(Row[f32, 4]), dst.zeros(Row[f32, 4])), step)
  out = dram.alloc(Row[f32, 2, 4])
  out[0] = pack(a)
  out[1] = pack(b)
  return out


if __name__ == "__main__":
  p = two_products.lower()
  print(p.summary())
  assert p.binary.image == two_products.compile(mm=four_faces).image
