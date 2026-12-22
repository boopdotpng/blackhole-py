"""BF16 matmul C = A @ B on every core, written in tinygrad.renderer.tt: rows share A over NoC0, columns share B over NoC1.

A core makes BM x BN tiles of C, a tile being 4 x 4 faces (64 x 64). The first part of K is streamed, a slab of A and B at a time, and added to
C in L1. The last `tail` steps of B stay in L1 instead, so that tiles of C finish one after another and go out while the next is computed."""
from __future__ import annotations
from dataclasses import dataclass
from tinybh import dtypes
from tinybh.uop.ops import UOp
from tinybh.renderer.tt import accumulate, core_id, core_x, core_y, dst, kernel, l1, mcast, mvmul, pack, put, share, tiles
from tinybh.runtime.support.tt.program import L1_END

BF16, FACES = dtypes.bfloat16, 16
@dataclass(frozen=True)
class Plan:
  """All in faces of 16. k = slab * the slabs + tail, tail = chunk * the chunks (2 or more), and the slabs are a multiple of the chunks.
  depths: of the rings of A and B in the first part, and of A in the second, before the last chunk and for it"""
  bm: int = 6
  bn: int = 5
  k: int = 256
  slab: int = 8
  tail: int = 64
  chunk: int = 16
  depths: tuple[int, int, int, int] = (4, 2, 3, 2)
  phases: int = 3
  cores: int = 138
  def __post_init__(self):
    fits = self.tail % self.chunk == 0 and self.tail >= 2*self.chunk and (self.k - self.tail) % (self.slab*self.chunks) == 0
    assert fits, f"{self}: see its docstring"
  @property
  def slabs(self) -> int: return (self.k - self.tail) // self.slab
  @property
  def chunks(self) -> int: return self.tail // self.chunk
  # the tensors, as tiles in the order they are read: a row of cores each for A, a column for B, a core for C
  @property
  def shapes(self) -> dict[str, tuple[int, ...]]:
    cols = -(-self.cores // 10)
    return {"C": (self.cores, self.bm, self.bn, FACES), "A0": (10, self.slabs, self.bm, self.slab, 4),
            "B0": (cols, self.slabs, self.bn, self.slab, 4),
            "A1": (10, self.bm, self.chunks, self.chunk, 4), "B1": (cols, self.chunks, self.bn, self.chunk, 4)}

def matmul(p:Plan):
  def build(*params:UOp) -> UOp:
    C, A0, B0, A1, B1 = (tiles(t, *s, dtype=BF16) for t,s in zip(params, p.shapes.values()))
    x, y, full = core_x(), core_y(), p.cores // 10  # the last column of 138 cores has 8
    rest = p.cores % 10
    width, height = (y < rest).where(full+1, full) if rest else full, x.eq(full).where(rest, 10) if rest else 10
    row = mcast(0, y, width, 1, y % width, y, 0)
    col = mcast(x, 0, 1, height, x, x.eq(full).where(0, (x+1) % 10) if rest else (x+1) % 10, 1)
    g, ks, tm, tn, k = (UOp.range(n, i) for i,n in enumerate((p.chunks, p.slabs//p.chunks, p.bm, p.bn, p.slab)))
    at, slab, acc = (L1_END - p.bm*p.bn*FACES*512) // 64 * 64, g*(p.slabs//p.chunks) + ks, lambda: dst(4, 4)

    # the first part: every slab adds to all of C. Between them the B of the second part comes in, a chunk at a time
    b1 = l1(p.chunks, p.bn, p.chunk, 4, dtype=BF16)
    load = b1[g].store(share(B1[x, g], col))
    b = put(l1(p.bn, p.slab, 4, dtype=BF16, depth=p.depths[1]), share(B0[x, slab].after(load), col))
    a = put(l1(p.slab, 4, dtype=BF16, depth=p.depths[0]), share(A0[y, slab, tm], row))
    c = l1(p.bm, p.bn, FACES, dtype=BF16, at=at)
    t = accumulate(acc(), (k,), lambda d: mvmul(b[tn, k], a[k], d, p.phases), outer=(g, ks, tm, tn))
    first = c[tm, tn].store(pack(t.reshape(FACES, 16, 16), l1_acc=slab > 0)).end(tn).end(tm).end(ks).end(g)

    # the second: a row of the same C after another. The last chunk of K finishes a tile at a time, and each goes out right away
    b1, tm = b1.after(first), UOp.range(p.bm, 10)
    def chunk(kc, i:int, depth:int, outer:tuple[UOp, ...]) -> tuple[UOp, UOp]:
      """C's tile tn once chunk kc is added to it"""
      tn, k = UOp.range(p.bn, i), UOp.range(p.chunk, i+1)
      a = put(l1(p.chunk, 4, dtype=BF16, depth=depth), share(A1[y, tm, kc].after(*outer), row))
      t = accumulate(acc(), (k,), lambda d: mvmul(b1[kc, tn, k], a[k], d, p.phases), outer=(*outer, tn))
      return tn, pack(t.reshape(FACES, 16, 16), l1_acc=True)
    kc = UOp.range(p.chunks-1, 11)
    tn, val = chunk(kc, 12, p.depths[2], (tm, kc))
    most = l1(p.bm, p.bn, FACES, dtype=BF16, at=at)[tm, tn].store(val).end(tn).end(kc)
    tn, val = chunk(p.chunks-1, 14, p.depths[3], (tm, most))
    return C[core_id(p.cores), tm, tn].store(put(l1(FACES, dtype=BF16, depth=p.bm*p.bn, at=at), val)).end(tn).end(tm)
  return kernel(f"matmul_{p.cores}_{p.bm}x{p.bn}x{p.k}", build, p.cores)
