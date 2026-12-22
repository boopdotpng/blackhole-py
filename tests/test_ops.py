"""Every op of the TT kernel language on the card, against numpy."""
import math, struct, unittest
import numpy as np
from tinybh import Device, Tensor, TinyJit, Variable, dtypes
from tinybh.io import pack_bfp, to_device, unpack_bfp
from tinybh.dtype import AddrSpace
from tinybh.compiler.rv32 import FENCE, fw_call, mem_ld, mem_st, rodata
from tinybh.compiler import (accumulate, addr, bfp, BRISC, config, config_dyn, coord, core_id, core_x, core_y, dst, dst_bcast, dst_bitcast,
                                  dst_reduce, dyn, elwadd, elwmul, elwsub, first, grid, kernel, kernel_5risc, l1, launch, load_lreg, load_uir, lregs as L, MATH,
                                  mcast_col, mcast_row, mvmul, NCRISC, pack, PACK, put, raw_rv32, raw_tensix, relu, run_kernel, scalar, send, Seq,
                                  sfpmacro, sfpu, share, tileize, tiles, transpose, tx, UNPACK, when)
from tinybh.compiler import math as M
from tinybh.hw import cfg, tensix as tt
from tinybh.ir.ops import Ops, UOp
from tinybh.ir.uir import render_uir

F32, BF16, U8, I32 = dtypes.float32, dtypes.bfloat16, dtypes.uint8, dtypes.int32
def bf16(a:np.ndarray) -> np.ndarray: return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
def f32(a:np.ndarray) -> np.ndarray: return (a.astype(np.uint32) << 16).view(np.float32)
def rand(*s, seed=0) -> np.ndarray: return f32(bf16(np.random.default_rng(seed).standard_normal(s).astype(np.float32)))

def run(fxn, out:tuple[int, ...], *xs:np.ndarray, cores=1, launches=1) -> np.ndarray:
  """fxn(y, *xs) of the params as float32 or, if given uint16, bf16 tiles"""
  ts = [Tensor(x.reshape(-1)).realize() for x in xs]
  def build(y, *ps):
    return fxn(tiles(y, *out[:-2], rows=out[-2]),
               *(tiles(p, *x.shape[:-2], rows=x.shape[-2], dtype=BF16 if x.dtype == np.uint16 else None) for p,x in zip(ps, xs)))
  for _ in range(launches):
    y = Tensor.custom_kernel(Tensor.empty(math.prod(out), dtype=F32), *ts, fxn=kernel("t", build, cores))[0].realize()
    Device[Device.DEFAULT].synchronize()  # a hang shows here, where the card recovers from it
  return y.numpy().reshape(out)
def close(got, ref, tol=1e-6): np.testing.assert_allclose(got, ref, atol=tol*max(1e-30, float(np.abs(ref).max())), rtol=0)

def one(t:UOp, *i) -> UOp:
  """Tile i as a buffer of one tile"""
  return t[i].reshape(1, *t.shape[-2:])
def unary(op, x:np.ndarray) -> np.ndarray:
  """x -> L1 -> Dst -> op -> L1 -> y, tiles of f32"""
  n = x.shape[0]
  def k(y, x):
    i = UOp.range(n, 0)
    d = put(dst(1, depth=1), put(l1(1, dtype=F32, depth=2), one(x, i)))
    return one(y, i).store(put(l1(1, dtype=F32, depth=2), put(d, op(d)))).end(i)
  return run(k, x.shape, x)

@unittest.skipUnless(Device.DEFAULT.startswith("TT"), "needs the card")
class TestOps(unittest.TestCase):
  # ***** FPU *****
  def matmul(self, m, n, r=16, phases=0, depth=2, k=8, tol=2e-3):
    A, B = rand(k, m, r, 16), rand(k, n, 16, 16, seed=1)
    def kern(y, a, b):
      i = UOp.range(k, 0)
      lb, la = put(l1(k, n, dtype=BF16), b), put(l1(k, m, dtype=BF16, rows=r), a)
      acc = accumulate(dst(m, n, rows=r, depth=depth), (i,), lambda acc: mvmul(lb[i], la[i], acc, phases))
      return y.store(put(l1(m, n, dtype=F32, rows=r), acc))
    close(run(kern, (m, n, r, 16), bf16(A), bf16(B)), np.einsum("kmri,knic->mnrc", A, B), tol)
  def test_mvmul(self):
    for m,n in ((4, 4), (1, 4), (4, 1), (2, 3), (1, 1)):
      with self.subTest(m=m, n=n): self.matmul(m, n)
  def test_mvmul_phases(self):
    for p,tol in ((2, 2e-2), (3, 2e-3), (4, 2e-3)):
      with self.subTest(phases=p): self.matmul(4, 4, phases=p, tol=tol)
  def test_mvmul_transposed(self):
    A, B = rand(4, 16, 16), rand(1, 4, 16, 16, seed=1)
    def kern(y, a, b):
      acc = dst(1, 4)
      return y.store(put(l1(1, 4, dtype=F32), put(acc.after(acc.store(UOp.const(0.0, F32).expand(acc.shape))),
                                                  mvmul(transpose(put(l1(1, 4, dtype=BF16), b)[0]), put(l1(4, dtype=BF16), a)[0:1], acc))))
    close(run(kern, (1, 4, 16, 16), bf16(A), bf16(B)), np.einsum("ri,jci->jrc", A[0], B[0])[None], 2e-3)
  def test_elw(self):
    a, b = rand(4, 16, 16), rand(4, 16, 16, seed=1)
    for op,f,tol in ((elwadd, np.add, 1e-2), (elwsub, np.subtract, 1e-2), (elwmul, np.multiply, 1e-3)):
      def kern(y, a, b):
        d = dst(4)
        if op is elwmul: d = d.after(d.store(UOp.const(0.0, F32).expand(d.shape)))
        return y.store(put(l1(4, dtype=F32), put(d, op(put(l1(4, dtype=BF16), a), put(l1(4, dtype=BF16), b), d))))
      with self.subTest(op=op.__name__): close(run(kern, a.shape, bf16(a), bf16(b)), f(a, b), tol)
  def test_dst_operands(self):
    # each operand from L1 or Dst, 10 iterations whose operands differ, so that a bank given or taken once too often shows
    a, b = rand(10, 4, 16, 16), rand(10, 4, 16, 16, seed=1)
    for name,adst,bdst in (("a", True, False), ("b", False, True), ("both", True, True)):
      for op,f in (("mvmul", lambda a, b: np.einsum("kmri,knic->mnrc", b[:, :2], a)), ("elwadd", lambda a, b: a + b), ("elwmul", lambda a, b: a * b)):
        def kern(y, pa, pb):
          k = UOp.range(10, 0)
          la, lb = put(l1(4, dtype=F32, depth=2), pa[k]), put(l1(4, dtype=F32, depth=2), pb[k])
          # the operand is computed in Dst, not only copied there
          oa = put(d:=dst(4, at=8, depth=1).after(k), sfpu(lambda v: v*2.0, put(d, la))) if adst else la
          ob = put(d:=dst(4, at=12, depth=1).after(k), sfpu(lambda v: v*2.0, put(d, lb))) if bdst else lb
          if op == "mvmul":
            acc = dst(2, 4, depth=1)
            zero = acc.after(acc.store(UOp.const(0.0, F32).expand(acc.shape)))
            return y.store(put(l1(2, 4, dtype=F32), acc.after(zero.after(k).store(mvmul(oa, ob[0:2], zero.after(k))).end(k))))
          acc = dst(4, depth=1).after(k)
          if op == "elwmul": acc = acc.after(acc.store(UOp.const(0.0, F32).expand(acc.shape)))
          r = put(acc, elwadd(oa, ob, acc) if op == "elwadd" else elwmul(oa, ob, acc))
          return y[k].store(put(l1(4, dtype=F32, depth=2), r)).end(k)
        ref = f(a*(1 + adst), b*(1 + bdst))
        with self.subTest(op=op, dst=name): close(run(kern, ref.shape, a, b, launches=3), ref, 2e-3 if op == "mvmul" else 1e-2)
  def test_within_halves(self):
    # FPU, SFPU and moves in Dst in both of its halves by turns, 9 tiles with a value of the RISC in each
    a, b = rand(9, 16, 16), rand(9, 16, 16, seed=1)
    x = np.concatenate([a, b])
    def op(y, x, s):
      i = UOp.range(9, 0)
      la, lb = put(l1(1, dtype=F32, depth=2), one(tiles(x, 18), i)), put(l1(1, dtype=F32, depth=2), one(tiles(x, 18), i + 9))
      d, e, f = dst(1), dst(1, at=1), dst(1, at=2)
      d = put(d, elwadd(la, lb, d))
      e = put(e, elwsub(d, lb, e))
      f = put(f, dst_bcast(put(d, sfpu(lambda v, k: v*k.cast(F32), d, i*s - 4)), tt.Broadcast.ROW, f, row=5))
      m = put(d:=dst(1, at=3), dst_reduce(e, Ops.MAX, d))
      return one(tiles(y, 9), i).store(put(l1(1, dtype=F32, depth=2), put(e, sfpu(lambda e, f, m: e + f*m, e, f, m)))).end(i)
    k = np.arange(9)[:, None, None]*3 - 4
    ref = a + ((a + b)*k)[:, 5:6]*a.max((1, 2), keepdims=True)
    for launch in range(3):
      y = run_kernel(kernel("halves", op, 1), Tensor(np.zeros(a.size, np.float32)).realize(), Tensor(x.reshape(-1)).realize(),
                     Variable("s", 0, 7).bind(3))[0].realize()
      Device[Device.DEFAULT].synchronize()
      with self.subTest(launch=launch): close(y.numpy().reshape(a.shape), ref, 3e-3)
  def test_dst_operand_16(self):
    # a bf16 operand in Dst beside a result of 32 bits, with 4 rows in SrcB
    a, b = rand(2, 16, 16), rand(1, 16, 16, seed=1)
    def kern(y, pa, pb):
      da = put(dst(2, at=16, depth=1, dtype=BF16), put(l1(2, dtype=BF16), pa))
      db = put(dst(1, at=20, depth=1, dtype=BF16), put(l1(1, dtype=BF16), pb))
      acc, db4 = dst(1, 2, depth=1, rows=4), dst(1, at=20, depth=1, rows=4, dtype=BF16).after(db)
      acc = acc.after(acc.store(UOp.const(0.0, F32).expand(acc.shape)))
      e = put(acc, mvmul(da, db4, acc))
      # the packer takes whole tiles
      full = put(d:=dst(1, 2, at=4, depth=1), sfpu(lambda: 0.0, like=d))
      e = put(e4:=dst(1, 2, at=4, depth=1, rows=4), sfpu(lambda v: v*1.0, e.after(full), like=e4))
      return y.store(put(l1(1, 2, dtype=F32), dst(1, 2, at=4, depth=1).after(e)))
    ref = np.zeros((1, 2, 16, 16), np.float32)
    ref[:, :, :4] = np.einsum("ri,nic->nrc", b[0, :4], a)
    close(run(kern, ref.shape, bf16(a), bf16(b)), ref, 2e-3)
  def test_elw_scalar(self):
    a, b = rand(4, 16, 16), rand(4, 16, 16, seed=1)
    def kern(y, a, b):
      d = dst(4)
      return y.store(put(l1(4, dtype=F32), put(d, elwadd(put(l1(4, dtype=BF16), a), put(l1(4, dtype=BF16), b), d, bcast=tt.Broadcast.SCALAR))))
    close(run(kern, a.shape, bf16(a), bf16(b)), a + b[0, 0, 0], 1e-2)

  # ***** block floats *****
  def gemv(self, bits, tr, k=9, srcb=False, r=1):
    # k tiles of 4 faces through SrcA, one row of bf16 (or r) through SrcB. Rows of very different size show whose exponent is used
    B = unpack_bfp(pack_bfp(rand(k, 4, 16, 16, seed=1) * 2.0**np.random.default_rng(2).integers(-6, 6, (k, 4, 16, 1)), bits), bits)
    A = rand(k, r, 16)
    def kern(y, a, b):
      i = UOp.range(k, 0)
      w = bfp(put(l1(3, dtype=U8, rows=b.shape[-2], depth=2), b.reshape(k//3, 3, -1, 16)[i // 3])[i % 3], bits)
      acc = accumulate(dst(4, rows=r), (i,), lambda acc: mvmul(transpose(w) if tr else w, put(l1(k, dtype=BF16, rows=r), a)[i], acc))
      return y.store(put(l1(4, dtype=F32, rows=r), acc))
    close(run(kern, (4, r, 16), bf16(A), pack_bfp(B, bits)), np.einsum("kri,kjci->jrc" if tr else "kri,kjic->jrc", A, B), 1e-2 if bits == 4 else 5e-3)
  def test_bfp(self):
    for bits in (4, 8):
      for tr in (False, True):
        with self.subTest(bits=bits, transpose=tr): self.gemv(bits, tr)
        with self.subTest(bits=bits, transpose=tr, rows=16): self.gemv(bits, tr, r=16)
  def test_bfp_srcb_elw_and_dst(self):
    for bits in (4, 8):
      a, b = (unpack_bfp(pack_bfp(rand(4, 16, 16, seed=s), bits), bits) for s in (0, 1))
      def kern(y, a, b):
        d = dst(4)
        return y.store(put(l1(4, dtype=F32), put(d, elwadd(bfp(put(l1(rows=a.shape[-2], dtype=U8), a), bits),
                                                           bfp(put(l1(rows=b.shape[-2], dtype=U8), b), bits), d))))
      with self.subTest(bits=bits, to="srcb"): close(run(kern, a.shape, pack_bfp(a, bits), pack_bfp(b, bits)), a + b, 1e-2)
      def todst(y, a):
        d = put(dst(4, dtype=BF16, depth=1), bfp(put(l1(rows=a.shape[-2], dtype=U8), a), bits))
        return tiles(y, 4, dtype=BF16).store(put(l1(4, dtype=BF16), d))
      y = Tensor.custom_kernel(Tensor(np.zeros(1024, np.uint16)).realize(), Tensor(pack_bfp(a, bits).reshape(-1)).realize(),
                               fxn=kernel("todst", lambda y, p: todst(y, tiles(p, rows=4 + 8*bits)), 1))[0]
      with self.subTest(bits=bits, to="dst"): np.testing.assert_array_equal(f32(y.numpy()).reshape(a.shape), a)

  # ***** scalars: what L1 holds, in the RISCs' arithmetic *****
  def test_scalar_dram_index(self):
    # read x[ids[s]] and write y[to[s]], in a stream of 9 with two ints from each of two buffers
    x, ids = np.random.default_rng(0).standard_normal((32, 16, 16)).astype(np.float32), np.random.default_rng(1).permutation(32)[:9].astype(np.int32)
    to = np.random.default_rng(2).permutation(9).astype(np.int32)
    def pad(a): return np.concatenate([a, np.zeros(16 - len(a), np.int32)]).reshape(1, 16)
    def kern(y, x, ids, to):
      s = UOp.range(9, 0)
      li, lt = put(l1(rows=1, dtype=dtypes.int32), ids), put(l1(rows=1, dtype=dtypes.int32), to)
      a = put(l1(1, dtype=F32, depth=2), one(x, scalar(li[0, s])))
      return one(y, scalar(lt[0, s])).store(put(l1(1, dtype=F32, depth=2), put(dst(1, depth=1), a))).end(s)
    ref = np.zeros((9, 16, 16), np.float32)
    ref[to] = x[ids]
    np.testing.assert_array_equal(run(kern, ref.shape, x, pad(ids), pad(to), launches=3), ref)
  def test_scalar_rings(self):
    # a new pair of ints each time around: the ring they are in has two slots, and is written again once all who load them are through
    n, x = 20, np.random.default_rng(0).standard_normal((32, 16, 16)).astype(np.float32)
    ids = np.random.default_rng(1).integers(0, 32, (n, 1, 16)).astype(np.int32)
    ids[:, 0, 1] = np.random.default_rng(2).permutation(n)
    for depth in (1, 2, 4):
      def kern(y, x, ids):
        s = UOp.range(n, 0)
        li = put(l1(rows=1, dtype=dtypes.int32, depth=depth), ids[s])
        a = put(l1(1, dtype=F32, depth=2), one(x, scalar(li[0, 0])))
        return one(y, scalar(li[0, 1])).store(put(l1(1, dtype=F32, depth=2), put(dst(1, depth=1), a))).end(s)
      ref = np.zeros((n, 16, 16), np.float32)
      ref[ids[:, 0, 1]] = x[ids[:, 0, 0]]
      with self.subTest(depth=depth): np.testing.assert_array_equal(run(kern, ref.shape, x, ids), ref)
  def test_scalar_bounds(self):
    # sums of the first len[t] of the tiles from first[t] on, some of none, for each t: every RISC loads the bound, and the rings go on from one
    # t to the next though the loop's length changes
    n, T = 24, 7
    x = rand(n, 16, 16)
    spec = np.zeros((T, 1, 16), np.int32)
    spec[:, 0, 0], spec[:, 0, 1] = (5, 0, 1, 8, 3, 0, 2), (0, 3, 23, 16, 4, 1, 21)
    one_ = np.broadcast_to(np.eye(16, dtype=np.float32), (1, 16, 16))
    for depth in (1, 2, 4):
      def kern(y, x, eye, spec):
        t = UOp.range(T, 0)
        ls, le = put(l1(rows=1, dtype=dtypes.int32), spec[t]), put(l1(1, dtype=BF16), eye)
        i = UOp.range(scalar(ls[0, 0]), 1)
        a = put(l1(1, dtype=BF16, depth=depth), one(x, scalar(ls[0, 1]) + i))
        acc = accumulate(dst(1, 1), (i,), lambda acc: mvmul(a, le, acc), outer=(t,))
        return one(y, t).store(put(l1(1, 1, dtype=F32, depth=2), acc)[0]).end(t)
      ref = np.stack([x[f:f+c].sum(0) for c,f in spec[:, 0, :2]])
      with self.subTest(depth=depth): close(run(kern, ref.shape, bf16(x), bf16(one_), spec, launches=2), ref, 1e-2)
  def test_scalar_when(self):
    # only the tiles whose flag is set are read, computed and written
    n, x = 11, np.random.default_rng(0).standard_normal((11, 16, 16)).astype(np.float32)
    flag = np.zeros((n, 1, 16), np.int32)
    flag[[0, 3, 4, 9], 0, 5] = (7, 9, 1, 3)
    def kern(y, x, flag):
      i = UOp.range(n, 0)
      lf = put(l1(rows=1, dtype=dtypes.int32), flag[i])
      g = when(scalar(lf[0, 5]) > 0)
      a = put(l1(1, dtype=F32, depth=2).after(g), one(x, i))
      return one(y, i).store(put(l1(1, dtype=F32, depth=2), put(d:=put(dst(1, depth=1), a), relu(d)))).end(g).end(i)
    got, ref = run(kern, x.shape, x, flag, launches=2), np.maximum(x, 0)
    np.testing.assert_array_equal(got[[0, 3, 4, 9]], ref[[0, 3, 4, 9]])
  def test_scalar_l1_index(self):
    # an index into an L1 buffer, read by the unpacker's RISC, which is itself looked up with one
    x = np.random.default_rng(0).standard_normal((40, 16, 16)).astype(np.float32)
    a, b = np.random.default_rng(1).permutation(16).astype(np.int32).reshape(1, 16), np.random.default_rng(2).integers(0, 40, 16).astype(np.int32)
    def kern(y, x, a, b, pos):
      i = UOp.range(16, 0)
      lx, la, lb = put(l1(40, dtype=F32), x), put(l1(rows=1, dtype=dtypes.int32), a), put(l1(rows=1, dtype=dtypes.int32), b)
      j = (scalar(lb[0, scalar(la[0, i])]) + pos*2 + core_id(1)) % 40
      return one(y, i).store(put(l1(1, dtype=F32, depth=2), put(dst(1, depth=1), one(lx, j)))).end(i)
    k = kernel("l1_index", lambda y, x, a, b, pos: kern(tiles(y, 16), tiles(x, 40), a.reshape(1, 16), b.reshape(1, 16), pos), 1)
    y = run_kernel(k, Tensor(np.zeros(16*256, np.float32)).realize(), *(Tensor(v.reshape(-1)).realize() for v in (x, a, b)),
                   Variable("pos", 0, 7).bind(3))[0].realize()
    np.testing.assert_array_equal(y.numpy().reshape(16, 16, 16), x[(b[a[0]] + 6) % 40])
  def test_scalar_of_a_pack(self):
    # the SFPU works out which tile to read and how many to copy, a pack puts it in L1
    x, z = np.random.default_rng(0).standard_normal((32, 16, 16)).astype(np.float32), np.full((1, 16, 16), 3, np.int32)
    def kern(y, x, z):
      d = put(dst(1, dtype=dtypes.int32, depth=1), put(l1(1, dtype=dtypes.int32), z))
      n = put(l1(1, dtype=dtypes.int32), put(d, sfpu(lambda v: v + 4, d)))
      i = UOp.range(scalar(n[0, 0, 0]), 0)
      a = put(l1(1, dtype=F32, depth=2), one(x, scalar(n[0, 7, 9])*2 + i))
      return one(y, i).store(put(l1(1, dtype=F32, depth=2), put(dst(1, at=4, depth=1), a))).end(i)
    np.testing.assert_array_equal(run(kern, (7, 16, 16), x, z), x[14:21])
  def test_scalar_shared(self):
    # one core of each row reads the ids and multicasts them, then every core reads the tile that is its own
    n, cols = 5, 13
    x = np.random.default_rng(0).standard_normal((64, 16, 16)).astype(np.float32)
    ids = np.random.default_rng(1).integers(0, 64, (10, n, 1, 16)).astype(np.int32)
    def kern(y, x, ids):
      i = UOp.range(n, 0)
      li = put(l1(rows=1, dtype=dtypes.int32, depth=2), share(ids[core_y(), i], mcast_row(cols)))
      a = put(l1(1, dtype=F32, depth=2), one(x, scalar(li[0, core_x()])))
      return one(y, core_id(130), i).store(put(l1(1, dtype=F32, depth=2), put(dst(1, depth=1), a))).end(i)
    c = np.arange(130)
    np.testing.assert_array_equal(run(kern, (130, n, 16, 16), x, ids, cores=130, launches=3), x[ids[c % 10, :, 0, c // 10]])

  # ***** moves *****
  def test_to_dst(self):
    x = np.random.default_rng(0).standard_normal((5, 16, 16)).astype(np.float32)
    def kern(y, x):
      i = UOp.range(5, 0)
      return one(y, i).store(put(l1(1, dtype=F32, depth=2), put(dst(1, depth=1), put(l1(1, dtype=F32, depth=2), one(x, i))))).end(i)
    np.testing.assert_array_equal(run(kern, x.shape, x), x)
    def twice(y, x):
      i = UOp.range(5, 0)
      return one(y, i).store(put(l1(1, dtype=F32, depth=2), put(dst(1, at=2), put(l1(1, dtype=F32, depth=2), one(x, i))))).end(i)
    np.testing.assert_array_equal(run(twice, x.shape, x), x)
  def test_short_tiles(self):
    # n tiles of r rows, 16 rows apart in Dst: unpacked there, or as SrcA and SrcB, one SFPU op on it, and packed next to each other
    for dt in (F32, BF16):
      for r in (1, 2, 4, 8, 16):
        for n in (1, 2, 3, 4, 7, 12):
          x = rand(3, n, r, 16, seed=r*n)
          def kern(y, x):
            i = UOp.range(3, 0)
            y, x = (tiles(b, 3, n, rows=r, dtype=dt) for b in (y, x))
            d = put(dst(n, dtype=dt, rows=r, at=1, depth=1), put(l1(n, dtype=dt, rows=r, depth=2), x[i]))
            return y[i].store(put(l1(n, dtype=dt, rows=r, depth=2), pack(d, relu=True))).end(i)
          src = x if dt is F32 else bf16(x)
          y = Tensor.custom_kernel(Tensor(np.zeros(x.size, src.dtype)).realize(), Tensor(src.reshape(-1)).realize(), fxn=kernel("t", kern, 1))[0]
          got = y.numpy().reshape(x.shape)
          with self.subTest(dtype=dt, rows=r, tiles=n): np.testing.assert_array_equal(got if dt is F32 else f32(got), np.maximum(x, 0))
  def test_mvmul_short_tiles(self):
    # SrcB's tiles of fewer rows: each starts a face of its own
    for r in (1, 2, 4, 8):
      for m,n in ((1, 4), (2, 1), (4, 4)):
        with self.subTest(rows=r, m=m, n=n): self.matmul(m, n, r=r)
  def test_unpack_to_dst_beside_the_fpu(self):
    # up to 128 cycles of MVMUL a step, and an unpack to other rows of that half, or at depth 2 of the other, first or last: they share a write port
    n, K = 12, 6
    x = np.random.default_rng(3).standard_normal((n, 4, 16, 16)).astype(np.float32)
    for depth,m in ((1, 4), (2, 2)):
      A, B = rand(K, m, 16, 16), rand(K, 4, 16, 16, seed=1)
      for unpack_first in (False, True):
        def kern(y, a, b, x):
          i, k = UOp.range(n, 0), UOp.range(K, 1)
          la, lb, lx = put(l1(K, m, dtype=BF16), a), put(l1(K, 4, dtype=BF16), b), put(l1(4, dtype=F32, depth=2), x[i])
          acc, d = dst(m, 4, depth=depth), dst(4, at=4*m, depth=depth)
          def fpu(acc): return accumulate(acc, (k,), lambda acc: mvmul(lb[k], la[k], acc, 4), outer=(i,))
          if unpack_first: acc = fpu(acc.after(d:=put(d, lx)))
          else: d = put(d, lx.after(acc:=fpu(acc)))
          out = l1(m+1, 4, dtype=F32, depth=2)
          return y[i].store(out.after(out[0:m].store(acc.after(d)), out[m].store(d.after(acc)))).end(i)
        with self.subTest(depth=depth, unpack_first=unpack_first):
          got = run(kern, (n, m+1, 4, 16, 16), bf16(A), bf16(B), x)
          np.testing.assert_array_equal(got[:, m], x)
          close(got[:, :m], np.broadcast_to(np.einsum("kmri,knic->mnrc", A, B), (n, m, 4, 16, 16)), 2e-3)
  def test_unpack_to_dst_beside_a_broadcast(self):
    # dst_bcast writes Dst with the FPU too: 16 of them beside unpacks to the other half, which would merge with what they write
    n = 64
    x = np.random.default_rng(5).standard_normal((n, 4, 16, 16)).astype(np.float32)
    def kern(y, x):
      i = UOp.range(n, 0)
      d = put(dst(4), put(l1(4, dtype=F32, depth=2), x[i]))
      e = put(dst(4, at=4), dst_bcast(d, tt.Broadcast.ROW, dst(4, at=4)))
      for r in range(1, 16): e = put(e, dst_bcast(d, tt.Broadcast.ROW, e, row=r))
      out = l1(2, 4, dtype=F32, depth=2)
      return y[i].store(out.after(out[0].store(d.after(e)), out[1].store(e))).end(i)
    got = run(kern, (n, 2, 4, 16, 16), x, launches=3)
    np.testing.assert_array_equal(got[:, 0], x)
    np.testing.assert_array_equal(got[:, 1], np.broadcast_to(x[:, :, 15:], x.shape))
  def test_far_pack(self):
    # tile j of an L1 buffer of 300 KB, past what the packer's counters reach, one looked up in L1
    x, to = np.random.default_rng(0).standard_normal((300, 16, 16)).astype(np.float32), np.random.default_rng(1).permutation(300).astype(np.int32)
    def kern(y, x, to):
      i, buf = UOp.range(300, 0), l1(300, dtype=F32)
      lt = put(l1(19, dtype=I32, rows=1), to)
      d = put(dst(1, depth=1), put(l1(1, dtype=F32, depth=2), one(x, i)))
      return y.store(buf.after(one(buf, scalar(lt.reshape(-1)[i])).store(d).end(i)))
    ref = np.zeros_like(x)
    ref[to] = x
    np.testing.assert_array_equal(run(kern, x.shape, x, np.pad(to, (0, 4)).reshape(19, 1, 16)), ref)
  def test_tileize(self):
    # a row-major [T, 16c] tensor to tiles in Dst and back to rows, whole or a window of a wider L1 buffer on either side
    for dt in (F32, BF16):
      for r,c,slot in ((16, 4, 0), (16, 1, 2), (16, 3, 1), (16, 3, 2), (8, 2, 0), (4, 5, 4), (16, 8, 0), (1, 3, 0), (2, 3, 4), (2, 6, 1)):
        for wide in (0, 3):
          x = rand(r, c + wide, 1, 16, seed=r*c)
          def kern(y, x):
            y, x = (tiles(b, r, c + wide, rows=1, dtype=dt) for b in (y, x))
            la, lo = put(l1(r, c + wide, rows=1, dtype=dt), x), put(l1(r, c + wide, rows=1, dtype=dt), x)
            at = min(1, wide)
            d = put(dst(c, at=slot, dtype=dt, rows=r, depth=1), tileize(la[:, at:at+c]))
            return y.store(lo.after(lo[:, wide:].store(pack(d, relu=True, untileize=True))))
          src = x if dt is F32 else bf16(x)
          y = Tensor.custom_kernel(Tensor(np.zeros(x.size, src.dtype)).realize(), Tensor(src.reshape(-1)).realize(), fxn=kernel("t", kern, 1))[0]
          got, ref = y.numpy().reshape(x.shape), x.copy()
          ref[:, wide:] = np.maximum(x[:, min(1, wide):min(1, wide)+c], 0)
          with self.subTest(dtype=dt, rows=r, tiles=c, wide=wide): np.testing.assert_array_equal(got if dt is F32 else f32(got), ref)
  def test_tileize_operands(self):
    # rows straight to SrcA, transposed too, and to SrcB
    a, b = rand(16, 6, 1, 16), rand(16, 6, 1, 16, seed=1)
    A, B = (v.reshape(16, 6, 16).transpose(1, 0, 2)[2:4] for v in (a, b))
    for tr in (False, True):
      def kern(y, a, b):
        la, lb, d = put(l1(16, 6, rows=1, dtype=BF16), a), put(l1(16, 6, rows=1, dtype=BF16), b), dst(2)
        srca = tileize(la[:, 2:4])
        return y.store(put(l1(2, dtype=F32), put(d, elwsub(transpose(srca) if tr else srca, tileize(lb[:, 2:4]), d))))
      with self.subTest(transpose=tr): close(run(kern, (2, 16, 16), bf16(a), bf16(b)), (A.transpose(0, 2, 1) if tr else A) - B, 1e-2)
  def test_dma_2d(self):
    # windows of a row-major tensor in DRAM: read to consecutive rows, written from the middle of a wider buffer, and rows left between
    x = np.random.default_rng(0).standard_normal((40, 20, 1, 16)).astype(np.float32)
    def kern(y, x):
      i = UOp.range(2, 0)
      a = put(l1(16, 4, rows=1, dtype=F32, depth=2), x[4 + i*16:20 + i*16, 8:12])
      b = l1(16, 8, rows=1, dtype=F32, depth=2)
      b = b.after(b[:, 4:].store(pack(put(dst(4, depth=1), tileize(a)), untileize=True)))
      return y[i*16:16 + i*16, 1:5].store(b[:, 4:]).end(i)
    got, ref = run(kern, (32, 6, 1, 16), x), x[4:36, 8:12]
    np.testing.assert_array_equal(got[:, 1:5], ref)
    def skip(y, x):
      s = put(l1(5, 3, rows=1, dtype=F32), x.reshape(10, 4, 20, 1, 16)[2:7, 1, 5:8])
      return y.store(s)
    np.testing.assert_array_equal(run(skip, (5, 3, 1, 16), x), x.reshape(10, 4, 20, 1, 16)[2:7, 1, 5:8])
  def test_dma_first(self):
    # as many tiles, or rows of a window, as L1 says, 0 of them included. What isn't moved stays
    x, n = np.random.default_rng(0).standard_normal((6, 4, 16, 16)).astype(np.float32), np.zeros((6, 1, 16), np.int32)
    n[:, 0, 0] = (3, 0, 4, 1, 0, 2)
    def kern(y, x, n):
      i = UOp.range(6, 0)
      c = scalar(put(l1(rows=1, dtype=I32), n[i])[0, 0])
      a = put(l1(4, dtype=F32, depth=2), first(x[i], c))
      return y[i].store(first(a, c)).end(i)
    ref = np.where(np.arange(4)[None, :, None, None] < n[:, 0, :1, None, None], x, -1)
    def rows(y, x, n):
      i = UOp.range(6, 0)
      c = scalar(put(l1(rows=1, dtype=I32), n[i])[0, 0])
      a = put(l1(16, 2, rows=1, dtype=F32, depth=2), first(x.reshape(6, 16, 4, 1, 16)[i, :, 1:3], c*4))
      return y.reshape(6, 16, 4, 1, 16)[i, :, 1:3].store(first(a, c*4)).end(i)
    rref = np.full((6, 16, 4, 16), -1, np.float32)
    for i,c in enumerate(n[:, 0, 0]): rref[i, :4*c, 1:3] = x.reshape(6, 16, 4, 16)[i, :4*c, 1:3]
    for k,want in ((kern, ref), (rows, rref.reshape(x.shape))):
      y = Tensor.custom_kernel(Tensor(np.full(x.size, -1, np.float32)).realize(), Tensor(x.reshape(-1)).realize(), Tensor(n.reshape(-1)).realize(),
                               fxn=kernel("first", lambda y, x, n: k(tiles(y, 6, 4), tiles(x, 6, 4), tiles(n, 6, rows=1)), 1))[0]
      with self.subTest(kern=k.__name__): np.testing.assert_array_equal(y.numpy().reshape(x.shape), want)
  def test_dma_parts(self):
    # a slot filled by three reads, one of them a loop's, and written out by two
    x = np.random.default_rng(0).standard_normal((9, 6, 16, 16)).astype(np.float32)
    for depth in (1, 2):
      def kern(y, x):
        i, j, a = UOp.range(9, 0), UOp.range(4, 1), l1(6, dtype=F32, depth=depth)
        parts = a[0:1].store(x[i, 5:6]), a[5:6].store(x[i, 0:1])
        a = a.after(*parts, a[1+j:2+j].store(x[i, 1+j:2+j]).end(j))
        d = put(dst(6, depth=1), a)
        o = put(l1(6, dtype=F32, depth=depth), d)
        w = y[i, 0:2].store(o[0:2])
        return y[i, 2:6].after(w).store(o[2:6]).end(i)
      with self.subTest(depth=depth): np.testing.assert_array_equal(run(kern, x.shape, x, launches=2), x[:, [5, 1, 2, 3, 4, 0]])
  def test_send(self):
    # n tiles go around a ring of each row's cores to the left, a hop an iteration, and at each the core packs what it holds
    cols, hops = 7, 9
    x = np.random.default_rng(0).standard_normal((70, 16, 16)).astype(np.float32)
    for depth in (1, 2):
      def kern(y, x):
        me, h = core_id(70), UOp.range(hops, 0)
        a = put(l1(1, dtype=F32, depth=depth), one(x, (me + 10*h) % 70))
        b = put(l1(1, dtype=F32, depth=depth), send(a, coord((core_x() + cols-1) % cols, core_y()), coord((core_x() + 1) % cols, core_y())))
        return one(y, me, h).store(put(l1(1, dtype=F32, depth=2), put(dst(1, depth=1), b))).end(h)
      c = np.arange(70)
      ref = np.stack([x[((c // 10 + 1) % cols * 10 + c % 10 + 10*h) % 70] for h in range(hops)], 1)
      with self.subTest(depth=depth): np.testing.assert_array_equal(run(kern, (70, hops, 16, 16), x, cores=70, launches=3), ref)
    # to the core above, which the top one doesn't have: a core that gets nothing goes on with what the buffer held
    def up(y, x):
      me, top, bottom = core_id(10), core_y().eq(0), core_y().eq(9)
      a = put(l1(1, dtype=F32), one(x, me))
      b = put(l1(1, dtype=F32), send(a, top.where(0, coord(core_x(), core_y() - 1)), bottom.where(0, coord(core_x(), core_y() + 1))))
      return when(core_y() < 9, one(y, me).store(b))
    np.testing.assert_array_equal(run(up, (10, 16, 16), x, cores=10, launches=2)[:9], x[1:10])
  def test_dst16(self):
    # both halves of Dst as 32 bf16 tiles each. The bf16 output is read as pairs in a f32 buffer
    x = rand(6, 4, 16, 16)
    def kern(at):
      def k(y, x):
        i = UOp.range(6, 0)
        d = put(dst(4, at=at, dtype=BF16), put(l1(4, dtype=BF16, depth=2), tiles(x, 6, 4, dtype=BF16)[i]))
        return tiles(y, 6, 4, dtype=BF16)[i].store(put(l1(4, dtype=BF16, depth=2), pack(d, relu=True))).end(i)
      return kernel("dst16", k, 1)
    for at in (0, 4, 28):
      y = Tensor.custom_kernel(Tensor(np.zeros(x.size, np.uint16)).realize(), Tensor(bf16(x).reshape(-1)).realize(), fxn=kern(at))[0]
      with self.subTest(at=at): np.testing.assert_array_equal(f32(y.numpy()).reshape(x.shape), np.maximum(x, 0))
  def test_l1_acc(self):
    A, B, k = rand(6, 4, 4, 16, 16), rand(6, 4, 4, 16, 16, seed=1), 6
    def kern(y, a, b):
      o, i = UOp.range(k, 0), UOp.range(4, 1)
      acc = accumulate(dst(4, 4), (i,), lambda acc: mvmul(put(l1(4, 4, dtype=BF16, depth=2), b[o])[i], put(l1(4, 4, dtype=BF16, depth=2), a[o])[i],
                                                          acc), outer=(o,))
      c = l1(4, 4, dtype=F32)
      return y.store(c.after(c.store(pack(acc, l1_acc=o > 0)).end(o)))
    close(run(kern, (4, 4, 16, 16), bf16(A), bf16(B)), np.einsum("okmri,oknic->mnrc", A, B), 2e-3)

  # ***** SFPU *****
  def test_sfpu(self):
    x = np.random.default_rng(0).uniform(-4, 4, (3, 16, 16)).astype(np.float32)
    pos = np.abs(x) + 0.1
    for name,op,f,a,tol in [
      ("relu", lambda v: v.maximum(0.0), lambda x: np.maximum(x, 0), x, 0),
      ("clip", lambda v: v.maximum(-1.0).minimum(1.5), lambda x: x.clip(-1, 1.5), x, 0),
      ("poly", lambda v: v*v*0.3 - v*1.7 + 2.25, lambda x: x*x*0.3 - x*1.7 + 2.25, x, 1e-6), ("sub", lambda v: 3.0 - v*v, lambda x: 3 - x*x, x, 1e-6),
      ("where", lambda v: (v < 0.7).where(v*2.0, v - 5.0), lambda x: np.where(x < 0.7, x*2, x-5), x, 1e-6),
      ("abs", L.fabs, np.abs, x, 0), ("recip", M.recip, lambda x: 1/x, pos, 1e-6), ("exp", M.exp, np.exp, x, 1e-5),
      ("sigmoid", M.sigmoid, lambda x: 1/(1+np.exp(-x)), x, 1e-5),
      ("int", lambda v: ((v.bitcast(dtypes.int32) >> 23) + 3).cast(F32), lambda x: ((x.view(np.int32) >> 23) + 3).astype(np.float32), x, 0)]:
      with self.subTest(op=name): close(unary(lambda d: sfpu(op, d), a), f(a).astype(np.float32), tol)
  def test_sfpu_conditions(self):
    # floats with equal ones, both zeros and infinities, ints of any sign and size, and values next to each other
    rng = np.random.default_rng(0)
    fs = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, 1.5, np.nextafter(np.float32(1.5), 2), 1e-30, -1e30], np.float32)
    ns = np.array([0, 1, -1, 5, -5, 2**31-1, -2**31+1, -2**31+2, 1 << 24, -(1 << 24) - 1], np.int32)
    c0, c1 = 1.5, -5
    for vals, dt, c in ((fs, F32, c0), (ns, dtypes.int32, c1)):
      a, b = (vals[rng.integers(0, len(vals), (1, 16, 16))] for _ in range(2))
      # -0.0 < 0.0 in the SFPU's order
      lt = (lambda x, y: (x < y) | (np.signbit(x) & ~np.signbit(y) & (x == y))) if dt is F32 else np.less
      def kern(op):
        def k(y, a, b):
          da, db = (put(dst(1, at=i, depth=1, dtype=dt), put(l1(1, dtype=dt), tiles(x, 1, dtype=dt))) for i,x in enumerate((a, b)))
          return y.store(put(l1(1, dtype=F32), put(dst(1, at=2, depth=1), sfpu(lambda x, y: op(x, y).cast(F32), da, db))))
        return k
      for name,op,f in [
        ("lt", lambda x, y: x < y, lt), ("ge", lambda x, y: (x < y).logical_not(), lambda x, y: ~lt(x, y)),
        ("eq", lambda x, y: x.eq(y), np.equal),
        ("ne", lambda x, y: x.ne(y), np.not_equal), ("lt const", lambda x, y: x < c, lambda x, y: x < c),
        ("const lt", lambda x, y: y.const_like(c) < x, lambda x, y: c < x), ("eq const", lambda x, y: x.eq(c), lambda x, y: x == c),
        ("eq 0", lambda x, y: x.eq(0), lambda x, y: x == 0), ("ne 0", lambda x, y: x.ne(0), lambda x, y: x != 0),
        ("and", lambda x, y: (x < y) & (y < c).logical_not(), lambda x, y: lt(x, y) & ~(y < c)),
        ("or", lambda x, y: (x < y) | x.eq(c), lambda x, y: lt(x, y) | (x == c)),
        ("not or", lambda x, y: ((x < y) | x.eq(c)).logical_not(), lambda x, y: ~(lt(x, y) | (x == c))),
        ("xor", lambda x, y: (x < y) ^ (x < c), lambda x, y: lt(x, y) ^ (x < c)),
        ("and of ors", lambda x, y: ((x < y) | y.eq(c)) & (x.eq(c) | (y < c)), lambda x, y: (lt(x, y) | (y == c)) & ((x == c) | (y < c))),
        ("where", lambda x, y: (x < c).where(x.eq(y), y < c), lambda x, y: np.where(x < c, x == y, y < c))]:
        with self.subTest(dtype=dt.name, op=name):
          np.testing.assert_array_equal(run(kern(op), (1, 16, 16), a.view(np.float32), b.view(np.float32)), f(a, b).astype(np.float32))
  def test_sfpu_int(self):
    rng = np.random.default_rng(0)
    x, z = rng.integers(-2**31+1, 2**31, (2, 16, 16), dtype=np.int32), rng.integers(-20, 20, (2, 16, 16), dtype=np.int32)
    edge = [0.0, -0.0, 0.99999994, -0.99999994, 1, -1, 2**24+2, 1e-30, 8388609]
    fl = np.concatenate([edge, rng.uniform(-3, 3, 200), rng.uniform(-2**31, 2**31, 200), rng.uniform(-1e5, 1e5, 103)]).astype(np.float32)
    fl = fl.reshape(2, 16, 16)
    def tint(a): return a.view(np.int32).astype(np.int64)
    for name,op,f,a in [
      ("max", lambda v: v.maximum(-7), lambda a: np.maximum(a, -7), z), ("min", lambda v: v.minimum(-7), lambda a: np.minimum(a, -7), z),
      ("max2", lambda v: v.maximum(v*-1 - 3), lambda a: np.maximum(a, -a-3), z),
      ("min2", lambda v: v.minimum(-v - 3), lambda a: np.minimum(a, -a-3), z),
      ("max big", lambda v: v.maximum(123456789), lambda a: np.maximum(a, 123456789), x),
      ("add", lambda v: v + 2047 - 2048 + 100000 - v*8, lambda a: a + 99999 - a*8, z),
      ("lt neg", lambda v: (v < -1000000007).where(v, 3), lambda a: np.where(a < -1000000007, a, 3), x),
      ("cast", lambda v: v.bitcast(F32).cast(dtypes.int32),
       lambda a: np.trunc(a.view(np.float32)).astype(np.int64), fl.view(np.int32)),
      ("fmin", lambda v: v.bitcast(F32).minimum(1.5).bitcast(dtypes.int32),
       lambda a: np.minimum(a.view(np.float32), np.float32(1.5)).view(np.int32), fl.view(np.int32)),
      ("lane", lambda v: L.lane() + (v & 0), lambda a: np.arange(256).reshape(1, 16, 16) + a*0, x),
      ("lane lt", lambda v: (L.lane() < 37).where(L.lane()*2, v), lambda a: np.where((n:=np.arange(256).reshape(1, 16, 16)) < 37, n*2, a), x)]:
      def kern(y, x):
        d = put(dst(2, depth=1, dtype=dtypes.int32), put(l1(2, dtype=dtypes.int32), tiles(x, 2, dtype=dtypes.int32)))
        return tiles(y, 2, dtype=dtypes.int32).store(put(l1(2, dtype=dtypes.int32), put(d, sfpu(op, d))))
      with self.subTest(op=name):
        np.testing.assert_array_equal(tint(run(kern, (2, 16, 16), a.view(np.float32))), np.broadcast_to(f(a), a.shape))
  def test_sfpu_lane_rows(self):
    for r in (1, 2, 4, 8, 16):
      for n in (1, 3):
        def kern(y, x):
          d = put(dst(n, depth=1), put(l1(n, dtype=F32), x))
          e = dst(n, depth=1, rows=r)
          return y.store(put(l1(n, dtype=F32), dst(n, depth=1).after(put(e.after(d), sfpu(lambda v: L.lane().cast(F32), e.after(d))))))
        got = run(kern, (n, 16, 16), np.zeros((n, 16, 16), np.float32))
        with self.subTest(rows=r, tiles=n): np.testing.assert_array_equal(got[:, :r], np.broadcast_to(np.arange(16*r).reshape(r, 16), (n, r, 16)))
  def test_sfpu_rows(self):
    # the rows of a tile past its own hold what the unpack of 16 rows left there, and stay as they are from the next group of 4 on
    x = np.random.default_rng(0).standard_normal((3, 16, 16)).astype(np.float32)
    for r in (1, 2, 4, 8, 16):
      for n in (1, 3):
        def kern(y, x):
          d = put(dst(n, depth=1), put(l1(n, dtype=F32), x))
          e = dst(n, depth=1, rows=r)
          e = put(e.after(d), sfpu(lambda v: v*3.0 + 1.0, e.after(d)))
          return y.store(put(l1(n, dtype=F32), dst(n, depth=1).after(e)))
        got, ref = run(kern, (n, 16, 16), x[:n]), x[:n].copy()
        ref[:, :(r+3)//4*4] = ref[:, :(r+3)//4*4]*3 + 1
        with self.subTest(rows=r, tiles=n): close(got, ref, 1e-6)
  # ***** within Dst *****
  def within(self, op, x, out, rows=16, dtype=F32) -> np.ndarray:
    """op(d, e) into e, of the first `rows` rows of the tiles of x, d, with what the other rows held in the way. out: (tiles, rows) of e"""
    n, (m, r) = x.shape[0], out
    def kern(y, x):
      d = put(dst(n, depth=1, dtype=dtype), put(l1(n, dtype=dtype), tiles(x, n, dtype=dtype)))
      # the rows of e that no op writes are read all the same
      e = put(full:=dst(m, at=8, depth=1, dtype=dtype), sfpu(lambda: UOp.const(0, dtype), like=full))
      e2 = dst(m, at=8, depth=1, rows=r, dtype=dtype)
      v = op(dst(n, depth=1, rows=rows, dtype=dtype).after(d, e), e2)
      return tiles(y, m, dtype=dtype).store(put(l1(m, dtype=dtype), dst(m, at=8, depth=1, dtype=dtype).after(put(e2, v))))
    dt = np.float32 if dtype is F32 else np.int32
    return run(kern, (m, 16, 16), x.view(np.float32)).view(dt)[:, :r]
  def test_reduce(self):
    x = np.random.default_rng(0).uniform(-1, 2, (4, 16, 16)).astype(np.float32)
    for op,f in ((Ops.ADD, np.sum), (Ops.MAX, np.max)):
      for rows in (1, 2, 4, 8, 16):
        for axis,m,r in (((2,), 4, rows), ((1, 2), 4, 16), ((1, 2), 4, 8), ((1, 2), 4, 1), ((0,), 1, rows), ((0, 2), 1, rows), ((0, 1, 2), 2, 16)):
          got = self.within(lambda d, e: dst_reduce(d, op, e, axis), x, (m, r), rows)
          with self.subTest(op=op, rows=rows, axis=axis, out=r):
            close(got, np.broadcast_to(f(x[:, :rows].astype(np.float64), axis=axis, keepdims=True), (m, r, 16)), 2e-7 if op is Ops.ADD else 0)
  def test_reduce_int(self):
    x = np.random.default_rng(0).integers(-10**6, 10**6, (2, 16, 16), dtype=np.int32)
    for op,f in ((Ops.ADD, np.sum), (Ops.MAX, np.max)):
      with self.subTest(op=op):
        np.testing.assert_array_equal(self.within(lambda d, e: dst_reduce(d, op, e), x, (2, 16), dtype=dtypes.int32),
                                      np.broadcast_to(f(x, axis=(1, 2), keepdims=True), x.shape))
  def test_bcast(self):
    x = np.random.default_rng(0).standard_normal((3, 16, 16)).astype(np.float32)
    B = tt.Broadcast
    for rows in (1, 4, 8, 16):
      for kind,row in ((B.SCALAR, 0), (B.SCALAR, rows-1), (B.ROW, 0), (B.ROW, rows-1), (B.COLUMN, 0)):
        for n,m in ((3, 3), (1, 3)):
          for r in ((rows,) if kind is B.COLUMN else (1, 4, 8, 16)):
            src = x[:n, :rows] if kind is B.COLUMN else x[:n, row:row+1]
            ref = np.broadcast_to(src if kind is B.ROW else src[:, :, :1], (m, r, 16))
            with self.subTest(kind=kind.name, row=row, rows=rows, to=(m, r), tiles=n):
              np.testing.assert_array_equal(self.within(lambda d, e: dst_bcast(d, kind, e, row), x[:n], (m, r), rows), ref)
  def test_bcast_int(self):
    x = np.random.default_rng(0).integers(-2**31, 2**31, (1, 16, 16), dtype=np.int32)
    got = self.within(lambda d, e: dst_bcast(d, tt.Broadcast.ROW, e, 3), x, (1, 16), dtype=dtypes.int32)
    np.testing.assert_array_equal(got, np.broadcast_to(x[:, 3:4], x.shape))
  def test_math(self):
    rng = np.random.default_rng(0)
    def lin(a, b): return rng.uniform(a, b, (8, 16, 16)).astype(np.float32)
    def log(a, b): return (2.0**rng.uniform(a, b, (8, 16, 16))).astype(np.float32)
    def sigmoid(x): return 1/(1 + np.exp(-x))
    def gelu(x): return x*sigmoid(math.sqrt(8/math.pi)*(x + 0.044715*x**3))
    for name,f,x,tol in [
      ("recip", lambda x: 1/x, log(-126, 104), 2.5e-7), ("recip", lambda x: 1/x, -log(-126, 104), 2.5e-7),
      ("recip_fast", lambda x: 1/x, log(-126, 104), 3.5e-5),
      ("exp2", np.exp2, lin(-126, 128), 2e-7), ("exp2_fast", np.exp2, lin(-126, 127.9), 8e-5), ("exp", np.exp, lin(-10, 10), 2.5e-7),
      ("exp", np.exp, lin(-87.3, 88.7), 1e-6), ("log2", np.log2, log(-126, 128), 4e-7), ("log2", np.log2, lin(0.9, 1.1), 4e-7),
      ("rsqrt", lambda x: x**-0.5, log(-126, 128), 1.5e-7), ("rsqrt_fast", lambda x: x**-0.5, log(-126, 128), 3e-5),
      ("sqrt", np.sqrt, log(-126, 128), 1.5e-7), ("sigmoid", sigmoid, lin(-70, 80), 1.2e-6), ("tanh", np.tanh, lin(-30, 30), 9e-7),
      ("tanh", np.tanh, log(-60, 0), 9e-7), ("silu", lambda x: x*sigmoid(x), lin(-20, 20), 6e-7), ("gelu", gelu, lin(-3, 10), 1e-6)]:
      with self.subTest(f=name): np.testing.assert_allclose(unary(lambda d: sfpu(getattr(M, name), d), x), f(x.astype(np.float64)), rtol=tol, atol=0)
    x = lin(-10, 10)
    for name,op,f,tol in [
      ("tanh", lambda d: sfpu(M.tanh_fast, d), np.tanh, 1.25e-2), ("tanh tile", M.tanh_tile, np.tanh, 1.25e-2),
      ("sigmoid", lambda d: sfpu(M.sigmoid_fast, d), sigmoid, 6.5e-3), ("silu", lambda d: sfpu(M.silu_fast, d), lambda x: x*sigmoid(x), 1.3e-2)]:
      with self.subTest(fast=name): np.testing.assert_allclose(unary(op, x), f(x), atol=tol, rtol=0)
    np.testing.assert_allclose(unary(M.recip_tile, x), 1/x, rtol=5.7e-3)
    # past the ends, and the ops of tinygrad that are these functions
    s = np.zeros((1, 16, 16), np.float32)
    s[0, 0, :6] = [0, -1e30, 1e30, -127, 128, 1]
    for name,ref in (("exp2", [1, 0, np.inf, 0, np.inf, 2]), ("sigmoid", [0.5, 0, 1, 0, 1, sigmoid(1)]), ("tanh", [0, -1, 1, -1, 1, np.tanh(1)])):
      with self.subTest(ends=name): np.testing.assert_allclose(unary(lambda d: sfpu(getattr(M, name), d), s)[0, 0, :6], ref, rtol=1e-6)
    x = lin(0.5, 4)
    got = unary(lambda d: sfpu(lambda v: v.sqrt()*v.log2() + v.exp2() + v.reciprocal(), d), x)
    np.testing.assert_allclose(got, np.sqrt(x)*np.log2(x) + np.exp2(x) + 1/x, rtol=1e-6)
  def test_hardware_lregs(self):
    # the firmware loads -1.0 in 11, the others are constant
    for n,ref in ((8, 0.8373), (9, 0.0), (10, 1.0), (11, -1.0)):
      got = unary(lambda d: sfpu(lambda v: L.lreg(n), d), np.zeros((1, 16, 16), np.float32))
      with self.subTest(lreg=n): np.testing.assert_array_equal(got, np.float32(ref) if n != 8 else got[0, 0, 0])
    x = np.zeros((1, 16, 16), np.float32)
    got = unary(lambda d: sfpu(lambda v: L.lreg(15, dtypes.int32).cast(F32), d), x)
    np.testing.assert_array_equal(got[0], np.tile(np.arange(4).repeat(16).reshape(4, 16)*16 + np.arange(16)//2*2, (4, 1)))
  def test_sfpu_full(self):
    # exactly 8 live values, and 5 constants besides 0 and 1
    x = np.random.default_rng(0).uniform(-2, 2, (1, 16, 16)).astype(np.float32)
    def op(v):
      ps = [v]
      for _ in range(6): ps.append(ps[-1]*v)
      return sum((p*c for p,c in zip(ps[::-1][1:], (0.5, 0.25, -0.75, 1.5, 2.5, 3.0))), ps[-1])
    close(unary(lambda d: sfpu(op, d), x), op(x.astype(np.float64)), 1e-6)
  def test_sfpu_two_operands(self):
    a, b = rand(2, 16, 16), rand(2, 16, 16, seed=1)
    def kern(y, a, b):
      da, db = put(dst(2, at=0, depth=1), put(l1(2, dtype=F32), a)), put(dst(2, at=4, depth=1), put(l1(2, dtype=F32), b))
      out = dst(2, at=8, depth=1)
      return y.store(put(l1(2, dtype=F32), put(out, sfpu(lambda p, q: p*q + (p < q).where(p, q), da, db))))
    close(run(kern, a.shape, a, b), a*b + np.minimum(a, b), 1e-6)
  def test_sfpu_l1_scalar(self):
    # values loaded from L1 by the math thread: from DRAM, by loop, and one that a pack has just left there
    x, s = rand(6, 8, 16), rand(1, 16, 16, seed=1)
    n = np.zeros((1, 16, 16), np.float32)
    n[0, 0, :6] = np.array([3, 0, 5, 1, 4, 2], np.int32).view(np.float32)
    def kern(y, x, s, n):
      i, ls, ln = UOp.range(6, 0), put(l1(1, dtype=F32), s), put(l1(1, dtype=dtypes.int32), tiles(n.base, 1, dtype=dtypes.int32))
      d = put(dst(1, rows=8, depth=1), put(l1(1, dtype=F32, rows=8, depth=2), one(x, i)))
      m = put(l1(1, dtype=F32, rows=8), d)
      d = put(d, sfpu(lambda v, a, b, k: v*a + b + k.cast(F32), d, scalar(ls[0, 1, scalar(ln[0, 0, i])]), scalar(m[0, 2, 3]), scalar(ln[0, 0, i])))
      return one(y, i).store(put(l1(1, dtype=F32, rows=8, depth=2), d)).end(i)
    k = np.array([3, 0, 5, 1, 4, 2])
    close(run(kern, x.shape, x, s, n), x*s[0, 1, k][:, None, None] + x[:, 2:3, 3:4] + k[:, None, None], 1e-6)
  def test_sfpu_transpose(self):
    # a lane vector is 4 rows of 8: twice transposed is the identity, once isn't, and values live across it stay
    x = np.random.default_rng(0).standard_normal((1, 16, 16)).astype(np.float32)
    def op(v):
      t = L.transpose4(v, v + 1.0, v + 2.0, v + 3.0)
      u = L.transpose4(*t)
      return u[0]*4.0 + u[3]
    close(unary(lambda d: sfpu(op, d), x), x*5 + 3, 1e-6)
    once = unary(lambda d: sfpu(lambda v: L.transpose4(v, v + 1.0, v + 2.0, v + 3.0)[0], d), x)
    # row j of the first is row 0 of the j'th
    close(once, np.concatenate([np.repeat(x[:, r:r+1], 4, 1) + np.arange(4, dtype=np.float32)[None, :, None] for r in range(0, 16, 4)], 1), 1e-6)
  def test_sfpmacro(self):
    # load, 1*x + 1 in the MAD unit, store, each a cycle after the last. The sum goes through LReg[16]: the next load is in LReg[0] by then
    x = np.random.default_rng(0).standard_normal((3, 16, 16)).astype(np.float32)
    mad = tt.SFPMAD(a=int(tt.LReg.ONE), b=0, c=int(tt.LReg.ONE))
    got = unary(lambda d: sfpmacro(d, (tt.SFPLOADMACRO(lreg=0, format=tt.SfpuFormat.FP32),), (mad,), (Seq(mad=(0, 0, 0xc0), store=(2, 0x40)),)), x)
    close(got, x + 1, 1e-6)

  # ***** below the ops *****
  def test_raw_tensix(self):
    x = np.random.default_rng(0).standard_normal((2, 16, 16)).astype(np.float32)
    ws = tuple(w for a in range(0, 16, 2) for w in (tt.SFPLOAD(lreg=1, format=tt.SfpuFormat.FP32, addr=a), tt.SFPMOV(src=1, dest=1, mode=1),
                                                     tt.SFPSTORE(lreg=1, format=tt.SfpuFormat.FP32, addr=a)))
    close(unary(lambda d: raw_tensix(d, MATH, ws, d), x), -x, 0)
  def scalars(self, op, x, *vals) -> np.ndarray:
    """op(d, i, *vals as kernel params) in a loop over the tiles of x"""
    n = x.shape[0]
    def k(y, x, *ps):
      i = UOp.range(n, 0)
      d = put(dst(1, depth=1), put(l1(1, dtype=F32, depth=2), tiles(x, n, 1)[i]))
      return tiles(y, n, 1)[i].store(put(l1(1, dtype=F32, depth=2), op(d, i, *ps))).end(i)
    args = [Variable(f"v{j}", -1e30, 1e30, F32).bind(UOp.const(v)) if isinstance(v, float) else Variable(f"v{j}", -2**31, 2**31-1).bind(v)
            for j,v in enumerate(vals)]
    y = run_kernel(kernel("s", k, 1), Tensor(np.zeros(x.size, np.float32)).realize(), Tensor(x.reshape(-1)).realize(), *args)[0].realize()
    Device[Device.DEFAULT].synchronize()
    return y.numpy().reshape(x.shape)
  def test_raw_dyn(self):
    # an instruction the RISC completes besides SFPLOADI: which Dst rows are loaded
    x = np.random.default_rng(0).standard_normal((4, 16, 16)).astype(np.float32)
    def op(d, i, k):
      ws = (dyn(tt.SFPLOAD(lreg=1, format=tt.SfpuFormat.FP32), i*4 + k), tt.SFPSTORE(lreg=1, format=tt.SfpuFormat.FP32, addr=0),
            tt.SFPMOV(src=1, dest=1, mode=1), dyn(tt.SFPSTORE(lreg=1, format=tt.SfpuFormat.FP32), i*4 + k))
      return put(d, raw_tensix(d, MATH, ws, d))
    ref = x.copy()
    for i in range(4):
      ref[i, :4, ::2] = x[i, 4*i:4*i+4, 1::2]
      ref[i, 4*i:4*i+4, 1::2] = -x[i, 4*i:4*i+4, 1::2]
    np.testing.assert_array_equal(self.scalars(op, x, 2), ref)
  def test_scalar(self):
    x = np.random.default_rng(0).standard_normal((4, 16, 16)).astype(np.float32)
    t = np.arange(4, dtype=np.float32)[:, None, None]
    for name,op,f,vals in [
      ("float", lambda d, i, a: sfpu(lambda v, a: v*a, d, a), lambda a: x*np.float32(a), (-1.2345678,)),
      ("int", lambda d, i, a: sfpu(lambda v, a: v + a.cast(F32), d, a), lambda a: x + a, (-98765,)),
      ("range", lambda d, i, a: sfpu(lambda v, a: v + a.cast(F32), d, i*a - 3), lambda a: x + t*a - 3, (70001,)),
      ("two", lambda d, i, a, b: sfpu(lambda v, a, b: v*a + b, d, a, b), lambda a, b: x*np.float32(a) + np.float32(b), (3.3, -1e-3)),
      ("fill", lambda d, i, a: sfpu(lambda a: a, a, like=d), lambda a: np.full_like(x, a), (7.77,)),
      ("raw", lambda d, i, a: sfpu(lambda v: v*L.lreg(13), put(d, raw_tensix(d, MATH, (*load_lreg(0, a), tt.SFPCONFIG(target=13)), d))),
       lambda a: x*np.float32(a), (0.123,))]:
      with self.subTest(op=name): close(self.scalars(lambda d, i, *ps: put(d, op(d, i, *ps)), x, *vals), f(*vals), 1e-6)
  def test_raw_rv32(self):
    at = 0x100000
    def kern(y):
      buf = l1(1, dtype=F32, at=at)
      return y.store(put(buf, raw_rv32(buf, BRISC, (mem_st(at, 0x40490fdb), mem_st(at + 1020, 0x3f800000), FENCE))))
    got = run(kern, (1, 16, 16))
    self.assertEqual((got[0, 0, 0], got[0, 15, 15]), (np.float32(math.pi), 1.0))
  def test_raw_rv32_on_every_risc(self):
    # a ring in, a ring out and a loop of its own, on each RISC in turn. The sync is the compiler's, addr() is the slot's address
    n, x = 9, np.random.default_rng(0).integers(-1000, 1000, (9, 16, 16)).astype(np.int32)
    k = np.arange(16, dtype=np.int32).reshape(1, 16) * 7
    for risc in (UNPACK, MATH, PACK, BRISC, NCRISC):
      def kern(y, x, k):
        i, j = UOp.range(n, 0), UOp.range(256, 1, dtype=dtypes.int)
        a, lk, o = put(l1(1, dtype=I32, depth=2), one(x, i)), put(l1(rows=1, dtype=I32), k), l1(1, dtype=I32, depth=2)
        st = (j, mem_st(addr(o) + j*4, mem_ld(addr(a) + j*4, dt=I32)*3 + scalar(lk[0, j % 16]) + i), UOp(Ops.NOOP).end(j))
        return one(y, i).store(put(o, raw_rv32(o, risc, st, a))).end(i)
      with self.subTest(risc=risc):
        np.testing.assert_array_equal(run(lambda y, *a: kern(y.bitcast(I32), *a), x.shape, x, k, launches=2).view(np.int32),
                                      x*3 + np.tile(k[0], 16).reshape(16, 16) + np.arange(n, dtype=np.int32)[:, None, None])
  def raw_unpack(self, d, la, fmt, out_bytes, n, pitch=0):
    """n datums of la to the rows of Dst from 0 on, in an UNPACR whose registers and counters are all set here"""
    up, adc = cfg.UNPACK[0], tt.Adc.UNPACK0
    return raw_rv32(d, UNPACK, (
      config(up.in_fmt(fmt), up.out_fmt(fmt), up.context_in_fmt[0](fmt), up.context_out_fmt[0](fmt), up.x_dim(n), up.tile_x_dim[0](n), up.y_dim(1),
             up.z_dim(1), up.transpose(0), up.row_stride(16*out_bytes), up.face_stride(n*out_bytes), up.unpack_to_dst[0](1), up.dst_addr[0](64),
             up.tileize_mode(int(pitch > 0)), up.tileize_row_pitch(pitch // 16), cfg.THREAD.srca_override_addr(0)),
      config_dyn(up.base_addr[0], (addr(la) >> 4) - 1),
      *tx(tt.SETADCZW(counters=adc, mask=15), tt.SETADCXY(counters=adc, mask=11), tt.SETADCXX(counters=adc, x_end=n-1),
          tt.UNPACR(unpacker=0, per_ctx=1, last=1))), la)
  def test_raw_unpack(self):
    # block floats, and rows of a wider buffer (32 columns at once: row i is Dst's rows 2i and 2i+1), as registers. bfp and tileize say the same
    w = unpack_bfp(pack_bfp(rand(3, 4, 16, 16), 4), 4)
    def blocks(y, w):
      i, d = UOp.range(3, 0), dst(4, dtype=BF16, depth=1)
      lw = put(l1(rows=36, dtype=U8, depth=2), tiles(w, 3, rows=36)[i])
      return tiles(y, 3, 4, dtype=BF16)[i].store(put(l1(4, dtype=BF16, depth=2),
                                                     put(d, self.raw_unpack(d, lw, cfg.DataFormat.BFP4_B, 1, 1024)))).end(i)
    y = Tensor.custom_kernel(Tensor(np.zeros(w.size, np.uint16)).realize(), Tensor(pack_bfp(w, 4).reshape(-1)).realize(), fxn=kernel("b", blocks, 1))[0]
    np.testing.assert_array_equal(f32(y.numpy()).reshape(w.shape), w)
    x = np.random.default_rng(0).standard_normal((16, 6, 1, 16)).astype(np.float32)
    def rows(y, x):
      d, la = dst(2, depth=1), put(l1(16, 6, rows=1, dtype=F32), x)
      return y.store(put(l1(2, dtype=F32), put(d, self.raw_unpack(d, la[:, 3:5], cfg.DataFormat.FLOAT32, 4, 512, 6*64))).reshape(16, 2, 1, 16))
    np.testing.assert_array_equal(run(rows, (16, 2, 1, 16), x), x[:, 3:5])
  def test_raw_noc(self):
    # the NoC library's own calls, each core for itself: rows with a pitch from DRAM, sent from one buffer to the next with a flag, rows back
    x = np.random.default_rng(0).standard_normal((8, 20, 1, 16)).astype(np.float32)
    def rows(size, n, pitch, stride): return rodata(struct.pack("<5I", size, n, pitch, stride, cfg.NO_LIMIT))
    def kern(py, px):
      me, y = core_id(4), tiles(py, 4, 8, 3, rows=1)
      a, b, flag = l1(8, 3, rows=1, dtype=F32), l1(8, 3, rows=1, dtype=F32), l1(rows=1, dtype=I32)
      a = put(a, raw_rv32(a, BRISC, (fw_call(cfg.FW_DMA2D, px, (me + 2)*64, addr(a), rows(192, 8, 20*64, 192), 0, 0),)))
      f = put(flag, raw_rv32(flag, NCRISC, (mem_st(addr(flag), 0), FENCE)))
      b = put(b, raw_rv32(b, NCRISC, (fw_call(cfg.FW_SEND, coord(core_x(), core_y()), addr(b), addr(a), 8*192, addr(f), 7, 0, 0),
                                      fw_call(cfg.FW_WAIT, addr(f), 7), poll:=UOp.range(UOp(Ops.NOOP), 9, dtype=dtypes.void),
                                      UOp(Ops.NOOP).backedge(poll, mem_ld(addr(f)) < 7)), a, f))
      return y[me].store(raw_rv32(y[me], NCRISC, (fw_call(cfg.FW_DMA2D, py, me*8*192, addr(b), rows(192, 8, 192, 192), 0, 0),), b))
    y = Tensor.custom_kernel(Tensor(np.zeros(4*8*3*16, np.float32)).realize(), Tensor(x.reshape(-1)).realize(), fxn=kernel("noc", kern, 4))[0]
    np.testing.assert_array_equal(y.numpy().reshape(4, 8, 3, 1, 16), np.stack([x[:, 2+c:5+c] for c in range(4)]))
  def test_triangular(self):
    # the inner loop is one longer each time, and none the first
    n, x = 6, rand(6, 16, 16)
    for depth in (1, 2):
      def kern(y, x):
        t, i = (t:=UOp.range(n, 0)), UOp.range(t, 1)
        a = put(l1(1, dtype=BF16, depth=depth), one(x, i))
        acc = accumulate(dst(1), (i,), lambda acc: elwadd(a, a, acc, add=True), outer=(t,))
        return one(y, t).store(put(l1(1, dtype=F32, depth=2), acc)).end(t)
      with self.subTest(depth=depth): close(run(kern, x.shape, bf16(x)), np.stack([2*x[:t].sum(0) for t in range(n)]), 2e-2)
  def test_bitcast(self):
    x = np.random.default_rng(0).standard_normal((1, 16, 16)).astype(np.float32)
    def kern(y, x):
      d = put(dst(1, depth=1), put(l1(1, dtype=F32), x))
      i = dst(1, at=1, dtype=dtypes.int32, depth=1)
      return y.store(put(l1(1, dtype=F32), dst_bitcast(put(i, sfpu(lambda v: (v + 5) - 5, dst_bitcast(d, dtypes.int32))), F32)))
    # an int32 in Dst is the 32 bits it is in L1
    np.testing.assert_array_equal(run(kern, x.shape, x), x)

  # ***** memory *****
  def test_l1_reuse(self):
    # three phases whose buffers need 3 x 600 KB: the later ones take the place of the earlier, thrice over
    n = 600
    x = np.random.default_rng(0).standard_normal((3, n, 16, 16)).astype(np.float32)
    def kern(y, x):
      last = None
      for p in range(3):
        i = UOp.range(n, p)
        b = l1(n, dtype=F32)
        src = x[p] if last is None else x[p].after(last)
        w = put(b, src)
        d = put(dst(1, depth=1), one(w, i))
        last = one(y, p, i).store(put(l1(1, dtype=F32, depth=2), pack(d, relu=p == 1))).end(i)
      return last
    ref = x.copy()
    ref[1] = np.maximum(ref[1], 0)
    np.testing.assert_array_equal(run(kern, x.shape, x, launches=3), ref)

  def test_many_dst_buffers(self):
    # 14 operands, each its own Dst buffer: more hand-overs than semaphores. All apart, or taking turns in one place, in a loop in a loop
    m = 14
    x = rand(3, 5, m, 16, 16)
    w = 1 + np.arange(m, dtype=np.float32)
    for place in ("apart", "in turn", "by two"):
      def kern(y, x):
        g, i = UOp.range(3, 0), UOp.range(5, 1)
        t = put(dst(1, at=0, depth=1), put(l1(1, dtype=F32, depth=2), x[g, i, 0:1]))
        for j in range(1, m):
          b = put(dst(1, at={"apart": j, "in turn": 1, "by two": 1 + j % 2}[place], depth=1), put(l1(1, dtype=F32, depth=2), x[g, i, j:j+1]))
          t = put(t, sfpu(lambda p, q: p + q*float(w[j]), t, b))
        return y[g, i].reshape(1, 16, 16).store(put(l1(1, dtype=F32, depth=2), t)).end(i).end(g)
      with self.subTest(place=place): close(run(kern, (3, 5, 16, 16), x, launches=3), np.einsum("gimrc,m->girc", x, w), 1e-6)

  # ***** many cores *****
  def test_grid(self):
    x = np.random.default_rng(0).standard_normal((grid().workers, 16, 16)).astype(np.float32)
    def kern(y, x):
      c = core_x()*10 + core_y()
      return one(y, core_id()).store(put(l1(1, dtype=F32), one(x, c)))
    np.testing.assert_array_equal(run(kern, x.shape, x, cores=grid().workers), x)
  def test_share(self):
    # each core packs the sum of its row's and its column's tiles, read by one core of each
    n, cols, rows = 9, 13, 10
    a, b = rand(rows, n, 2, 16, 16), rand(cols, n, 2, 16, 16, seed=1)
    for depth in (1, 2, 4):
      def kern(y, a, b):
        i = UOp.range(n, 0)
        la = put(l1(2, dtype=BF16, depth=depth), share(a[core_y(), i], mcast_row(cols)))
        lb = put(l1(2, dtype=BF16, depth=depth), share(b[core_x(), i], mcast_col(rows)))
        d = dst(2)
        return y[core_id(130), i].store(put(l1(2, dtype=F32, depth=2), put(d, elwadd(la, lb, d)))).end(i)
      with self.subTest(depth=depth):
        close(run(kern, (130, n, 2, 16, 16), bf16(a), bf16(b), cores=130, launches=5), a[np.arange(130) % 10] + b[np.arange(130) // 10], 1e-2)
  def test_share_stream(self):
    # a loop that only shares is one FW_STREAM
    n, cols = 40, 13
    a = rand(10, n, 2, 16, 16)
    def kern(y, a):
      i = UOp.range(n, 0)
      got = put(l1(2, dtype=BF16, depth=4), share(tiles(a, 10, n, 2, dtype=BF16)[core_y(), i], mcast_row(cols)))
      return tiles(y, 130, n, 2, dtype=BF16)[core_id(130), i].store(got).end(i)
    y, ta = Tensor(np.zeros(130*n*512, np.uint16)).realize(), Tensor(bf16(a).reshape(-1)).realize()
    for _ in range(5):
      y = Tensor.custom_kernel(y, ta, fxn=kernel("stream", kern, 130))[0].realize()
      Device[Device.DEFAULT].synchronize()
    np.testing.assert_array_equal(f32(y.numpy()).reshape(130, n, 2, 16, 16), a[np.arange(130) % 10])

  def test_scalar_var_and_uir_and_l2(self):
    x = np.random.default_rng(0).standard_normal((8, 16, 16)).astype(np.float32)
    tx_t = Tensor(x.reshape(-1)).realize()
    def copy_slice(y, x, pos):
      d = put(dst(1, depth=1), put(l1(1, dtype=F32), tiles(x, 8, 1)[pos]))
      return tiles(y, 8, 1)[pos].store(put(l1(1, dtype=F32), put(d, relu(d))))
    k = kernel("copy_slice", copy_slice, 1)
    y = Tensor(np.zeros(x.size, np.float32)).realize()
    out = run_kernel(k, y, tx_t, Variable("pos", 0, 7).bind(3))[0].realize()
    Device[Device.DEFAULT].synchronize()
    ref = np.zeros_like(x); ref[3] = np.maximum(x[3], 0)
    np.testing.assert_array_equal(out.numpy().reshape(x.shape), ref)
    # reload the same kernel from .uir and run at a different runtime pos
    sink = run_kernel(k, Tensor.empty(x.size, dtype=F32), tx_t, Variable("pos", 0, 7).bind(0))[0].uop.src[-1].body
    out2 = run_kernel(load_uir(render_uir(sink, color=False)), Tensor(np.zeros(x.size, np.float32)).realize(), tx_t,
                      Variable("pos", 0, 7).bind(5))[0].realize()
    Device[Device.DEFAULT].synchronize()
    ref2 = np.zeros_like(x); ref2[5] = np.maximum(x[5], 0)
    np.testing.assert_array_equal(out2.numpy().reshape(x.shape), ref2)
    # Layer 2 direct 5-RISC copy of one tile at runtime pos
    def l2_copy(y, x, pos):
      off = (pos * 1024).cast(dtypes.int32)
      return {
        BRISC: [fw_call(cfg.FW_DMA, x, off, 0x20000, 1024, 0x5000, 1), fw_call(cfg.FW_WAIT, 0, 0)],
        NCRISC: [fw_call(cfg.FW_WAIT, 0x5000, 1), fw_call(cfg.FW_DMA, y, off, 0x20000, 1024, 0, 0), fw_call(cfg.FW_WAIT, 0, 0)],
        MATH: [config(cfg.MATH.fp32_dst_acc(1)), *tx(tt.NOP())],
      }
    out3 = run_kernel(kernel_5risc("l2_copy", l2_copy, 1, ctrl=64), Tensor(np.zeros(x.size, np.float32)).realize(), tx_t,
                      Variable("pos", 0, 7).bind(6))[0].realize()
    Device[Device.DEFAULT].synchronize()
    ref3 = np.zeros_like(x); ref3[6] = x[6]
    np.testing.assert_array_equal(out3.numpy().reshape(x.shape), ref3)
    # symbolic loop + symbolic active cores + when() across TinyJit replays
    a = rand(8, 16, 16)
    b = rand(16, 16, 16, seed=1)
    ta, tb = Tensor(bf16(a).reshape(-1)).realize(), Tensor(bf16(b).reshape(-1)).realize()
    def sym_kv(y, x, kv, kv_len, n_cores):
      k = UOp.range(kv_len, 0)
      lx = put(l1(1, dtype=BF16), tiles(x, 8, 1, dtype=BF16)[core_id(8)])
      lk = put(l1(1, dtype=BF16, depth=2), tiles(kv, 16, 1, dtype=BF16)[k])
      acc = accumulate(dst(1, 1), (k,), lambda d: mvmul(lk, lx, d))
      return when(core_id(8) < n_cores, tiles(y, 8, 1)[core_id(8)].store(put(l1(1, dtype=F32), acc)))
    sk = kernel("sym_kv", sym_kv, cores=lambda _y, _x, _kv, _len, nc: nc)
    @TinyJit
    def step(y, x, kv, kv_len, n_cores): return run_kernel(sk, y, x, kv, kv_len, n_cores)[0].realize()
    v_len, v_cores = Variable("kv_len", 1, 16), Variable("n_cores", 1, 8)
    for cl, nc in ((3, 4), (7, 6), (11, 2)):
      y_s = Tensor(np.zeros(8*256, np.float32)).realize()
      step(y_s, ta, tb, v_len.bind(cl), v_cores.bind(nc))  # what a replay returns is the y of the capture, see test_jit_footguns
      Device[Device.DEFAULT].synchronize()
      ref_s = np.zeros((8, 16, 16), np.float32)
      for c in range(nc): ref_s[c] = sum(a[c] @ b[i] for i in range(cl))
      close(y_s.numpy().reshape(8, 16, 16), ref_s, 1e-2)

  def test_one_tile(self):
    # tiles(x, n)[i] is (16, 16) and an l1(1) or dst(1) is (1, 16, 16): a read, a pack, an op and a write between the two shapes
    x = rand(4, 16, 16)
    def kern(y, x):
      i = UOp.range(4, 0)
      d = put(dst(1, depth=1), put(l1(1, dtype=F32, depth=2), x[i]))
      return y[i].store(put(l1(1, dtype=F32, depth=2), put(d, sfpu(lambda v: v + 1.0, d[0])))).end(i)
    close(run(kern, x.shape, x), x + 1.0)

  def test_launch(self):
    # in place: only what the kernel stores to changes, also under a TinyJit
    def add(y, x, n): return tiles(y, 1).store(put(l1(1, dtype=F32), put(d:=put(dst(1, depth=1), put(l1(1, dtype=F32), tiles(x, 1))), sfpu(lambda v, n: v + n, d, n))))
    k, a = kernel("launch_add", add, 1), rand(256)
    x, y, z = Tensor(a).realize(), to_device(np.zeros(256, np.float32), device=Device.DEFAULT), to_device(np.zeros(256, np.float32), device=Device.DEFAULT)
    was = x.uop
    self.assertIs(launch(k, y, x, 1.0)[0], y)
    self.assertIs(x.uop, was)
    launch(k, z, y, 2.0)
    launch(k, y, z, 3.0)  # overwrites what the one before read
    Tensor.realize(y, z)
    close(z.numpy(), a + 3)
    close(y.numpy(), a + 6)
    @TinyJit
    def step(x):
      launch(k, y, x, 1.0)
      launch(k, z, y, 1.0)
      return z.realize()
    for i in range(4): close(step(Tensor(a + i).realize()).numpy(), a + i + 2, 1e-5)
    with self.assertRaisesRegex(ValueError, "use run_kernel"): launch(kernel_5risc("l2", lambda y: {}, 1), y)
    # a number is compiled in, also into UIR, whose other arguments then move up
    y = to_device(np.zeros(256, np.float32), device=Device.DEFAULT)
    def scaled(y, n, x): return add(y, x, n)
    for n in (2, 0.5): close(launch(kernel("launch_scaled", scaled, 1), y, n, x)[0].numpy(), a + n)
    uir = load_uir(render_uir(kernel("launch_scaled", scaled, 1)(UOp.param(0, F32, 256), UOp.param(1, dtypes.int32, (), vmin_vmax=(0, 9), addrspace=AddrSpace.ALU),
                                                                 UOp.param(2, F32, 256)), color=False))
    close(launch(uir, y, 4, x)[0].numpy(), a + 4)

  def test_too_many_cores(self):
    with self.assertRaisesRegex(ValueError, "is for 200 cores"):
      run(lambda y, x: y[core_id(200)].store(put(l1(1, dtype=F32), x[core_id(200)])), (200, 16, 16), rand(200, 16, 16), cores=200)

  def test_matmul(self):
    from examples.bench_matmul import Plan, bench
    for p in (Plan(bm=2, bn=2, k=48, slab=8, tail=16, chunk=8), Plan(cores=20, bm=2, bn=2, k=48, slab=8, tail=16, chunk=8)):
      with self.subTest(cores=p.cores): self.assertLess(bench(p, runs=2)[2], 3e-3)

if __name__ == "__main__": unittest.main()
