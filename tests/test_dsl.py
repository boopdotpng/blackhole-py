"""Tests for tinybh.dsl: each statement is the UOp it says, in the order written."""
import unittest
import numpy as np
from tinybh import Context, Device, Tensor, TinyJit, dtypes
from tinybh.compiler import BRISC, NCRISC, PACK, addr, core_id, elwadd, elwmul, lower, lregs as L, math as M, mvmul, pack, raw_rv32, sfpu, tiles, transpose
from tinybh.compiler.rv32 import FENCE, fw_call, mem_st
from tinybh.hw import cfg
from tinybh.io import pack_bfp, unpack_bfp
from tinybh.dsl import cores, dst, kernel, l1, loop, when
from tinybh.dtype import AddrSpace
from tinybh.ir.ops import Ops, UOp
from examples.gemv import gemv as ref_gemv

F32, BF16, I32 = dtypes.float32, dtypes.bfloat16, dtypes.int32
card = unittest.skipUnless(Device.available(), "needs the card")
def bf16(a:np.ndarray) -> np.ndarray: return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
def f32(a:np.ndarray) -> np.ndarray: return (a.astype(np.uint32) << 16).view(np.float32)
def rand(*s, seed=0) -> np.ndarray: return f32(bf16(np.random.default_rng(seed).standard_normal(s).astype(np.float32)))  # that fits bf16
def on_card(a:np.ndarray) -> Tensor: return Tensor(a.reshape(-1)).realize()
def var(i:int, lo:int, hi:int) -> UOp: return UOp.param(i, dtypes.int, (), vmin_vmax=(lo, hi), addrspace=AddrSpace.ALU)
def stores(sink:UOp) -> list[UOp]: return [u for u in sink.toposort() if u.op is Ops.STORE]

class TestDSL(unittest.TestCase):
  def test_gemv_bit_identical(self):
    @kernel
    def gemv(y, W, x, *, n, blocks, k, chunk):
      core, W, xl = cores(n), tiles(W, n, blocks, k // chunk, chunk, 4, dtype=BF16), l1(tiles(x, k // chunk, chunk, rows=1, dtype=BF16))
      for b in loop(blocks):
        d = dst(4, rows=1)
        d[:] = 0
        for o in loop(k // chunk):
          w = l1(W[core, b, o], depth=2)
          for i in loop(chunk): d[:] = mvmul(w[i], xl[o, i], d)
        tiles(y, n, blocks, 4, rows=1)[core, b] = l1(pack(d, relu=True), depth=2)
    ps = (UOp.param(0, F32, 4*2*64), UOp.param(1, dtypes.uint16, 4*2*32*1024), UOp.param(2, dtypes.uint16, 32*16))
    self.assertEqual(lower.compile_kernel(gemv(*ps, n=4, blocks=2, k=32, chunk=16)), lower.compile_kernel(ref_gemv(4, 2, 32, 16)(*ps)))

  def test_arithmetic_is_the_sfpu_op(self):
    def make(write):
      @kernel
      def k(x, y):
        cores(1)
        a, b = dst(l1(tiles(x, 2, 1)[0]), at=0), dst(l1(tiles(x, 2, 1)[1]), at=1)
        for i in loop(3): write(a, b, i)
        tiles(y, 1, 1)[0] = l1(a)
      return lower.compile_kernel(k(UOp.param(0, F32, 512), UOp.param(1, F32, 256)))
    def short(a, b, i): a[:] = L.lane().eq(i).where(M.tanh(a*0.5) + b, 1.0 - a)
    def long(a, b, i): a[:] = sfpu(lambda i, a, b: L.lane().eq(i).where(M.tanh(a*0.5) + b, 1.0 - a), i, a, b)
    self.assertEqual(make(short), make(long))

  def test_statements_keep_their_order(self):
    @kernel
    def k(x, y, n):
      c, X = cores(4), tiles(x, 4, 1)
      a = l1(X[c])
      for i in loop(n):
        with when(c.eq(i)): a[:] = X[i]
      tiles(y, 4, 1)[c] = a
    sink = k(UOp.param(0, F32, 1024), UOp.param(1, F32, 1024), var(2, 1, 4))
    first, second, third = stores(sink)
    body = sink.src[0]
    self.assertIs(body.op, Ops.LINEAR)
    self.assertEqual([u.op for u in body.src], [Ops.STORE, Ops.RANGE, Ops.RANGE, Ops.STORE, Ops.END, Ops.END, Ops.STORE])
    self.assertEqual(body.src[::3], (first, second, third))
    self.assertFalse(any(u.op is Ops.AFTER for u in sink.toposort()))
    lower.compile_kernel(sink)

  def test_errors(self):
    p = UOp.param(0, F32, 256)
    def fails(err, msg, fxn):
      with self.assertRaisesRegex(err, msg): kernel(fxn)(p)
    def l1_math(x): cores(1); d = dst(1); l1(1, dtype=F32)[:] = d*2.0  # noqa: E702
    def empty(x):
      cores(1)
      for _ in loop(2): pass
    def left(x):
      cores(1)
      for _ in loop(2):
        dst(1)[:] = 0
        break
    def no_cores(x): dst(1)[:] = 0
    fails(TypeError, "done in Dst", l1_math)
    fails(SyntaxError, "no statement in it", empty)
    fails(SyntaxError, "before its end", left)
    fails(SyntaxError, "its cores", no_cores)
    with self.assertRaisesRegex(RuntimeError, "under @kernel"): dst(1)[:] = 0

  def test_iadd(self):
    # d += op is the op given d, to tiles of Dst. What isn't a buffer is added up as ever
    def make(short):
      @kernel
      def k(x, y):
        c, n = cores(2), 0
        n += 1
        c += 0
        a, d, out = l1(tiles(x, 2, 1)[c]), dst(1), l1(1, dtype=F32)
        out[:] = dst(a, at=8)
        for i in loop(3):
          d[:] = 0
          if short:
            d += mvmul(a, a)
            d += elwmul(a, a)
            d += elwadd(a, a)
            d[:] = d*2.0
            d += 1.0
            d[0:n] += d
            out += d
          else:
            d[:] = mvmul(a, a, d)
            d[:] = elwmul(a, a, d)
            d[:] = elwadd(a, a, d, add=True)
            d[:] = d*2.0
            d[:] = d + 1.0
            d[0:n] = d[0:n] + d
            out[:] = pack(d, l1_acc=True)
        tiles(y, 2, 1)[c] = out
      return lower.compile_kernel(k(UOp.param(0, F32, 512), UOp.param(1, F32, 512)))
    self.assertEqual(make(True), make(False))
  def test_an_op_is_not_a_lane(self):
    @kernel
    def k(x):
      cores(1)
      d = dst(1)
      d[:] = d + sfpu(lambda: 1.0)
    with self.assertRaisesRegex(TypeError, "store it to a dst"): k(UOp.param(0, F32, 256))

@card
class TestCard(unittest.TestCase):
  def check(self, k, ref, *xs, tol=0.0, **cfg):
    y = on_card(np.full(ref.size, 77, np.float32))
    k(*xs, y, **cfg)
    np.testing.assert_allclose(y.numpy().reshape(ref.shape), ref, atol=tol*max(1.0, float(np.abs(ref).max())), rtol=0)
  def test_fills(self):
    # a number goes to any format of Dst, and rows that were only marked as 0 are written if the SFPU reads them, in both halves
    @kernel
    def k(y, *, dt, v, rows):
      cores(1)
      for i in loop(5):
        a, d = dst(3, dtype=dt, rows=rows), dst(3, at=4, rows=rows)
        a[:] = 9
        a[:] = v
        if dt is BF16:
          l1(3, dtype=BF16, rows=rows)[:] = a
          a[:] = a + 1.0
          tiles(y, 5, 3, rows=rows)[i] = l1(dst(l1(a), at=0, dtype=F32, depth=1))
        else:
          d[:] = a.cast(F32) + 1.0
          tiles(y, 5, 3, rows=rows)[i] = l1(d)
    for dt,v in ((F32, 2.5), (F32, 0), (I32, -7), (I32, 0), (BF16, -1.5), (BF16, 0)):
      for rows in (16, 4):
        with self.subTest(dtype=dt.name, v=v, rows=rows): self.check(k, np.full((5, 3, rows, 16), v + 1, np.float32), dt=dt, v=v, rows=rows)
  def test_one_tile_with_many(self):
    # an operand of one tile is read for each tile of the result, wherever it is, also in loops that change halves
    x, z = rand(4, 9, 16, 16), rand(4, 1, 16, 16, seed=1)
    @kernel
    def k(x, z, y, *, n, rows, depth, at, zat):
      cores(1)
      for i in loop(4):
        d = dst(l1(tiles(x, 4, 9)[i, :n, :rows]), at=at, depth=depth)
        r = dst(l1(tiles(z, 4, 1)[i, :, :rows]), at=zat, depth=depth)
        d[:] = d*r + 0.5*r
        tiles(y, 4, n, rows=rows)[i] = l1(d)
    for n,rows,depth,at,zat in ((9, 16, 2, 0, 9), (9, 16, 1, 1, 0), (3, 8, 2, 4, 1), (5, 4, 2, 0, 7), (2, 1, 1, 30, 3), (1, 16, 2, 0, 1)):
      with self.subTest(n=n, rows=rows, depth=depth):
        a, b = x[:, :n, :rows], z[:, :, :rows]
        self.check(k, a*b + 0.5*b, on_card(x), on_card(z), tol=1e-6, n=n, rows=rows, depth=depth, at=at, zat=zat)
  def test_bf16_to_a_32_bit_dst(self):
    x = rand(3, 9, 16, 16)
    @kernel
    def k(x, y, *, n, rows, depth):
      cores(1)
      for i in loop(3):
        d = dst(l1(tiles(x, 3, 9, dtype=BF16)[i, :n, :rows]), dtype=F32, depth=depth)
        d[:] = d * (1/3)   # the SFPU reads all 32 bits
        tiles(y, 3, n, rows=rows)[i] = l1(d)
    for n,rows,depth in ((9, 16, 2), (4, 16, 1), (1, 16, 2), (5, 8, 2), (3, 4, 2), (4, 1, 1)):
      with self.subTest(n=n, rows=rows, depth=depth): self.check(k, x[:, :n, :rows]*np.float32(1/3), on_card(bf16(x)), tol=1e-7, n=n, rows=rows, depth=depth)
  def test_block_floats(self):
    # a bfp dtype of the tiles is all there is to say, for Dst of 16 or 32 bits and as an operand
    x, v = rand(4, 16, 16), rand(1, 16, seed=1)
    @kernel
    def to_dst(w, y, *, dt, to):
      cores(1)
      d = dst(4, dtype=to)
      d[:] = l1(tiles(w, rows=64, dtype=dt))
      tiles(y, 4)[:] = l1(dst(l1(d), dtype=F32, at=0, depth=1))
    @kernel
    def matvec(w, v, y, *, dt):
      cores(1)
      d = dst(4, rows=1)
      d[:] = 0
      d += mvmul(transpose(l1(tiles(w, rows=64, dtype=dt))), l1(tiles(v, rows=1, dtype=BF16)))
      tiles(y, 4, rows=1)[:] = l1(d)
    for bits,dt in ((8, dtypes.bfp8), (4, dtypes.bfp4)):
      w = pack_bfp(x, bits)
      ref = unpack_bfp(w, bits)
      for to in (F32, BF16):
        with self.subTest(bits=bits, to=to.name): self.check(to_dst, ref, on_card(w), dt=dt, to=to)
      with self.subTest(bits=bits, op="mvmul"): self.check(matvec, np.einsum("fnk,k->fn", ref, v[0])[:, None], on_card(w), on_card(bf16(v)), tol=2e-2, dt=dt)
  def test_skipped_bodies(self):
    # an address that a when() or a loop of 0 trips and what follows it both use, on cores that run it and cores that don't
    x, n = rand(8, 16, 16), 8
    @kernel
    def k(x, y, trips, *, how):
      c, X, Y = cores(n), tiles(x, n, 1), tiles(y, n, 1)
      row = l1(1, dtype=F32)
      if how == "flipped":
        with when(c // 2 >= 2): row[:] = X[(c*3 + 1) % n]
        with when(c // 2 < 2): row[:] = X[(c*3 + 1) % n]
      elif how == "loop":
        extra = l1(1, dtype=F32)
        for _ in loop(c % 3): extra[:] = X[(c*3 + 1) % n]
        row[:] = X[(c*3 + 1) % n]
      else:
        extra = l1(1, dtype=F32)
        for _ in loop(trips): extra[:] = X[(c*3 + 1) % n]
        row[:] = X[(c*3 + 1) % n]
      Y[c] = row
    ref = x[(np.arange(n)*3 + 1) % n]
    for how in ("flipped", "loop", "runtime"):
      for trips in (0, 2):
        with self.subTest(how=how, trips=trips):
          y = on_card(np.zeros(ref.size, np.float32))
          k(on_card(x), y, trips, how=how)
          np.testing.assert_array_equal(y.numpy().reshape(ref.shape), ref)
  def test_config_after_a_skipped_body(self):
    # a register that a when(), or a loop of 0 trips, leaves as what follows it needs: who skips it still has to set it. Only one that has two values
    # in there shows it, as a single one is set in front
    x, n = rand(6, 4, 16, 16), 6
    @kernel
    def k(x, y, *, how):
      c, X, Y = cores(n), tiles(x, n, 4), tiles(y, n, 4)
      out, small = l1(X[c]), l1(4, dtype=BF16)
      def bits16():
        h = dst(4, dtype=BF16, depth=1)
        h[:] = 1.5
        small[:] = h
        h[:] = small
        small[:] = h
      def bits32():
        d = dst(out, depth=1)
        d[:] = d*2.0
        out[:] = d
      def both():
        bits16()
        bits32()
      bits16()
      if how == "when":
        with when(c % 2 >= 1): both()
      else:
        for _ in loop(c % 3): both()
      bits32()
      Y[c] = out
    c = np.arange(n)[:, None, None, None]
    for how,times in (("when", c % 2 + 1), ("loop", c % 3 + 1)):
      with self.subTest(how=how): self.check(k, x*2.0**times, on_card(x), how=how)
  def test_passed_on_in_an_inner_loop(self):
    # a buffer that goes from one RISC to another in an inner loop and is used outside that too, also if the loop runs 0 times, in both halves
    x = rand(5, 16, 16)
    @kernel
    def in_dst(x, y, n, *, depth, trips):
      cores(1)
      for i in loop(5):
        d = dst(l1(tiles(x, 5, 1)[i], depth=2), depth=depth)
        d[:] = d + 1.0
        out = l1(d)
        for _ in loop(n if trips is None else trips):
          d[:] = d*2.0
          out += d
        d += 3.0
        out += d
        tiles(y, 5, 1)[i] = out
    @kernel
    def in_l1(x, y, n, *, trips):
      cores(1)
      for i in loop(5):
        a = l1(tiles(x, 5, 1)[i])
        for _ in loop(n if trips is None else trips): a[:] = dst(a, at=3, depth=1)
        d = dst(a, depth=1)
        for _ in loop(n if trips is None else trips):
          d[:] = dst(a, at=1, depth=1) + d
          a[:] = d
        tiles(y, 5, 1)[i] = a
    for n in (0, 1, 3):
      ref, d = x + 1, x + 1
      for _ in range(n):
        d = d*2
        ref = ref + d
      ref = ref + d + 3
      for depth in (1, 2):
        for trips in (None, n) if n else (None,):
          with self.subTest(n=n, depth=depth, trips=trips):
            self.check(lambda x, y, **kw: in_dst(x, y, n, **kw), ref, on_card(x), tol=1e-6, depth=depth, trips=trips)
      with self.subTest(l1=n): self.check(lambda x, y, **kw: in_l1(x, y, n, **kw), x*2.0**n, on_card(x), tol=1e-6, trips=None)
  def test_taking_turns(self):
    # two buffers at one place in Dst, one used before and after the other, across when()s and in loops
    x, n = rand(8, 16, 16), 8
    @kernel
    def whens(x, y, *, depth):
      c, X = cores(n), l1(tiles(x, n, 1)[core_id(n)])
      a, b, s = dst(1, at=0, depth=depth), dst(1, at=0, depth=depth), dst(1, at=2, depth=depth)
      s[:] = 0
      with when(c < 5):
        a[:] = X
        s += a
        b[:] = X
        b[:] = b*4.0
        s += b
      with when(c >= 3):
        a[:] = X
        s += a*0.5
      tiles(y, n, 1)[c] = l1(s)
    @kernel
    def loops(x, y):
      cores(1)
      a, b, s = dst(1, at=0, depth=1), dst(1, at=0, depth=1), dst(1, at=2, depth=1)
      s[:] = 0
      for i in loop(n):
        a[:] = l1(tiles(x, n, 1)[i], depth=2)
        s += a
        for j in loop(i % 3):
          b[:] = l1(tiles(x, n, 1)[j], depth=2)
          s += b*2.0
          a[:] = l1(tiles(x, n, 1)[i], depth=2)
          s += a
      tiles(y, 1)[:] = l1(s)
    @kernel
    def clobbered(x, y):
      cores(1)
      a, b = dst(1, at=0, depth=1), dst(1, at=0, depth=1)
      a[:] = l1(tiles(x, 1))
      b[:] = a*2.0
      a[:] = a + 1.0
      tiles(y, 1)[:] = l1(a)
    c = np.arange(n)[:, None, None]
    for depth in (1, 2): self.check(whens, np.where(c < 5, x*5, 0) + np.where(c >= 3, x*.5, 0), on_card(x), tol=1e-6, depth=depth)
    self.check(loops, sum(x[i] + sum(x[j]*2 + x[i] for j in range(i % 3)) for i in range(n)), on_card(x), tol=1e-5)
    with self.assertRaisesRegex(lower.Unsupported, "reads what Dst buffer at .* has overwritten"):
      lower.compile_kernel(clobbered(UOp.param(0, F32, 256), UOp.param(1, F32, 256)))
  def test_many_values_around_calls(self):
    # more values of the RISCs than registers, some of them needed again after a call of the library: what's in a0 to a7 is lost there
    def value(c, k): return (c + k)*(2*k + 1) + (c*k) % 7
    def sums(c): return [sum(value(c, k) for k in range(24)), sum(value(c, k)*(k + 1) for k in range(24)), sum(value(c, k + 30) for k in range(20))]
    @kernel
    def k(y, *, risc):
      c, o = cores(4), l1(1, dtype=I32)
      a, b, d = sums(c)
      call = fw_call(cfg.FW_WAIT, 0, 0)
      o[:] = raw_rv32(o, risc, (mem_st(addr(o), a), call, mem_st(addr(o) + 4, b), mem_st(addr(o) + 8, d), call, mem_st(addr(o) + 12, a), FENCE))
      tiles(y, 4, 1, dtype=I32)[c] = o
    for risc in (BRISC, NCRISC):
      with self.subTest(risc=risc):
        y = Tensor(np.zeros(4*256, np.int32)).realize()
        k(y, risc=risc)
        np.testing.assert_array_equal(y.numpy().reshape(4, 256)[:, :4], [[a, b, d, a] for a,b,d in map(sums, range(4))])
  def test_more_hand_overs_than_semaphores(self):
    # stages whose hand-overs of Dst are in 9 different orders: the rarest go by counters in L1
    x = rand(3, 16, 16)
    @kernel
    def k(x, y):
      cores(1)
      a = l1(tiles(x, 3, 1))
      for i in loop(3):
        d = dst(a[i], at=3)
        d[:] = sfpu(lambda v: v - 1.0, d, thread=PACK)
        d[:] = d*0.5
        a[i] = d
      for i in loop(3):
        d = dst(a[i], depth=1)
        for _ in loop(2):
          d += 0.5
          a[i] = d
      for i in loop(3):
        d, e = dst(1, at=2), dst(1, at=5)
        d[:] = 1.5
        e[:] = a[i]
        d += e
        a[i] = d
      tiles(y, 3, 1)[:] = a
    sink = k(UOp.param(0, F32, 768), UOp.param(1, F32, 768))
    low = lower.Lower(sink, tuple(u for u in sink.toposort() if u.op is Ops.PARAM))
    self.assertEqual(len(set(low.sem.values())), 8)
    self.assertTrue(any(e.ring is not None and not e.ring.l1 and e in low.ctr for e in low.es))
    for _ in range(3): self.check(k, (x - 1)*0.5 + 2.5, on_card(x), tol=1e-6)
  def test_errors_from_a_worker(self):
    # what is refused when it's compiled, maybe in another process, says which kernel and statement, and nothing about the process
    import traceback
    @kernel
    def refused(x, y, *, v):
      cores(1)
      d = dst(1)
      d[:] = d*v
      tiles(y, 1)[:] = l1(d)
    x, ys = on_card(rand(256)), [on_card(np.zeros(256, np.float32)) for _ in range(2)]
    for v,y in enumerate(ys): refused(x, y, v=float(v + 2))
    with self.assertRaisesRegex(lower.Unsupported, r"in kernel refused_\d_0 at test_dsl.py:\d+: d\[:\] = d\*v") as e: Tensor.realize(*ys)
    self.assertNotIn("RemoteTraceback", "".join(traceback.format_exception(e.exception)))
  @Context(SCACHE=1)  # count in-process compilations even when a disk cache exists
  def test_numbers_and_slices(self):
    from tinybh.runtime.schedule import to_program_cache
    x = rand(8, 2, 16, 16)
    @kernel
    def runtime_args(x, y, row, by, *, n):
      c = cores(n)
      d = dst(l1(tiles(x, -1, n, 1)[row, c]))
      d[:] = d*2.0 + by
      tiles(y, n, 1)[c] = l1(d)
    def programs() -> int: return sum(p.op is Ops.PROGRAM and p.src[0].arg.name.startswith("runtime_args") for p in to_program_cache.values())
    tx, ty = on_card(x), on_card(np.zeros(x.size, np.float32))
    for row,by in ((0, 0.5), (3, 1.5), (7, 0.0)): self.check(lambda x, y: runtime_args(x, y, row, by, n=2), x[row]*2 + by, tx)
    self.assertEqual(programs(), 1)
    # slices of tensors, to write to as well, the last one of what an earlier launch wrote through another
    X, Y, ref = tx.reshape(8, 512), ty.reshape(8, 512), np.zeros_like(x)
    runtime_args(X[2:6], Y[5], 1, 1.0, n=2)
    runtime_args(X[3:7], Y[1], 1, 2.0, n=2)
    runtime_args(Y[5], Y[6], 0, 0.0, n=2)
    ref[5], ref[1] = x[3]*2 + 1, x[4]*2 + 2
    ref[6] = ref[5]*2
    np.testing.assert_allclose(ty.numpy().reshape(x.shape), ref, atol=1e-6)
    self.assertLessEqual(programs(), 3)  # by the size of the slice, not where it is
    with self.assertRaisesRegex(ValueError, "in one piece"): runtime_args(X[:, :256], Y[0], 0, 0.0, n=1)
    @TinyJit
    def step(X, out):
      for i in range(3): runtime_args(X[i:i+2], out.reshape(3, 512)[i], 1, float(i), n=2)
      return out.realize()
    for t in range(4):
      step(on_card(x + t).reshape(8, 512).realize(), out:=on_card(np.zeros(3*512, np.float32)))
      np.testing.assert_allclose(out.numpy().reshape(3, 2, 16, 16), (x[1:4] + t)*2 + np.arange(3)[:, None, None, None], atol=1e-5)

  def test_sugar_and_auto_dst(self):
    # @kernel(cores=...), auto Dst slot/depth allocation, dst(DRAM), DRAM=dst, -=, *=, scalar(buf, i), reduce_sum/max, bool .where on SFPU
    from tinybh.dsl import core_id as dsl_cid, mcast_rows, reduce_max, reduce_sum, scalar as dsl_scalar
    x, y_in = rand(4, 3, 16, 16), rand(4, 3, 16, 16, seed=2)
    @kernel(cores=lambda *, n, **_: n)
    def k(a, b, out, *, n):
      c = dsl_cid()
      A, B = l1(mcast_rows(tiles(a, n, 3))), tiles(b, n, 3)
      da, db = dst(A[c]), dst(B[c])
      dot = dst(reduce_sum(da * db, rows=1))
      dot_val = dsl_scalar(l1(dot), 0)
      mx = dst(reduce_max(da, rows=1))
      da *= 2.0
      da -= 1.0
      da += (c < 2).where(dot_val, 0.0) + dsl_scalar(l1(mx), 0)
      tiles(out, n, 3)[c] = da
    ref = x * 2 - 1 + np.where(np.arange(4)[:, None, None, None] < 2, (x * y_in).sum((1, 2, 3), keepdims=True), 0) + x.max((1, 2, 3), keepdims=True)
    self.check(k, ref, on_card(x), on_card(y_in), tol=1e-4, n=4)

  def test_l1_resident_tensors(self):
    # First-class L1-resident Tensors persisting across kernels, with zero-DRAM intermediate kernels, scalar(), send(), >256KiB, TinyJit, and overflow check
    from tinybh.dsl import coord, core_id as dsl_cid, l1_tensor, scalar as dsl_scalar, send
    n = 4
    x = rand(n, 2, 16, 16)
    w = rand(1, 16, 16, seed=3)

    @kernel(cores=n)
    def load_to_l1(x_dram, a_l1, opt_l1):
      c = dsl_cid()
      tiles(a_l1, 2)[:] = tiles(x_dram, n, 2)[c]
      d = dst(1, rows=1)
      d[:] = 2.5
      tiles(opt_l1, 1, rows=1)[:] = d

    @kernel(cores=n)
    def l1_compute(a_l1, w_l1, opt_l1, b_l1):
      # L1-only kernel: zero DRAM arguments, reads scalar() written by load_to_l1, mvmuls persistent L1 weights, writes persistent L1 b_l1
      A, W, O, B = tiles(a_l1, 2), tiles(w_l1, 1), tiles(opt_l1, 1, rows=1), tiles(b_l1, 2)
      scale = dsl_scalar(O, 0)
      d = dst(2, 1)
      d[:] = 0
      d += mvmul(W, A)
      d[:] = d * scale + 1.0
      B[:] = d.reshape(2, 16, 16)

    @kernel(cores=n)
    def l1_ring_shift(src_l1, dst_l1):
      # Direct NoC1 send() between persistent L1 tensors across cores
      c = dsl_cid()
      to, frm = coord(0, (c + 1) % n), coord(0, (c + n - 1) % n)
      tiles(dst_l1, 2)[:] = send(tiles(src_l1, 2), to, frm)

    @kernel(cores=n)
    def store_from_l1(b_l1, y_dram):
      c = dsl_cid()
      tiles(y_dram, n, 2)[c] = tiles(b_l1, 2)

    a_l1 = l1_tensor(2, 16, 16)
    b_l1 = l1_tensor(2, 16, 16)
    s_l1 = l1_tensor(2, 16, 16)
    w_l1 = l1_tensor(1, 16, 16).fill_l1(w)
    opt_l1 = l1_tensor(16)
    y_dram = on_card(np.zeros((n, 2, 16, 16), np.float32))

    # Run inside TinyJit across 3 iterations to verify JIT capture, replay, and L1 dependency ordering
    @TinyJit
    def pipe(x_in):
      load_to_l1(x_in, a_l1, opt_l1)
      l1_compute(a_l1, w_l1, opt_l1, b_l1)
      l1_ring_shift(b_l1, s_l1)
      store_from_l1(s_l1, y_dram)
      Tensor.realize(y_dram)
      return y_dram

    for step in range(3):
      xs = x + step * 0.25
      out = pipe(on_card(xs)).numpy().reshape(n, 2, 16, 16)
      ref_b = np.einsum("ntik,kj->ntij", xs, w[0]) * 2.5 + 1.0
      ref_s = np.roll(ref_b, 1, axis=0)
      np.testing.assert_allclose(out, ref_s, atol=2e-3 * max(1.0, float(np.abs(ref_s).max())))
    # Host read_core() inspects persisted L1 directly after the last step
    np.testing.assert_allclose(b_l1.read_core(2), ref_b[2], atol=2e-3 * max(1.0, float(np.abs(ref_b).max())))

    # Large (>256 KiB) persistent L1 tensor exercising non-W-counter config_dyn pack & unpack
    big_n = 280
    big_x = rand(big_n, 16, 16, seed=9)
    big_l1 = l1_tensor(big_n, 16, 16).write_core(0, big_x)
    @kernel(cores=1)
    def scale_big(buf_l1):
      B = tiles(buf_l1, big_n)
      for i in loop(big_n):
        d = dst(B[i:i+1])
        d *= 0.5
        B[i:i+1] = d
    scale_big(big_l1)
    np.testing.assert_allclose(big_l1.read_core(0), big_x * 0.5, atol=1e-5)

    # Collision check: allocating a scratch buffer that would overlap live persistent L1 tensors raises L1Overflow
    huge = l1_tensor(1000, 16, 16).write_core(0, np.zeros((1000,16,16), np.float32))  # ~1000 KiB resident from L1_END downward
    @kernel(cores=1)
    def big_scratch(y):
      buf = l1(500, dtype=F32)  # ~500 KiB scratch from DATA_BASE upward -> overlaps huge!
      buf[:] = tiles(y, 500)
      tiles(y, 500)[:] = buf
    with self.assertRaises(lower.L1Overflow):
      y_ov = on_card(np.zeros((500, 16, 16), np.float32))
      big_scratch(y_ov)
      y_ov.realize()
    del huge

if __name__ == "__main__": unittest.main()
