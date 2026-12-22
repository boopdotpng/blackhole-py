import unittest, weakref
import numpy as np
from tinybh import (Device, Tensor, TinyJit, Ops, UOp, all_gather, all_reduce, dst, dtypes, empty_like, exp, grid_jobs, kernel, l1, loop,
                    l1_like, mcast_rows, tileize)
from tinybh.compiler import lower
from tinybh.dtype import AddrSpace
from tinybh.io import from_bf16, to_bf16

F32, BF16 = dtypes.float32, dtypes.bfloat16
card = unittest.skipUnless(Device.available(), "requires a card")

@kernel(out=empty_like)
def square(x, y):
  for i in grid_jobs(x.shape[0]):
    a = dst(x[i], dtype=F32)
    a *= a
    y[i] = a

@kernel(cores=12, out=l1_like)
def distribute(x, y):
  y[:] = mcast_rows(x)

class TestFunctional(unittest.TestCase):
  def test_bfloat(self):
    x = np.linspace(-4,4,1024, dtype=np.float32).reshape(4,16,16)
    t = Tensor(x, device="HOST", dtype=BF16)
    self.assertIs(t.dtype, BF16)
    np.testing.assert_array_equal(t.numpy(), from_bf16(to_bf16(x)))
    np.testing.assert_array_equal(Tensor(x, device="HOST").cast(BF16).numpy(), t.numpy())

  def test_methods(self):
    class Model:
      @TinyJit
      def step(self): pass
    a,b = Model(), Model()
    self.assertIs(a.step, a.step)
    self.assertIsNot(a.step, b.step)
    ref = weakref.ref(a)
    del a
    self.assertIsNone(ref())

  def test_shape_and_alias(self):
    x = Tensor.empty(4,16,16, dtype=BF16, device="TT")
    y = square(x)
    self.assertEqual(y.shape, x.shape)
    self.assertIs(y.dtype, BF16)
    @kernel(cores=1)
    def change(x): x[:] = dst(x)
    a = y[:2]
    change(a)
    change(y)
    self.assertIs(a.uop.base, y.uop.base)
    self.assertEqual(len(y.schedule_linear().src), 3)

  def test_long_trace(self):
    @kernel(cores=1)
    def k(x):
      d = dst(x)
      for _ in range(500): d += 1.0
      x[:] = d
    sink = k(UOp.param(0, F32, (1,16,16)))
    self.assertEqual(sum(u.op is Ops.STORE for u in sink.src[0].src), 504)
    self.assertLess(len(sink.toposort()), 100)

  def test_common_origin(self):
    start = (UOp.range(20,0)*4).minimum(31)
    self.assertEqual(((start+8)-(start+4)).ssimplify(), 4)

  def test_rmw(self):
    @kernel(cores=1)
    def unsafe(x):
      for _ in loop(4): x[:] = dst(x)
    with self.assertWarnsRegex(RuntimeWarning, "BRISC reads and NCRISC writes"):
      lower.compile_kernel(unsafe(UOp.param(0, F32, (1,16,16))))

  def test_strided_multicast(self):
    @kernel(cores=12)
    def refresh(x, y):
      for i in range(20): y[i] = mcast_rows(x[:,i])
    params = (UOp.param(0,F32,(4,20,16,16)), UOp.param(1,F32,(20,4,16,16),addrspace=AddrSpace.LOCAL))
    s = refresh(*params)
    k = lower.Lower(s, tuple(p.base for p in params))
    self.assertEqual(len(set(k.credits.values())), 1)
    self.assertFalse(k.posts_itself)
    lower.compile_kernel(s)

  @card
  def test_cast(self):
    a = np.arange(1024,dtype=np.float32).reshape(4,16,16) % 61
    x = Tensor(a).cast(BF16)
    np.testing.assert_array_equal(x.cast(F32).numpy(), a)
    # The packer rounds a positive halfway value up (the host uses ties to even).
    packed = (((a*a).view(np.uint32) + 0x8000) >> 16).astype(np.uint16)
    np.testing.assert_array_equal(square(Tensor(a, dtype=BF16)).numpy(), from_bf16(packed))

  @card
  def test_jit(self):
    @TinyJit
    def step(x): return square(square(x))
    for i in range(4):
      a = np.arange(1024,dtype=np.float32).reshape(4,16,16) % 5 + i
      np.testing.assert_array_equal(step(Tensor(a)).numpy(), a**4)

  @card
  def test_odd_stream_restart(self):
    # Each inner write stream starts five slots further into a depth-two ring.
    @kernel(cores=1, out=lambda x: empty_like(x, shape=(5,3,16,16)))
    def transpose_grid(x,y):
      for i in loop(3):
        for j in loop(5): y[j,i] = dst(x[i,j])
    a = np.arange(15*256,dtype=np.float32).reshape(3,5,16,16)
    np.testing.assert_array_equal(transpose_grid(Tensor(a)).numpy(), a.swapaxes(0,1))

  @card
  def test_l1_alias(self):
    @kernel(cores=1)
    def inc(x):
      a = dst(x)
      a += 1.0
      x[:] = a
    a = np.zeros((4,16,16),np.float32)
    t = Tensor.l1(a.shape).write_core(0,a)
    inc(t[1:3])
    inc(t)
    a[1:3] += 1
    np.testing.assert_array_equal(t.read_core(0), a+1)

  @card
  def test_persistent(self):
    a = np.arange(1024,dtype=np.float32).reshape(4,16,16)
    t = distribute(Tensor(a).realize())
    for i in range(12): np.testing.assert_array_equal(t.read_core(i), a)

  @card
  def test_strided_persistent(self):
    @kernel(cores=12, out=lambda x: l1_like(x, shape=(3,4,16,16)))
    def transpose_tiles(x,y):
      for i in loop(3): y[i] = mcast_rows(x[:,i])
    a = np.arange(3072,dtype=np.float32).reshape(4,3,16,16)
    t = transpose_tiles(Tensor(a))
    for i in range(12): np.testing.assert_array_equal(t.read_core(i), a.swapaxes(0,1))

  @card
  def test_balanced(self):
    @kernel(out=empty_like)
    def masked(x,y):
      for i in grid_jobs(44, row_balanced=True):
        a = dst(x[i])
        a[:] = exp(a)
        y[i] = a
    a = np.zeros((44,16,16),np.float32)
    a[:,::2] = -100.0
    np.testing.assert_array_equal(masked(Tensor(a)).numpy(), (a == 0).astype(np.float32))

  @card
  def test_tileize_and_broadcast(self):
    @kernel(cores=1, out=lambda x: empty_like(x,shape=(2,4,16)))
    def convert(x, y):
      y[:] = dst(tileize(l1(x)), dtype=BF16)
    a = np.arange(128,dtype=np.float32).reshape(4,2,1,16)
    np.testing.assert_array_equal(convert(Tensor(a,dtype=BF16).realize()).numpy(), a[:,:,0].transpose(1,0,2))
    @kernel(cores=1, out=empty_like)
    def row(x,y):
      d = dst(x)
      r = dst(l1(x)[:1,:1])
      tmp = dst(2)
      tmp[:] = d
      tmp += r
      y[:] = tmp
    b = np.arange(512,dtype=np.float32).reshape(2,16,16)
    np.testing.assert_array_equal(row(Tensor(b).realize()).numpy(), b+b[0,0])

  @card
  def test_gather(self):
    @kernel(cores=4, out=lambda x: l1_like(x, shape=(4,*x.shape)))
    def gather(x,y): y[:] = dst(all_gather(x))
    a = np.arange(64,dtype=np.float32).reshape(4,1,1,16)
    x = Tensor.l1(a.shape[1:])
    for i in range(4): x.write_core(i,a[i])
    y = gather(x)
    for i in range(4): np.testing.assert_array_equal(y.read_core(i), a)

  @card
  def test_reduce(self):
    @kernel(cores=12)
    def sum_cores(x):
      all_reduce(x)
    a = np.arange(16,dtype=np.float32).reshape(1,1,16)
    x = Tensor.l1(a.shape).fill_l1(a)
    sum_cores(x)
    for i in range(12): np.testing.assert_array_equal(x.read_core(i), 12*a)

  @card
  def test_shared_l1_scratch_across_jits(self):
    # Two JITs each needing 800 KiB transient L1 scratch (>1.6 MiB combined > 1.4 MiB L1) must coexist without free_intermediates().
    @kernel(cores=1, out=lambda x: l1_like(x, shape=(800, 16, 16)))
    def load_l1(x, y):
      for i in loop(200): y[i*4:(i+1)*4] = x[i*4:(i+1)*4]
    @kernel(cores=1, out=lambda x, *, add: empty_like(x))
    def add_store(x, y, *, add):
      for i in loop(200):
        d = dst(x[i*4:(i+1)*4])
        d += float(add)
        y[i*4:(i+1)*4] = d
    @TinyJit
    def jit1(x): return add_store(load_l1(x), add=1)
    @TinyJit
    def jit2(x): return add_store(load_l1(x), add=2)
    a = np.arange(800*256, dtype=np.float32).reshape(800, 16, 16) % 13
    t = Tensor(a).realize()
    for _ in range(3):
      np.testing.assert_array_equal(jit1(t).numpy(), a + 1.0)
      np.testing.assert_array_equal(jit2(t).numpy(), a + 2.0)

  def test_all_gather_ctrl_budget_and_in_loop_share(self):
    # 128-core all_gather uses O(1) KERNEL_CTRL via ring sends instead of 128 round credits.
    @kernel(cores=128)
    def g128(x, y):
      g = all_gather(x)
      for i in loop(32): y[i*4:(i+1)*4] = dst(g[i*4:(i+1)*4])
    p0 = UOp.param(0, F32, (1, 1, 16), addrspace=AddrSpace.LOCAL)
    p1 = UOp.param(1, F32, (128, 1, 1, 16), addrspace=AddrSpace.LOCAL)
    k = lower.Lower(g128(p0, p1), (p0.base, p1.base))
    self.assertLess(k.ctrl, 512)
    # Unrolled share() inside a loop shares one credit table across all unrolled ops.
    @kernel(cores=12)
    def unrolled(x, y):
      for i in loop(4):
        for r in range(8):
          b = l1(mcast_rows(x[i, r]))
          y[i, r] = dst(b)
    px = UOp.param(0, F32, (4, 8, 1, 16, 16))
    py = UOp.param(1, F32, (4, 8, 1, 16, 16))
    k2 = lower.Lower(unrolled(px, py), (px.base, py.base))
    self.assertEqual(len(set(k2.credits.values())), 1)

  @card
  def test_hoisted_wide_row_bcast(self):
    # rows=1 operand with 6 tiles (>4) used inside a loop: hoisted once before the loop and chunked into 4+2 tiles.
    @kernel(cores=1, out=lambda x, b: empty_like(x))
    def add_bias(x, bias, y):
      br = dst(bias)
      for i in loop(3):
        d = dst(x[i])
        d += br
        y[i] = d
    x = np.arange(3*6*256, dtype=np.float32).reshape(3, 6, 16, 16) % 17
    b = np.arange(6*16, dtype=np.float32).reshape(6, 1, 16) * 0.25
    sink = add_bias(UOp.param(0, F32, x.shape), UOp.param(1, F32, b.shape), UOp.param(2, F32, x.shape))
    k = lower.Lower(sink, tuple(u for u in sink.toposort() if u.op is Ops.PARAM))
    # All bcast ops hoisted to root (outside loop(3)).
    self.assertEqual(sum(1 for item in k.root.body if getattr(item, "kind", None) == "bcast"), 2)
    np.testing.assert_array_equal(add_bias(Tensor(x).realize(), Tensor(b).realize()).numpy(), x + b)

  @card
  def test_in_loop_l1_reuse(self):
    # Three sequential 8 KiB L1 scratch buffers inside a loop share L1 safely when L1 is tight (including transitive wrap-around sync).
    @kernel(cores=1, out=empty_like)
    def three_stage(x, y):
      pad = l1(1404, dtype=F32)  # leaves ~13 KiB free in L1, forcing a, b, c to share one 8 KiB slot
      for i in loop(4):
        a = l1(x[i])
        d1 = dst(a); d1 += 1.0
        b = l1(d1)
        d2 = dst(b); d2 *= 2.0
        c = l1(d2)
        y[i] = c
      pad[0] = dst(x[0, 0:1])
    x = np.arange(4*8*256, dtype=np.float32).reshape(4, 8, 16, 16) % 19
    sink = three_stage(UOp.param(0, F32, x.shape), UOp.param(1, F32, x.shape))
    k = lower.Lower(sink, tuple(u for u in sink.toposort() if u.op is Ops.PARAM))
    small = [b for b in k.bufs.values() if b.l1 and not b.is_param and b.size == 8192]
    self.assertEqual(len(small), 3)
    self.assertEqual(len({b.at for b in small}), 1)
    np.testing.assert_array_equal(three_stage(Tensor(x).realize()).numpy(), (x + 1.0) * 2.0)

  @card
  def test_concurrent_l1_readers(self):
    # Two RISCs (NCRISC DRAM write and TRISC0 unpack) reading the same L1 buffer wait on TRISC2 pack, not on each other.
    @kernel(cores=1, out=lambda x: (empty_like(x), empty_like(x)))
    def fanout(x, y1, y2):
      d = dst(x); d += 1.0
      buf = l1(d)
      y1[:] = buf
      d2 = dst(buf); d2 *= 3.0
      y2[:] = d2
    x = np.arange(2*256, dtype=np.float32).reshape(2, 16, 16)
    sink = fanout(UOp.param(0, F32, x.shape), UOp.param(1, F32, x.shape), UOp.param(2, F32, x.shape))
    k = lower.Lower(sink, tuple(u for u in sink.toposort() if u.op is Ops.PARAM))
    from tinybh.compiler import NCRISC, UNPACK
    self.assertFalse(any(e.p == NCRISC and e.c == UNPACK for e in k.es))
    r1, r2 = fanout(Tensor(x).realize())
    np.testing.assert_array_equal(r1.numpy(), x + 1.0)
    np.testing.assert_array_equal(r2.numpy(), (x + 1.0) * 3.0)

  @card
  def test_bcast_all_full_grid(self):
    # Full-grid RECT_ALL broadcast (both L1 bcast_all on NoC1 and DRAM share(..., mcast_all(noc=0)) on NoC0) across all 138 workers.
    from tinybh import bcast_all, mcast_all, share, grid, core_id, when
    nw = grid().workers
    @kernel(cores=nw, out=lambda x: Tensor.empty(nw, 16, 16, dtype=x.dtype))
    def l1_bcast(x, y):
      c = core_id()
      buf = l1(1, dtype=F32)
      with when(c.eq(0)): buf[:] = x
      bcast_all(buf)
      y[c] = buf
    @kernel(cores=nw, out=lambda x: Tensor.empty(nw, 16, 16, dtype=x.dtype))
    def dram_bcast(x, y):
      c = core_id()
      buf = l1(share(x, mcast_all(nw, noc=0)))
      y[c] = buf
    x = (np.arange(256, dtype=np.float32) + 1.5).reshape(1, 16, 16)
    ref = np.broadcast_to(x, (nw, 16, 16))
    np.testing.assert_array_equal(l1_bcast(Tensor(x).realize()).numpy(), ref)
    np.testing.assert_array_equal(dram_bcast(Tensor(x).realize()).numpy(), ref)
