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
