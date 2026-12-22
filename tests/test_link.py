"""HCQ TT-link lowering, and bit-exact streaming tests with TT_LINK set."""
import struct, unittest
import numpy as np
from tinybh import Context, Device, Tensor, TinyJit, UOp, dtypes, getenv, kernel, cores, tiles, l1, dst, exchange, loop, when
from tinybh.ir.ops import Ops, graph_rewrite, pm_flatten_linear
from tinybh.runtime.hcq import pm_insert_copy_staging, sched_batches, make_submit
from tinybh.runtime.tt import PKT_LINK, TTQueue

@kernel
def stream(x, y, *, workers, count, rounds):
  c = cores(workers)
  for i in loop(rounds):
    a = l1(tiles(x, rounds, workers, count)[i,c], depth=1 if count > 256 else 2)
    b = l1(exchange(a), depth=1 if count > 256 else 2)
    tiles(y, rounds, workers, count)[i,c] = b

@kernel
def sum_pair(x, y):
  c = cores(32)
  for i in loop(9):
    a = l1(tiles(x, 9, 32, 4)[i,c], depth=2)
    other = l1(exchange(a), depth=2)
    d = dst(a, at=0)
    d[:] = d + dst(other, at=4)
    tiles(y, 9, 32, 4)[i,c] = l1(d)

class TestLink(unittest.TestCase):
  def setUp(self):
    self.a, self.b, self.host = (UOp.param(i, dtypes.u8, 1048579, device=d) for i,d in enumerate(("TT", "TT:1", "CPU")))

  def test_exchange_pair(self):
    from tinybh.runtime.compile import lower_and_compile
    def program(dev, rounds):
      args = [UOp.param(i, dtypes.float, rounds*256, device=dev) for i in range(2)]
      return stream(*args, workers=1, count=1, rounds=rounds).call(*args)
    with Context(DEV="KMD+TT::p150a:link=75"):
      a,b,c = lower_and_compile(UOp(Ops.LINEAR, src=(program("TT", 3), program("TT:1", 3), program("TT:1", 2)))).src
      self.assertEqual(sched_batches(UOp(Ops.LINEAR, src=(a,b)), True).src[0].arg.hcq.device, ("TT", "TT:1"))
      for calls in ((a,), (a,c)):
        with self.assertRaisesRegex(ValueError, "matching"): sched_batches(UOp(Ops.LINEAR, src=calls), False)
    with Context(DEV="KMD+TT::p150a"):
      with self.assertRaisesRegex(ValueError, "TT_LINK"): sched_batches(UOp(Ops.LINEAR, src=(a,b)), False)

  def test_conditional(self):
    from tinybh.compiler.lower import compile_kernel
    @kernel
    def bad(x,y):
      c = cores(2)
      with when(c.eq(0)): tiles(y, 2, 1)[c] = l1(exchange(l1(tiles(x, 2, 1)[c])))
    with self.assertRaisesRegex(NotImplementedError, "unconditional"):
      compile_kernel(bad(*(UOp.param(i, dtypes.float, 512) for i in range(2))))

  def test_peer(self):
    with Context(DEV="KMD+TT::p150a:link=75"):
      pair = graph_rewrite(self.b.store_call(self.a), pm_insert_copy_staging)
      batch, = sched_batches(pair, True).src
      self.assertEqual(batch.arg.hcq.device, ("TT", "TT:1"))
      self.assertEqual([k[-1] for k in batch.arg.hcq.kernels], [((), (0,)), ((0,), ())])
      for call, send in zip(pair.src, (1, 0)):
        dev = call.src[1].device
        q = TTQueue(make_submit(call, dev=dev, queue="COPY:0", deps=(UOp.group(),)))
        q.q_rewrite.rewrite(call, ctx=q)
        self.assertEqual(len(q.blob), 64)
        self.assertEqual(struct.unpack_from("<II8xII", q.blob), (PKT_LINK, send, 1048579, 75))
        self.assertEqual(q.patches[0][1].src[0].arg, (dev,))

  def test_mixed(self):
    with Context(DEV="KMD+TT::p150a:link=75"):
      calls = (self.a.store_call(self.host), self.b.store_call(self.a), self.host.store_call(self.b))
      lin = graph_rewrite(UOp(Ops.LINEAR, src=calls), pm_insert_copy_staging+pm_flatten_linear)
      self.assertEqual([x.arg.hcq.device for x in sched_batches(lin, False).src], [("TT", "CPU"), ("TT", "TT:1"), ("TT:1", "CPU")])

  def test_without_link(self):
    with Context(DEV="KMD+TT::p150a"):
      a,b = graph_rewrite(self.b.store_call(self.a), pm_insert_copy_staging).src
      self.assertEqual(a.src[1].device, "CPU")
      self.assertIs(a.src[1], b.src[2])

@unittest.skipUnless(getenv("TT_LINK", -1) >= 0 and Device.DEFAULT.startswith("TT"), "needs two linked cards")
class TestLinkCards(unittest.TestCase):
  def test_exchange(self):
    # All packets differ, including the short tail after multiple wraps.
    rng = np.random.default_rng(42)
    for workers,count,rounds in ((1, 545, 3), (3, 1, 13), (9, 17, 11), (64, 16, 9), (17, 129, 2)):
      data = rng.integers(2**32, size=(2, workers*count*rounds*256), dtype=np.uint32).view(np.float32)
      x,y = (Tensor(a, device=d).realize() for a,d in zip(data, ("TT", "TT:1")))
      # Skew the two sequence counters with an ordinary one-way copy.
      np.testing.assert_array_equal(x.to("TT:1").realize().numpy().view(np.uint32), data[0].view(np.uint32))
      outs = [Tensor.empty(t.numel(), dtype=t.dtype, device=t.device) for t in (x,y)]
      for t,out in zip((x,y), outs): stream(t, out, workers=workers, count=count, rounds=rounds)
      outs[0].realize(outs[1])
      for out,ref in zip(outs, data[::-1]): np.testing.assert_array_equal(out.numpy().view(np.uint32), ref.view(np.uint32))

  def test_exchange_in_place(self):
    @kernel
    def swap(x, y):
      c = cores(2)
      a = l1(tiles(x, 2, 1024)[c])
      for _ in loop(5): a[:] = exchange(a)
      tiles(y, 2, 1024)[c] = a
    data = np.arange(2*2*1024*256, dtype=np.float32).reshape(2,-1)
    devs = ("TT", "TT:1")
    outs = [Tensor.empty(data.shape[1], dtype=dtypes.float, device=d) for d in devs]
    for src,d,out in zip(data, devs, outs): swap(Tensor(src, device=d).realize(), out)
    outs[0].realize(outs[1])
    for out,ref in zip(outs, data[::-1]): np.testing.assert_array_equal(out.numpy(), ref)

  def test_exchange_sharded(self):
    devs = ("TT", "TT:1")
    data = np.random.default_rng(9).integers(-20, 20, size=(2, 9*32*4*256)).astype(np.float32)
    x = Tensor(data, device="TT").realize().shard(devs, 0).realize()
    y = Tensor.empty(data.shape[1], dtype=dtypes.float, device=devs)
    sum_pair(x, y)
    y.realize()
    for i in range(2): np.testing.assert_array_equal(Tensor(y.uop.unsharded_base.mselect(i)).numpy(), data[0]+data[1])

  def test_exchange_reduce(self):
    @TinyJit
    def run(x,y):
      a,b = (Tensor.empty(t.numel(), dtype=t.dtype, device=t.device) for t in (x,y))
      sum_pair(x,a)
      sum_pair(y,b)
      a.realize(b)
      return a,b
    for i in range(5):
      x,y = np.random.default_rng(i).integers(-20, 20, size=(2, 9*32*4*256)).astype(np.float32)
      for out in run(Tensor(x, device="TT").realize(), Tensor(y, device="TT:1").realize()):
        np.testing.assert_array_equal(out.numpy(), x+y)

  def test_stream(self):
    for n in (1, 16383, 16384, 16385, 8*16384, (8 << 20)+3):
      x = np.random.default_rng(n).integers(256, size=n, dtype=np.uint8)
      y = Tensor(x, device="TT").realize().to("TT:1").realize()
      np.testing.assert_array_equal(y.numpy(), x)
      np.testing.assert_array_equal(y.to("TT").realize().numpy(), x)

  def test_shard(self):
    x = np.random.default_rng(42).integers(256, size=(2, 262144), dtype=np.uint8)
    a = Tensor(x, device="TT").realize()
    for axis in (None, 0):
      b = a.shard(("TT", "TT:1"), axis).realize()
      for i in range(2):
        lane = Tensor(b.uop.unsharded_base.mselect(i))
        np.testing.assert_array_equal(lane.numpy(), (x if axis is None else x[i]).flatten())

  def test_offsets(self):
    x = np.random.default_rng(4).integers(256, size=40000, dtype=np.uint8)
    y = np.full_like(x, 0x55)
    a = Tensor(x, device="TT").realize().uop.buffer
    b = Tensor(y, device="TT:1").realize().uop.buffer
    n = 32775
    for src,dst_offset in ((3, 5), (64, 128), (16, 32)):
      b.view(n, dst_offset).ensure_allocated().copy_from(a.view(n, src).ensure_allocated())
      y[dst_offset:dst_offset+n] = x[src:src+n]
      np.testing.assert_array_equal(np.frombuffer(b.as_memoryview(), np.uint8), y)

  def test_compute(self):
    @kernel
    def add(x, y, z):
      c = cores(64)
      a = dst(l1(tiles(x, 64, 4)[c]), at=0)
      b = dst(l1(tiles(y, 64, 4)[c]), at=4)
      a[:] = a + b
      tiles(z, 64, 4)[c] = l1(a)
    @TinyJit
    def reduce(x, y):
      a = Tensor.empty(x.numel(), dtype=dtypes.float, device="TT")
      b = Tensor.empty(y.numel(), dtype=dtypes.float, device="TT:1")
      add(x, y.to("TT"), a)
      add(x.to("TT:1"), y, b)
      a.realize(b)
      return a,b
    for i in range(5):
      x,y = np.random.default_rng(i).integers(-20, 20, size=(2, 64*4*256)).astype(np.float32)
      a,b = reduce(Tensor(x, device="TT").realize(), Tensor(y, device="TT:1").realize())
      for t in (a,b): np.testing.assert_array_equal(t.numpy(), x+y)

  def test_jit(self):
    @TinyJit
    def swap(x, y):
      a,b = x.to("TT:1"), y.to("TT")
      a.realize(b)
      return a,b
    for i in range(6):
      x,y = np.random.default_rng(i).integers(256, size=(2, 500003), dtype=np.uint8)
      a,b = swap(Tensor(x, device="TT").realize(), Tensor(y, device="TT:1").realize())
      np.testing.assert_array_equal(a.numpy(), x)
      np.testing.assert_array_equal(b.numpy(), y)

if __name__ == "__main__": unittest.main()
