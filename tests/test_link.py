"""TT-link lowering, and bit-exact streaming tests with TT_LINK set."""
import contextlib, io, struct, unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tinybh import Context, Device, GlobalCounters, Tensor, TinyJit, Variable, UOp, dtypes, getenv, kernel, cores, tiles, l1, dst, exchange, loop, when
from tinybh.helpers import TT_LINK
from tinybh.ir.ops import Ops, graph_rewrite, pm_flatten_linear
from tinybh.runtime.hcq import DepsTracker, pm_insert_copy_staging, sched_batches, device_of, get_call_outs_ins, Packets
from tinybh.runtime.tt import PKT_LINK, PKT_EXEC, PKT_WAIT, PKT_SIGNAL, PKT_COPY, TTQueue, RING_DEPTH, STAGE_CHUNK, STAGE_SLOTS
from tinybh.runtime.device import Buffer, Compiled
from tinybh.hw.program import Grid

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
    self.a, self.b, self.host = (UOp.param(i, dtypes.u8, 1048579, device=d) for i,d in enumerate(("TT", "TT:1", "HOST")))

  def test_exchange_pair(self):
    from tinybh.runtime.compile import lower_and_compile
    def program(dev, rounds):
      args = [UOp.param(i, dtypes.float, rounds*256, device=dev) for i in range(2)]
      return stream(*args, workers=1, count=1, rounds=rounds).call(*args)
    with Context(TT_LINK=11, TT_GRID="14,8"):
      a,b,c = lower_and_compile(UOp(Ops.LINEAR, src=(program("TT", 3), program("TT:1", 3), program("TT:1", 2)))).src
      self.assertEqual(tuple(map(device_of, sched_batches(UOp(Ops.LINEAR, src=(a,b)))[0])), ("TT", "TT:1"))
      for calls in ((a,), (a,c)):
        with self.assertRaisesRegex(ValueError, "matching"): sched_batches(UOp(Ops.LINEAR, src=calls))
    with Context(TT_LINK=-1, TT_GRID="14,8"):
      with self.assertRaisesRegex(ValueError, "TT_LINK"): sched_batches(UOp(Ops.LINEAR, src=(a,b)))

  def test_conditional(self):
    from tinybh.compiler.lower import compile_kernel
    @kernel
    def bad(x,y):
      c = cores(2)
      with when(c.eq(0)): tiles(y, 2, 1)[c] = l1(exchange(l1(tiles(x, 2, 1)[c])))
    with self.assertRaisesRegex(NotImplementedError, "unconditional"):
      compile_kernel(bad(*(UOp.param(i, dtypes.float, 512) for i in range(2))))

  def test_peer(self):
    with Context(TT_LINK=11, TT_GRID="14,8"):
      pair = graph_rewrite(self.b.store_call(self.a), pm_insert_copy_staging)
      batch, = sched_batches(pair)
      self.assertEqual(tuple(map(device_of, batch)), ("TT", "TT:1"))
      self.assertEqual(list(map(get_call_outs_ins, batch)), [((), (0,)), ((0,), ())])
      for call, send in zip(pair.src, (1, 0)):
        q = Packets(SimpleNamespace(link=75, timeline=SimpleNamespace(_buf=1)))
        q.transfer(call)
        self.assertEqual(len(q.blob), 128)
        self.assertEqual(struct.unpack_from("<II8xII", q.blob, 64), (PKT_LINK, send, 1048579, 75))
        self.assertEqual(q.addresses, {(call.src[1].arg.slot,None):[(72,0)]})

  def test_reject_invalid_commands(self):
    with self.assertRaisesRegex(ValueError, "staged"): device_of(UOp.native("tt_send").call(self.host))
    with self.assertRaisesRegex(NotImplementedError, "unsupported TT command"): device_of(UOp.native("unknown").call(self.a))

  def test_mixed(self):
    with Context(TT_LINK=11, TT_GRID="14,8"):
      calls = (self.a.store_call(self.host), self.b.store_call(self.a), self.host.store_call(self.b))
      lin = graph_rewrite(UOp(Ops.LINEAR, src=calls), pm_insert_copy_staging+pm_flatten_linear)
      self.assertEqual([tuple(map(device_of, batch)) for batch in sched_batches(lin)], [("TT",), ("TT", "TT:1"), ("TT:1",)])

  def test_without_link(self):
    with Context(TT_LINK=-1, TT_GRID="14,8"):
      a,b = graph_rewrite(self.b.store_call(self.a), pm_insert_copy_staging).src
      self.assertEqual(a.src[1].device, "HOST")
      self.assertIs(a.src[1], b.src[2])

# A recording queue lets us check the real capture and packet patcher without a card.
class Recorder(Compiled):
  inline_args, profile_slots, wait_timeout_ms, timestamp_divider, link = 128, 0, 50, 1350, 75
  iface = SimpleNamespace(grid=Grid())
  def __init__(self, device="TT"):
    super().__init__(device, self)
    self.compute, self.copy, self.submitted = self, self, []
  def check_l1(self, end, name):
    from tinybh.hw.program import L1_END
    assert end <= L1_END, name
  def alloc(self, n, options):
    buf = Buffer("HOST", n, preallocate=True)
    return buf.get_storage()
  def free(self, *args): pass
  def submit(self, buf):
    from tinybh.runtime.tt import PKT_SIZE, PKT_TIMESTAMP
    from tinybh.runtime.sys.memory import MMIOInterface
    self.submitted.append(buf)
    mv, tick = buf.host.mv, 1000
    for off in range(0, len(mv), PKT_SIZE):
      op, _, addr = struct.unpack_from("<IIQ", mv, off)
      if op == PKT_TIMESTAMP and addr:
        MMIOInterface(addr, 8, fmt="Q")[0] = tick
        tick += 1350
    self.timeline.host.view(fmt="Q")[0] += 1


class TestSubmission(unittest.TestCase):
  def test_dependencies(self):
    tracker = DepsTracker(["dma", "cp", "cp", "dma"])
    buf = UOp.param(0, dtypes.u8, 64, "TT")
    self.assertEqual(tracker.access_resources([(buf[:32], True)], 0), [])
    self.assertEqual(tracker.access_resources([(buf[32:], False)], 1), [])
    self.assertEqual(tracker.access_resources([(buf[8:16], False)], 2), [0])
    self.assertCountEqual(tracker.access_resources([(buf[12:40], True)], 3), [0,1,2])

  @Context(SCACHE=0, TT_GRID="14,8", TT_LINK=11, DEBUG=2, NO_COLOR=1, PARALLEL=0)
  def test_sharded_debug(self):
    cards = {d:Recorder(d) for d in ("TT","TT:1")}
    with patch.dict(Device._opened_devices, cards), contextlib.redirect_stdout(io.StringIO()) as output:
      n = 9*32*4*256
      x = Tensor.empty(2*n).shard(tuple(cards), 0).realize()
      y = Tensor.empty(n, device=tuple(cards))
      start = GlobalCounters.kernel_count
      sum_pair(x, y)
      y.realize()
      for i,dev in enumerate(cards.values()):
        packet = dev.submitted[-1].host.mv
        self.assertEqual(struct.unpack_from("<I", packet, 128)[0], PKT_EXEC)
        self.assertEqual(struct.unpack_from("<QQ", packet, 160), (x.uop.buffer.bufs[i]._buf, y.uop.buffer.bufs[i]._buf))
      lines = [line for line in output.getvalue().splitlines() if "sum_pair" in line]
      self.assertEqual([int(line.split()[2]) for line in lines], [start+1, start+2])
      self.assertTrue(all("DRAM " in line and "L1 " in line for line in lines))

  def test_ring_wrap(self):
    window = Buffer("HOST", 4096, preallocate=True)
    dev = SimpleNamespace(iface=SimpleNamespace(window=lambda core: (None,window.host)))
    q = TTQueue(dev, (1,1), 512)
    q.put, q.ptrs[1] = RING_DEPTH-1, RING_DEPTH-1
    q.submit(SimpleNamespace(_buf=0x123456789abcdef0, nbytes=128))
    self.assertEqual(q.ptrs[0], RING_DEPTH)
    self.assertEqual(q.ring[:3].tolist(), [0x9abcdef0, 0x12345678, 128])

  def test_stage_wrap(self):
    n = STAGE_CHUNK*STAGE_SLOTS + 3
    stage = Buffer("HOST", STAGE_CHUNK*STAGE_SLOTS, preallocate=True)
    ctl = Buffer("HOST", 32, initial_value=struct.pack("<4Q", *[STAGE_SLOTS]*4))
    dev = SimpleNamespace(stage=stage, stagectl=ctl, timeline=SimpleNamespace(_buf=1))
    host, card = UOp.new_buffer("HOST", n, dtypes.u8), UOp.param(0, dtypes.u8, n, "TT")
    host.buffer.ensure_allocated().host[:3], host.buffer.host[-3:] = b"old", b"new"
    waits = []
    dev.wait_signal = lambda _, value, index: waits.append(value)
    dev.reset_stage = lambda: None
    q = Packets(dev)
    q.transfer(card.store_call(host))
    self.assertEqual([q.blob[i] for i in range(64, len(q.blob), 64)], [PKT_WAIT, PKT_COPY, PKT_SIGNAL]*(STAGE_SLOTS+1))
    q.feed(())
    self.assertEqual(waits, [1,2,3,4,5,9])
    self.assertEqual(stage.host[:3], b"new")
    q = Packets(dev)
    q.transfer(host.store_call(card))
    q.feed(())
    self.assertEqual(waits[6:], [5,6,7,8,9,9])
    self.assertEqual(host.buffer.host[:3], b"new")

  @Context(SCACHE=0, TT_GRID="14,8", PARALLEL=0, DEBUG=0)
  def test_replay(self):
    @kernel
    def pick(x, y, row):
      c = cores(1)
      tiles(y, 1, 1)[c] = l1(tiles(x, 2, 1)[row])
    for inline in (0,128):
      dev = Recorder()
      dev.inline_args = inline
      @TinyJit
      def run(x, row):
        y = Tensor.empty(256)
        pick(x, y, row)
        return y
      with patch.dict(Device._opened_devices, {"TT":dev}):
        for i in range(4):
          x = Tensor.empty(768).realize()
          x.uop.buffer.ensure_allocated()
          y = run(x[256:], Variable("row", 0, 1).bind(i%2))
          buf = dev.submitted[-1]
          mv = buf.base.host.mv
          self.assertEqual(struct.unpack_from("<I", mv, 64)[0], PKT_EXEC)
          at = 96 if inline else struct.unpack_from("<Q", mv, 64+28)[0] - buf._buf
          self.assertEqual(struct.unpack_from("<QQii", mv, at), (x.uop.buffer._buf, y.uop.buffer._buf, i%2, 256))
        self.assertIs(dev.submitted[1], dev.submitted[-1])

@unittest.skipUnless(TT_LINK >= 0 and Device.available(), "needs two linked cards")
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
