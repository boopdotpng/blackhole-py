"""Regression checks for tracing, placement and scheduling."""
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import tinybh as bh
from tinybh import dtypes
from tinybh.compiler.ir import NCRISC, PACK
from tinybh.runtime.abi import DATA_BASE, L1Overflow


class TestFrontend(unittest.TestCase):
  def test_returned_view_cannot_shrink_dma_destination(self):
    @bh.kernel(cores=1)
    def copy(g, x):
      out = g.dram(x)
      out[...] = x.read()
      return out[0]

    with self.assertRaises(ValueError):
      copy.lower(bh.Buffer((2, 16, 16)), to="trace")

  def test_pack_into_l1_input_precedes_dma(self):
    @bh.kernel(cores=1)
    def fill(g, x, out):
      bh.zeros((16, 16)).pack(to=x)
      out[...] = x

    p = fill.lower(bh.l1((1, 16, 16)), bh.Buffer((1, 16, 16)), to="place")
    self.assertTrue(any(op.kind == "SYNC" and (op.arg.src, op.arg.dst) == (PACK, NCRISC) for op in p.ops), p.ops)

  def test_partial_column_counts_only_active_peers(self):
    @bh.kernel(cores=4)
    def broadcast(g, x):
      return x.multicast(root=(g.core.x, 0), to=g.core.col)

    p = broadcast.lower(bh.Buffer((1, 16, 16)), grid=bh.P150, to="trace")
    group = next(op.arg for op in p.ops if op.kind == "COPY")
    self.assertEqual(group.peers.evaluate({("special", "x"): 0, ("special", "y"): 0, ("special", "id"): 0}), 3)

  def test_snapshot_is_invariant_across_loop(self):
    @bh.kernel(cores=1)
    def add(g, out):
      old = g.eval(bh.zeros((16, 16)))
      for _, s in g.loop(3, carry=dict(acc=old)): s.next(acc=s.acc + (old + 1.))
      out[...] = s.acc

    p = add.lower(bh.Buffer((1, 16, 16)), to="trace")
    # The first add inside the loop must consume the initial zero, not the loop carry.
    old_plus_one = next(o for o in p.ops if o.kind == "SFPU" and o.scope)
    self.assertTrue(old_plus_one.src[0].scope == (), p.ops)

  def test_accumulated_mvmul_zeroes_and_double_buffers(self):
    @bh.kernel(cores=1)
    def mm(g, a, b):
      out = g.dram((10, 4, 4, 16, 16), dtypes.bf16)
      for j in g.loop(10):
        k = g.range(8)
        out[j] = a[k].matmul(b[k], fidelity=2).sum(k).pack(dtypes.bf16, round=False)
      return out

    p = mm.lower(bh.l1((8, 4, 16, 16), dtypes.bf16), bh.l1((8, 4, 16, 16), dtypes.bf16), to="place")
    init = next(o for o in p.ops if o.kind == "SFPU")
    product = next(o for o in p.ops if o.kind == "FPU")
    self.assertEqual((init.arg.kind, p.placement[product.dst[0].id].depth), ("zeroacc", 2))

  def test_otherwise_merges_both_branches(self):
    @bh.kernel(cores=1)
    def pick(g, x, *, style):
      n = g.param("n", 0, 4)
      out = g.dram((1, 16, 16))
      other = {"add": x[1] + 1., "negate": -x[1], "zero": 0.}[style]
      out[...] = (n < 2).where(x[0], other)
      return out

    for style in ("add", "negate", "zero"):
      p = pick.specialize(style=style).lower(bh.l1((2, 16, 16)), to="trace")
      joins = [(o.kind, len(o.src), len(o.dst)) for o in p.ops if o.kind in ("IF", "ELSE", "END")]
      self.assertEqual(joins, [("IF", 0, 0), ("ELSE", 1, 0), ("END", 1, 1)], style)
      self.assertTrue(p.lower().binary.image, style)

    # A branch-local definition cannot escape its region. An effect after
    # a branch also prevents attaching an else arm to that branch.
    @bh.kernel(cores=1)
    def bad(g, x, *, gap):
      n = g.param("n", 0, 4)
      with g.when(n < 2): v = g.eval(x[0])
      if gap:
        g.eval(x[1])
        with g.otherwise(): g.eval(x[1])
      return v.pack()

    for gap in (True, False):
      with self.assertRaises(ValueError): bad.specialize(gap=gap).lower(bh.l1((2, 16, 16)), to="trace")

  def test_element_shapes_and_round_trip(self):
    for shape in [(1, 64), (4, 1, 16), (2, 32, 48), (3, 64, 16)]:
      spec = bh.Buffer(shape)
      self.assertEqual(spec.shape, shape)
      self.assertEqual(spec.nbytes, 4 * np.prod(shape))
      self.assertEqual(spec.view(-1, 1, 16).view(shape).shape, shape)
      raw = np.arange(spec.numel, dtype=np.float32).reshape(spec.storage_shape)
      self.assertEqual(spec.unpack(raw).shape, shape)
    self.assertEqual(bh.Buffer((1, 64), dtypes.bf16).nbytes, 128)
    self.assertEqual(bh.Buffer((16, 64), dtypes.bfp4).storage_shape, (4, 9, 16))
    for shape in [(8,), (3, 16), (16, 17), (16, 0)]:
      with self.assertRaises(ValueError): bh.Buffer(shape)

    @bh.kernel(cores=1)
    def copy(g, x):
      result = g.dram(x.shape)
      for i in g.loop(x.shape[0]):
        result[i] = x[i].read()
      return result

    built = copy.build(bh.Buffer((2, 1, 64)))
    self.assertEqual(built.lower().outputs[0].shape, (2, 1, 64))
    with self.assertRaises(TypeError): built.lower(bh.Buffer((2, 4, 1, 16)))

  def test_read_depth_respects_lifetimes_and_persistent_space(self):
    from tinybh.runtime.abi import DATA_BASE, L1_END

    @bh.kernel(cores=1)
    def stream(g, x, *, depth=None):
      scratch = g.l1((16, 16))
      for j in range(2):
        for i in g.loop(8):
          x[j, i].read(depth=depth).pack(to=scratch)
      x[0, 0] = scratch

    def depths(p):
      return [p.placement[o.dst[0].id].depth for o in p.ops if o.kind == "COPY" and o.arg == "read"]

    class Card:
      grid, l1_limits = bh.P150, (L1_END, DATA_BASE)

    card = Card()
    x = bh.Buffer((2, 8, 16, 16), mem=bh.Mem(card, 0, 16384, "dram"))
    full = stream.lower(x)
    self.assertEqual(depths(full), [8, 8])
    self.assertIsNone(full.result([x]))
    graph = bh.CommandGraph()
    self.assertIsNone(stream.enqueue(graph, x))
    self.assertEqual(graph.ops[0].writes, (x.mem,))
    card.l1_limits = (DATA_BASE + 3 * 1024,)
    small = stream.lower(x)
    self.assertEqual(depths(small), [2, 2])
    self.assertLessEqual(small.binary.l1_end, card.l1_limits[0])
    # Stop at the queue boundary so this tests planning without a card.
    with patch("tinybh.runtime.graph.CompiledGraph") as compiled:
      graph.compile()
      op = compiled.call_args.args[0][0]
      self.assertEqual(op.payload[0], small.binary)
      self.assertEqual(depths(compiled.call_args.kwargs["kernels"][op.payload[0].pid]), [2, 2])
    with self.assertRaises(bh.L1Overflow): stream.specialize(depth=3).lower(x)
    card.l1_limits = (DATA_BASE + 2 * 1024,)
    with self.assertRaisesRegex(bh.L1Overflow, "depth=1"): stream.lower(x)
    self.assertEqual(depths(stream.specialize(depth=1).lower(x)), [1, 1])

  def test_returned_scratch_is_whole_and_written(self):
    @bh.kernel(cores=1)
    def fill(g, *, mode):
      scratch = g.l1((2, 1, 64))
      if mode == "empty": return scratch
      if mode == "accumulate": bh.zeros((1, 64)).pack(to=scratch[0], add=True)
      bh.zeros((1, 64)).pack(to=scratch[0])
      bh.zeros((1, 64)).pack(to=scratch[1])
      return scratch[1] if mode == "slice" else scratch

    for mode in ("empty", "slice", "accumulate"):
      with self.assertRaises(ValueError): fill.specialize(mode=mode).lower()
    self.assertEqual(fill.specialize(mode="whole").lower().outputs[0].shape, (2, 1, 64))

  def test_the_op_vocabulary_is_ten_kinds(self):
    @bh.kernel(cores=20)
    def k(g, x):
      n = g.param("n", 0, 4)
      out = g.dram((20, 16, 16))
      mine = x[g.core.id].read()
      theirs = mine.send(to=((g.core.x + 1) % 2, g.core.y))
      i = g.range(4)
      acc = (mine[i] @ theirs[i]).sum(i)
      v = bh.stack(acc, g.eval(theirs[0], via_srca=True))[0]
      out[g.core.id] = (n < 2).where((v * 2.).eval() + 1., v.sum(over=bh.rows).bcast(row=0))
      return out

    forms = {"COPY": {"read", "write", "Send"}, "UNPACK": {"unpack"}, "FPU": {"mma", "widen"}, "SFPU": {"Lanes", "Reduce", "Bcast", "Stack"},
             "PACK": {"tuple"}, "RANGE": {"Region"}, "IF": {"Region"}, "ELSE": {"Region"}, "END": {"Region"}}
    trace = k.lower(bh.Buffer((20, 4, 16, 16), dtypes.bf16), to="trace")
    seen = {}
    for o in trace.ops:
      form = o.arg if isinstance(o.arg, str) else o.arg.kind if o.kind == "FPU" else type(o.arg).__name__
      seen.setdefault(o.kind, set()).add(form)
    self.assertEqual(seen, forms)
    # `.eval()` leaves no op of its own: it marks the lane op that made the value.
    self.assertEqual([o.arg.pinned for o in trace.ops if o.kind == "SFPU" and type(o.arg).__name__ == "Lanes"], [False, True, False])
    # The loop body and each arm of the branch hand their value to the join through the op that ends them.
    closers = [(o.kind, len(o.src), len(o.dst)) for o in trace.ops if o.kind in ("ELSE", "END")]
    self.assertEqual(closers, [("END", 1, 1), ("ELSE", 1, 0), ("END", 1, 1)])
    # Placement adds the tenth kind, and every process sees its own side of each SYNC.
    from tinybh.compiler.ir import KINDS
    placed = k.lower(bh.Buffer((20, 4, 16, 16), dtypes.bf16), to="streams")
    self.assertEqual({o.kind for o in placed.ops}, set(KINDS))
    for role, stream in enumerate(placed.streams):
      self.assertLessEqual({o.kind for o in stream}, set(KINDS))
      self.assertTrue(all(role in (o.arg.src, o.arg.dst) and o.arg.via for o in stream if o.kind == "SYNC"))
    self.assertTrue(k.lower(bh.Buffer((20, 4, 16, 16), dtypes.bf16)).binary.image)

  def test_scratch_packed_in_a_loop_outlives_every_trip(self):
    @bh.kernel(cores=1)
    def k(g, x):
      out = g.dram((4, 16, 16))
      buf = g.l1((4, 16, 16))
      for i in g.loop(4):
        tile = x[i].read(depth=1)  # dead after the unpack, before the first pack into `buf`
        (tile + 1.).pack(to=buf[i])
      out[...] = buf
      return out

    # The buffer is a declaration on the program, not an op. It is live from the loop that first packs into it, so the tile
    # read by a later trip can never land on it: with room for only one of the two, placement refuses the kernel.
    trace = k.lower(bh.Buffer((4, 16, 16)), to="trace")
    self.assertEqual([x.shape for x in trace.scratch], [(4, 16, 16)])
    need = DATA_BASE + 4 * 1024 + 1024
    p = replace(trace, l1_limit=need).lower(to="place")
    buf = p.placement[trace.scratch[0].id]
    tile = p.placement[next(o.dst[0].id for o in p.ops if o.kind == "COPY" and o.arg == "read")]
    self.assertEqual((buf.size, tile.size), (4096, 1024))
    self.assertFalse(buf.at < tile.end and tile.at < buf.end, (buf, tile))
    with self.assertRaises(L1Overflow): replace(trace, l1_limit=need - 64).lower(to="place")

  def test_consecutive_lane_ops_are_one_pass(self):
    def passes(fn, **kw):
      @bh.kernel(cores=1)
      def k(g, x):
        out = g.dram((16, 16))
        out[...] = fn(x.read()).pack()
        return out
      return [o for o in k.lower(bh.Buffer((2, 16, 16)), to="select", **kw).ops if o.kind == "SFPU"]

    # A whole expression over values already in Dst is one pass.
    def tree(l):
      a, b = l[0], l[1]
      return (a > b).where(a * b + 1., (a - b) * (a + b))
    self.assertEqual(len(passes(tree)), 1)
    # The two loads can run before the shared pass.
    self.assertEqual(len(passes(lambda l: l[0] * 2. + l[1] * 3.)), 1)
    # A value read twice by one pass is shared inside it. Read by two passes, or pinned by eval, it is stored.
    def shared(l):
      a = l[0]
      e = a * a
      return e * e + e
    self.assertEqual(len(passes(shared)), 1)
    def pinned(l):
      a = l[0]
      return (a * a).eval() + a
    self.assertEqual(len(passes(pinned)), 2)

  def test_a_pass_that_needs_too_many_lregs_is_split(self):
    @bh.kernel(cores=1)
    def k(g, x, *, split):
      out = g.dram((16, 16))
      a = x.read()
      terms = [a.silu(fast=True), a.tanh(fast=True)]  # two lut6 tables, and a pass holds one
      out[...] = ((terms[0].eval() if split else terms[0]) + terms[1]).pack()
      return out

    for split in (False, True):
      p = k.specialize(split=split).lower(bh.Buffer((16, 16)))
      self.assertEqual(sum(o.kind == "SFPU" for o in p.ops), 2)  # one pass per table, with or without the hint

  def test_lane_index_intrinsics_and_full(self):
    @bh.kernel(cores=1)
    def k(g, x):
      out = g.dram((16, 16))
      a = x.read()
      best = bh.full((16, 16), -1e30)
      best = best.maximum((bh.lane() < 4).where(a, 0.))
      mantissa = bh.sfpu.exman(a).cast(dtypes.f32) + (bh.lane() & 1).cast(dtypes.f32)
      out[...] = (best + mantissa).pack()
      return out

    p = k.lower(bh.Buffer((16, 16)), to="select")
    self.assertEqual(sum(o.kind == "SFPU" for o in p.ops), 1, p.summary())
    with self.assertRaisesRegex(ValueError, "carry expects"): bh.kernel(lambda g: next(g.loop(1, carry=dict(x=(16, 16)))), cores=1).lower()

  def test_explain_shows_rings_handshakes_and_loop_paths(self):
    from tests.kernels import attention, attention_args
    text = attention.lower(*attention_args(8)).summary()
    for part in ("rings:", "handshakes:", "by DValid", "by hardware semaphore", "by L1 counter", "loops:", "config writes hoisted"):
      self.assertIn(part, text)

    @bh.kernel(cores=1)
    def mm(g, a, b, *, k):
      i = g.range(k)
      out = g.dram((4, 4, 16, 16), dtypes.bf16)
      out[...] = (a[i] @ b[i]).sum(i)
      return out

    spec = bh.l1((8, 4, 16, 16), dtypes.bf16)
    self.assertIn("TRISC1: one MOP runs all 8 trips", mm.specialize(k=8).lower(spec, spec).summary())

  def test_source_registers_hold_one_token(self):
    # Corrupt a real trace to exercise errors unreachable in the graph API.
    @bh.kernel(cores=1)
    def k(g, a):
      i = g.range(2)
      return (a[i] @ a[0]).sum(i).pack()

    p = k.lower(bh.l1((2, 16, 16), dtypes.bf16), to="trace")
    self.assertTrue(p.lower().binary.image)
    unpack = next(o for o in p.ops if o.kind == "UNPACK")
    start = next(o for o in p.ops if o.kind == "RANGE")
    for message, extra in (("holds one token", [unpack, unpack]), ("nothing consumes", [unpack]), ("loop or branch", [unpack, start])):
      ops = extra if message == "nothing consumes" else extra + [o for o in p.ops if o.kind == "FPU"]
      with self.assertRaisesRegex(ValueError, rf"test_frontend\.py:\d+: .*{message}"):
        replace(p, ops=tuple(replace(o, id=i) for i, o in enumerate(ops))).lower("select")

  @unittest.skipUnless(int(os.getenv("TT_TEST_DEVICE") or 0), "requires a locked device")
  def test_materialized_slices_keep_distinct_register_offsets(self):
    @bh.kernel(cores=1)
    def rotary(g, x, cos, sin):
      v = x.read() * 1.
      a, b, c, s = v[:2], v[2:], cos.read(), sin.read()
      out = g.dram(x)
      out[...] = bh.stack(*(a * c - b * s), *(b * c + a * s))
      return out

    x = np.arange(1, 65, dtype=np.float32).reshape(4, 1, 16)
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device):
        args = [bh.Buffer.from_numpy(v, layout=bh.TILED, device=device) for v in (x, np.zeros_like(x[:2]), np.ones_like(x[:2]))]
        np.testing.assert_array_equal(rotary(*args).numpy(raw=True), np.concatenate([-x[2:], x[:2]]))

  @unittest.skipUnless(int(os.getenv("TT_TEST_DEVICE") or 0), "requires a locked device")
  def test_snapshot_and_mutable_dma_on_partial_column(self):
    @bh.kernel(cores=4)
    def update(g, x, local):
      old = g.eval(bh.zeros((16, 16)))
      for _, s in g.loop(3, carry=dict(acc=old)): s.next(acc=s.acc + (old + 1.))
      bias = x.multicast(to=g.core.col)
      (s.acc + bias).pack(to=local)
      out = g.dram((4, 16, 16))
      out[g.core.id] = local
      return out

    x = np.arange(256, dtype=np.float32).reshape(16, 16)
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device), bh.l1_scope():
        local = bh.Buffer.l1(x.shape, device=device, cores=0b1111)
        result = update(bh.Buffer.from_numpy(x, layout=bh.TILED, device=device), local)
        np.testing.assert_array_equal(result.numpy(), np.broadcast_to(x + 3, result.shape))
