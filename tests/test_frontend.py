"""Regression checks for tracing, placement and scheduling."""
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import dsl
from tinybh.compiler.ir import NCRISC, PACK
from tinybh.runtime.abi import DATA_BASE, L1Overflow


class TestFrontend(unittest.TestCase):
  def test_returned_view_cannot_shrink_dma_destination(self):
    @dsl.kernel(cores=1)
    def copy(x: bh.dram((2, 16, 16), dtypes.f32)):
      out = bh.dram.empty(x)
      out[...] = x.read()
      return out[0]

    with self.assertRaises(ValueError):
      copy.lower(to="trace")

  def test_pack_into_l1_input_precedes_dma(self):
    @dsl.kernel(cores=1)
    def fill(x: bh.l1((1, 16, 16), dtypes.f32), out: bh.dram((1, 16, 16), dtypes.f32)):
      bh.zeros((16, 16)).pack(to=x)
      out[...] = x

    p = fill.lower(to="place")
    self.assertTrue(any(op.kind == "SYNC" and (op.arg.src, op.arg.dst) == (PACK, NCRISC) for op in p.ops), p.ops)

  def test_partial_column_counts_only_active_peers(self):
    @dsl.kernel(cores=4)
    def broadcast(x: bh.dram((1, 16, 16), dtypes.f32)):
      return x.multicast(root=(bh.core.x, 0), to=bh.core.col)

    p = broadcast.lower(grid=bh.P150, to="trace")
    group = next(op.arg for op in p.ops if op.kind == "COPY")
    self.assertEqual(group.peers.evaluate({("special", "x"): 0, ("special", "y"): 0, ("special", "id"): 0}), 3)

  def test_snapshot_is_invariant_across_loop(self):
    @dsl.kernel(cores=1)
    def add(out: bh.dram((1, 16, 16), dtypes.f32)):
      acc = bh.zeros((16, 16))
      old = acc.value
      for _ in bh.loop(3):
        acc += old + 1.
      out[...] = acc.pack()

    p = add.lower(to="trace")
    # The first add inside the loop must consume the initial zero, not the loop carry.
    old_plus_one = next(o for o in p.ops if o.kind == "SFPU" and o.scope)
    self.assertTrue(old_plus_one.src[0].scope == (), p.ops)

  def test_accumulated_mvmul_zeroes_and_double_buffers(self):
    @dsl.kernel(cores=1)
    def mm(a: bh.l1((8, 4, 16, 16), dtypes.bf16), b: bh.l1((8, 4, 16, 16), dtypes.bf16)):
      out = bh.dram.empty((10, 4, 4, 16, 16), dtypes.bf16)
      for j in bh.loop(10):
        acc = bh.zeros((64, 64))
        for k in bh.loop(8): acc.mvmul(a[k].unpack_b(), b[k].unpack_a(), fidelity=2)
        out[j] = acc.pack(dtypes.bf16, round=False)
      return out

    p = mm.lower(to="place")
    init = next(o for o in p.ops if o.kind == "SFPU")
    product = next(o for o in p.ops if o.kind == "FPU")
    self.assertEqual((init.arg.kind, p.placement[product.dst[0].id].depth), ("zeroacc", 2))

  def test_otherwise_merges_both_branches(self):
    @dsl.kernel(cores=1)
    def pick(x: bh.l1((2, 16, 16)), n: dtypes.i32[0:4], *, style):
      out = bh.dram.empty((1, 16, 16))
      if style == "var":
        v = bh.var()
        with bh.when(n < 2): v.set(x[0].unpack_dst())
        with bh.otherwise(): v.set(x[1].unpack_dst() + 1.)
      else:
        v = bh.zeros((16, 16))
        with bh.when(n < 2): v += x[0].unpack_dst()
        if style == "else":
          with bh.otherwise(): v -= x[1].unpack_dst()
      out[...] = v.pack()
      return out

    # ELSE takes what the taken branch hands on, END what the other branch does, and END defines the merged value.
    def shape(style): return [(o.kind, len(o.src), len(o.dst)) for o in pick.lower(style=style, to="trace").ops if o.kind in ("IF", "ELSE", "END")]
    for style in ("var", "else", "when"): self.assertEqual(shape(style), [("IF", 0, 0), ("ELSE", 1, 0), ("END", 1, 1)], style)
    for style in ("var", "else", "when"): self.assertTrue(pick.compile(style=style).image, style)

    @dsl.kernel(cores=1)
    def bad(x: bh.l1((2, 16, 16)), n: dtypes.i32[0:4], *, mode):
      out = bh.dram.empty((1, 16, 16))
      v = bh.var()
      with bh.when(n < 2): v.set(x[0].unpack_dst())
      if mode == "gap": x[1].unpack_dst()
      if mode != "unset":
        with bh.otherwise(): v.set(x[1].unpack_dst())
      else:
        with bh.otherwise(): pass
      out[...] = v.pack()
      return out

    for mode in ("gap", "unset"):
      with self.assertRaises(ValueError): bad.lower(mode=mode, to="trace")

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

    @dsl.kernel(cores=1)
    def copy(x: bh.dram(("n", 1, 64))):
      result = bh.dram.empty(x.shape)
      for i in bh.loop(x.shape[0]):
        result[i] = x[i].read()
      return result

    self.assertEqual(copy.lower(n=2).outputs[0].shape, (2, 1, 64))
    with self.assertRaises(TypeError): copy.lower(bh.Buffer((2, 4, 1, 16)))

  def test_read_depth_respects_lifetimes_and_persistent_space(self):
    from tinybh.runtime.abi import DATA_BASE, L1_END

    @dsl.kernel(cores=1)
    def stream(x: bh.dram((2, 8, 16, 16)), *, depth=None):
      scratch = bh.l1.empty((16, 16))
      for j in range(2):
        for i in bh.loop(8):
          x[j, i].read(depth=depth).unpack_dst().pack(to=scratch)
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
    with self.assertRaises(bh.L1Overflow): stream.lower(x, depth=3)
    card.l1_limits = (DATA_BASE + 2 * 1024,)
    with self.assertRaisesRegex(bh.L1Overflow, "depth=1"): stream.lower(x)
    self.assertEqual(depths(stream.lower(x, depth=1)), [1, 1])

  def test_returned_scratch_is_whole_and_written(self):
    @dsl.kernel(cores=1)
    def fill(*, mode):
      scratch = bh.l1.empty((2, 1, 64))
      if mode == "empty": return scratch
      if mode == "accumulate": bh.zeros((1, 64)).pack(to=scratch[0], add=True)
      bh.zeros((1, 64)).pack(to=scratch[0])
      bh.zeros((1, 64)).pack(to=scratch[1])
      return scratch[1] if mode == "slice" else scratch

    for mode in ("empty", "slice", "accumulate"):
      with self.assertRaises(ValueError): fill.lower(mode=mode)
    self.assertEqual(fill.lower(mode="whole").outputs[0].shape, (2, 1, 64))

  def test_the_op_vocabulary_is_ten_kinds(self):
    @dsl.kernel(cores=20)
    def k(x: bh.dram((20, 4, 16, 16), dtypes.bf16), n: dtypes.i32[0:4]):
      out = bh.dram.empty((20, 16, 16))
      mine = x[bh.core.id].read()
      theirs = mine.send(to=((bh.core.x + 1) % 2, bh.core.y))
      acc = bh.zeros((16, 16))
      for i in bh.loop(4): acc.mvmul(mine[i].unpack_b(), theirs[i].unpack_a())
      wide = theirs[0].unpack_a().widen()
      v = bh.var(bh.stack(acc.value, wide)[0])
      with bh.when(n < 2): v.set((v.value * 2.).eval() + 1.)
      with bh.otherwise(): v.set(v.value.sum(over=bh.rows).bcast(row=0))
      out[bh.core.id] = v.pack()
      return out

    forms = {"COPY": {"read", "write", "Send"}, "UNPACK": {"unpack"}, "FPU": {"mma", "widen"}, "SFPU": {"Lanes", "Reduce", "Bcast", "Stack"},
             "PACK": {"tuple"}, "RANGE": {"Region"}, "IF": {"Region"}, "ELSE": {"Region"}, "END": {"Region"}}
    trace = k.lower(to="trace")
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
    placed = k.lower(to="streams")
    self.assertEqual({o.kind for o in placed.ops}, set(KINDS))
    for role, stream in enumerate(placed.streams):
      self.assertLessEqual({o.kind for o in stream}, set(KINDS))
      self.assertTrue(all(role in (o.arg.src, o.arg.dst) and o.arg.via for o in stream if o.kind == "SYNC"))
    self.assertTrue(k.lower().binary.image)

  def test_scratch_packed_in_a_loop_outlives_every_trip(self):
    @dsl.kernel(cores=1)
    def k(x: bh.dram((4, 16, 16), dtypes.f32)):
      out = bh.dram.empty((4, 16, 16))
      buf = bh.l1.empty((4, 16, 16))
      for i in bh.loop(4):
        tile = x[i].read(depth=1)  # dead after the unpack, before the first pack into `buf`
        (tile.unpack_dst() + 1.).pack(to=buf[i])
      out[...] = buf
      return out

    # The buffer is a declaration on the program, not an op. It is live from the loop that first packs into it, so the tile
    # read by a later trip can never land on it: with room for only one of the two, placement refuses the kernel.
    trace = k.lower(to="trace")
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
      @dsl.kernel(cores=1)
      def k(x: bh.dram((2, 16, 16), dtypes.f32)):
        out = bh.dram.empty((16, 16))
        out[...] = fn(x.read()).pack()
        return out
      return [o for o in k.lower(to="select", **kw).ops if o.kind == "SFPU"]

    # A whole expression over values already in Dst is one pass.
    def tree(l):
      a, b = l[0].unpack_dst(), l[1].unpack_dst()
      return bh.where(a > b, a * b + 1., (a - b) * (a + b))
    self.assertEqual(len(passes(tree)), 1)
    # An unpack between two lane ops ends the pass: fusing never moves a pass across another Dst verb.
    self.assertEqual(len(passes(lambda l: l[0].unpack_dst() * 2. + l[1].unpack_dst() * 3.)), 2)
    # A value read twice by one pass is shared inside it. Read by two passes, or pinned by eval, it is stored.
    def shared(l):
      a = l[0].unpack_dst()
      e = a * a
      return e * e + e
    self.assertEqual(len(passes(shared)), 1)
    def pinned(l):
      a = l[0].unpack_dst()
      return (a * a).eval() + a
    self.assertEqual(len(passes(pinned)), 2)

  def test_a_pass_that_needs_too_many_lregs_is_split(self):
    @dsl.kernel(cores=1)
    def k(x: bh.dram((1, 16, 16), dtypes.f32), *, split):
      out = bh.dram.empty((16, 16))
      a = x.read().unpack_dst()
      terms = [fn(a, fast=True) for fn in (bh.silu, bh.tanh)]  # two lut6 tables, and a pass holds one
      out[...] = ((terms[0].eval() if split else terms[0]) + terms[1]).pack()
      return out

    for split in (False, True):
      p = k.lower(split=split)
      self.assertEqual(sum(o.kind == "SFPU" for o in p.ops), 2)  # one pass per table, with or without the hint

  def test_lane_index_intrinsics_and_full(self):
    @dsl.kernel(cores=1)
    def k(x: bh.dram((1, 16, 16), dtypes.f32)):
      out = bh.dram.empty((16, 16))
      a = x.read().unpack_dst()
      best = bh.full((16, 16), -1e30)
      best.set(best.maximum(bh.where(bh.lane() < 4, a, 0.)))
      mantissa = bh.sfpu.exman(a).cast(dtypes.f32) + (bh.lane() & 1).cast(dtypes.f32)
      out[...] = (best + mantissa).pack()
      return out

    p = k.lower(to="select")
    self.assertEqual(sum(o.kind == "SFPU" for o in p.ops), 1, p.summary())
    with self.assertRaisesRegex(TypeError, "Dst value"): dsl.kernel(lambda: bh.var((16, 16)), cores=1).lower()

  def test_explain_shows_rings_handshakes_and_loop_paths(self):
    from tests.kernels import attention
    text = attention.lower(n=8).summary()
    for part in ("rings:", "handshakes:", "by DValid", "by hardware semaphore", "by L1 counter", "loops:", "config writes hoisted"):
      self.assertIn(part, text)

    @dsl.kernel(cores=1)
    def mm(a: bh.l1((8, 4, 16, 16), dtypes.bf16), b: bh.l1((8, 4, 16, 16), dtypes.bf16), *, k):
      acc = bh.zeros((64, 64))
      for i in bh.loop(k): acc.mvmul(a[i].unpack_b(), b[i].unpack_a())
      out = bh.dram.empty((4, 4, 16, 16), dtypes.bf16)
      out[...] = acc.pack(dtypes.bf16)
      return out

    self.assertIn("TRISC1: one MOP runs all 8 trips", mm.lower(k=8).summary())

  def test_source_registers_hold_one_token(self):
    @dsl.kernel(cores=1)
    def k(a: bh.l1((2, 16, 16), dtypes.bf16), *, mode):
      acc = bh.zeros((16, 16))
      b = a[0].unpack_b()
      if mode == "twice": a[1].unpack_b()  # while the first token is still waiting for its mvmul
      if mode == "across":
        for _ in bh.loop(2): acc.mvmul(b, a[1].unpack_a())
      elif mode != "unused": acc.mvmul(b, a[1].unpack_a())
      out = bh.dram.empty((16, 16))
      out[...] = acc.pack()
      return out

    self.assertTrue(k.lower(mode="ok").binary.image)
    for mode, message in (("twice", "holds one token"), ("unused", "nothing consumes"), ("across", "loop or branch")):
      with self.assertRaisesRegex(ValueError, rf"test_frontend\.py:\d+: .*{message}"): k.lower(mode=mode)

  @unittest.skipUnless(int(os.getenv("TT_TEST_DEVICE") or 0), "requires a locked device")
  def test_snapshot_and_mutable_dma_on_partial_column(self):
    @dsl.kernel(cores=4)
    def update(x, local):
      acc = bh.zeros((16, 16))
      old = acc.value
      for _ in bh.loop(3):
        acc += old + 1.
      bias = x.multicast(to=bh.core.col)
      (acc + bias.unpack_dst()).pack(to=local)
      out = bh.dram.empty((4, 16, 16))
      out[bh.core.id] = local
      return out

    x = np.arange(256, dtype=np.float32).reshape(16, 16)
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device), bh.l1_scope():
        local = bh.Buffer.l1(x.shape, device=device, cores=0b1111)
        result = update(bh.Buffer.from_numpy(x, layout=bh.TILED, device=device), local)
        np.testing.assert_array_equal(result.numpy(), np.broadcast_to(x + 3, result.shape))
