import os
import unittest
from unittest.mock import patch

import numpy as np

import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import dsl
from tests.kernels import activate, attention, two_products
from tinybh.autogen import tensix as tt
from tinybh.compiler.emit import check_words
from tinybh.tools.disasm import disassemble


@dsl.kernel(cores=4)
def add(x: bh.dram(("n", 16, 16), dtypes.bf16), y: bh.dram(("n", 16, 16), dtypes.bf16)):
  out = bh.dram.empty(x.shape, dtypes.f32)
  for i in bh.shard(x.shape[0]):
    b = x[i].read().unpack_b()
    a = y[i].read().unpack_a()
    out[i] = bh.elwadd(b, a).pack()
  return out


@dsl.kernel(cores=4)
def recurrence(x: bh.dram((4, 16, 16), dtypes.f32)):
  a, b = bh.var(x[bh.core.id].read().unpack_dst()), bh.zeros((16, 16))
  for _ in bh.loop(bh.core.id):
    old = a.value
    a += b
    b.set(old)
  out = bh.dram.empty((4, 16, 16), dtypes.f32)
  pick = bh.var(b)
  with bh.when(bh.core.id < 2): pick.set(a)
  out[bh.core.id] = pick.pack()
  return out


class TestCompiler(unittest.TestCase):
  def test_device_workers(self):
    from tinybh.runtime import cluster

    cards = [object.__new__(bh.Card) for _ in range(2)]
    with patch.dict(cluster._cards, enumerate(cards)):
      for i, (grid, count) in enumerate(((bh.P150, 138), (bh.P100A, 118))):
        cards[i].grid = grid
        dev = bh.device(i)
        dev.l1_allocs, dev._l1_limits, dev.workers = {}, None, tuple(range(count))
        self.assertEqual(len(dev.all), count)

        @dsl.kernel(cores=dev.all)
        def identity(x: bh.dram((1, 16, 16), dtypes.f32)):
          return x.multicast(to=bh.core.all)

        p = identity.lower()
        self.assertEqual((p.grid, p.binary.cores), (grid, count))
        self.assertEqual(p.ops[0].arg.peers.arg, count - 1)
        self.assertEqual(p.outputs[0].space, "L1")
        with patch.object(dev, "alloc_l1", return_value=bh.Mem(dev, 0, 1024, "l1")) as alloc:
          buf = bh.Buffer.l1(bh.Buffer((1, 16, 16), dtypes.f32), cores=dev.all)
          alloc.assert_called_once_with(1024, (1 << count) - 1)
          self.assertIs(buf.card, dev)

      x = bh.Buffer((1, 16, 16), mem=bh.Mem(cards[0], 0, 1024, "dram"))
      with self.assertRaisesRegex(ValueError, "share a device"):
        identity.lower(x)
      with self.assertRaisesRegex(ValueError, "grid"):
        identity.lower(grid=bh.P150)

  def test_buffer_results(self):
    @dsl.kernel(cores=1)
    def pair(x: bh.dram((3, 16, 16), dtypes.f32)):
      local, remote = bh.l1.empty(x.shape, dtypes.bf16), bh.dram.empty(x)
      for i in bh.loop(3):
        v = x[i].read().unpack_dst()
        v.pack(to=local[i])
        remote[i] = (v + 1).pack()
      return local, remote

    p = pair.lower()
    local, remote = p.outputs
    self.assertEqual((local.space, local.dtype, remote.space), ("L1", dtypes.bf16, "DRAM"))
    self.assertEqual(p.placement[local.id].output, local.id)
    self.assertEqual(p.placement[local.id].size, 3 * 512)
    self.assertEqual(sum(o.kind == "PACK" for o in p.ops), 2)
    self.assertEqual(sum(o.kind == "COPY" for o in p.ops), 2)

    @dsl.kernel(cores=1)
    def bad(x: bh.l1((1, 16, 16), dtypes.f32), *, mode):
      out = bh.l1.empty(x.shape)
      if mode == "alias":
        return out, x.unpack_dst().pack(to=out[0])
      if mode == "read":
        out.unpack_dst().pack(to=out)
      if mode == "shape":
        bh.zeros((2, 16, 16)).pack(to=out)
      return out

    for mode, msg in (("read", "unwritten"), ("shape", "mismatch"), ("empty", "unwritten"), ("alias", "once")):
      with self.subTest(mode=mode), self.assertRaisesRegex((TypeError, ValueError), msg):
        bad.lower(mode=mode)

  def test_products(self):
    p = two_products.lower()
    self.assertEqual([o.arg.release for o in p.ops if o.kind == "FPU"], [1, 3])
    self.assertEqual(len(p.binary.entries), 5)
    text = "\n".join(s["src"] for s in disassemble(p.binary.image))
    for name in ("MVMUL", "UNPACR", "PACR", "FW_STREAM"):
      self.assertIn(name, text)

  def test_nested_loops(self):
    calls = []

    @dsl.kernel(cores=1)
    def f():
      v = bh.zeros((1, 16, 16))
      for i in bh.loop(0):
        calls.append(i)
        for _ in bh.loop(5): v += v
      out = bh.dram.empty((1, 16, 16))
      out[0] = v.pack()
      return out

    p = f.lower(to="trace")
    self.assertEqual(len(calls), 1)
    # Each loop carries `v`: its END takes the value the body hands back and defines the value after the loop.
    shape = [(o.kind, len(o.src), len(o.dst)) for o in p.ops if o.kind in ("RANGE", "END")]
    self.assertEqual(shape, [("RANGE", 1, 1), ("RANGE", 1, 1), ("END", 1, 1), ("END", 1, 1)])
    p.lower()
    self.assertEqual(len(calls), 1)

  def test_shared_init(self):
    @dsl.kernel(cores=1)
    def shared(x: bh.dram((1, 16, 16), dtypes.f32)):
      v = x.read().unpack_dst()
      a, b = bh.var(v[0]), bh.var(v[0])
      for _ in bh.loop(2):
        a += a
        b.set(b)
      out = bh.dram.empty((2, 16, 16))
      out[0] = a.pack()
      out[1] = b.pack()
      return out

    p = shared.lower(to="place")
    a, b = next(o.dst for o in p.ops if o.kind == "RANGE")
    self.assertNotEqual(p.placement[a.id].at, p.placement[b.id].at)
    p.lower()

  def test_captured_zero(self):
    @dsl.kernel(cores=1)
    def captured(x: bh.dram((1, 16, 16), dtypes.bf16)):
      zero = bh.zeros((16, 16))
      out = bh.dram.empty((2, 16, 16))
      for i in bh.loop(2):
        tile = x[0].read()
        acc = bh.var(zero)
        for _ in bh.loop(1): acc.mvmul(tile.unpack_b(), tile.unpack_a())
        out[i] = acc.pack()
      return out

    p = captured.lower()
    self.assertNotIn("zeroacc", [o.arg.kind for o in p.ops if o.kind == "SFPU"])

  def test_invalid_update(self):
    @dsl.kernel(cores=1)
    def bad():
      acc = bh.zeros((1, 16, 16))
      for _ in bh.loop(3): acc.set(bh.zeros((2, 16, 16)))

    with self.assertRaisesRegex(TypeError, "must match shape"):
      bad.lower()

  def test_coverage(self):
    for n in (1, 3, 4, 11):
      add.compile(n=n)

    @dsl.kernel(cores=2)
    def dup(x: bh.dram((1, 16, 16), dtypes.f32)):
      out = bh.dram.empty(x)
      out[0] = x[0].read()
      return out

    with self.assertRaisesRegex(ValueError, "duplicate"):
      dup.compile()

  def test_dense_shard(self):
    self.assertEqual(len(add.lower(n=1_000_000, to="trace").ops), len(add.lower(n=4, to="trace").ops))

  def test_symbolic_compile(self):
    from tinybh.compiler.ir import Val

    @dsl.kernel(cores=1)
    def transpose(x: bh.dram(("n", "n", 16, 16), dtypes.f32)):
      out = bh.dram.empty(x)
      for i in bh.loop(x.shape[0]):
        for j in bh.loop(x.shape[1]):
          out[j, i] = x[i, j].read()
      return out

    with patch.object(Val, "evaluate", side_effect=AssertionError):
      small = transpose.lower(n=4)
      large = transpose.lower(n=1024)
    self.assertEqual(len(small.ops), len(large.ops))

  def test_stream_chain(self):
    @dsl.kernel(cores=1)
    def chain(x: bh.l1((1, 16, 16), dtypes.f32), steps):
      for _ in range(steps):
        x = (x.unpack_dst() + 1.).pack()
      return x

    for n in (1, 8, 32):
      p = chain.lower(steps=n, to="place")
      self.assertEqual(sum(o.kind == "SYNC" for o in p.ops), 3 * n - 1)

  def test_scalar_region_inputs(self):
    from tinybh.compiler.ir import BRISC, MATH, UNPACK

    @dsl.kernel(cores=1)
    def guarded(x: bh.dram((1, 16, 16), dtypes.i32), y: bh.l1((1, 16, 16), dtypes.f32)):
      flag = x.read()
      v = bh.var()
      with bh.when(flag.scalar()): v.set(y.unpack_dst() + 1.)
      with bh.otherwise(): v.set(y.unpack_dst())
      return v.pack()

    p = guarded.lower()
    before = p.ops[:next(i for i, o in enumerate(p.ops) if o.kind == "IF")]
    self.assertEqual({(o.arg.src, o.arg.dst) for o in before if o.kind == "SYNC"}, {(BRISC, UNPACK), (BRISC, MATH)})

  def test_splat_l1_dependency(self):
    from tinybh.compiler.ir import BRISC, MATH, Scalar, op_load_refs
    from tinybh.sim.graph import encode

    @dsl.kernel(cores=1)
    def load(x: bh.dram((1, 16), dtypes.i32)):
      return bh.splat(x.read().scalar(3, clamp=(0, 15)) + 1, shape=(2, 8, 16)).pack()

    trace = load.lower(to="trace")
    self.assertIsInstance(trace.ops[1].arg, Scalar)
    self.assertEqual(op_load_refs(trace.ops[1]), trace.ops[0].dst)
    p = trace.lower()
    self.assertEqual((p.outputs[0].dtype, p.outputs[0].shape), (dtypes.i32, (2, 8, 16)))
    self.assertEqual((p.ops[1].kind, p.ops[1].arg.src, p.ops[1].arg.dst), ("SYNC", BRISC, MATH))
    self.assertEqual(op_load_refs(p.ops[2]), p.ops[0].dst)
    self.assertFalse(p.precision().unknowns)
    nodes, _, _, edges, _, features = encode(p)
    self.assertTrue(np.isfinite(nodes).all())
    self.assertEqual(features[19], 1)  # L1 scalar present
    self.assertIn((2, 0, 0), map(tuple, edges))

  def test_splat_scope(self):
    @dsl.kernel(cores=1)
    def escaped():
      for i in bh.loop(3): pass
      return bh.splat(i).pack()
    with self.assertRaisesRegex(ValueError, "escapes its loop"): escaped.lower()

    @dsl.kernel(cores=1)
    def escaped_load(x: bh.dram((1, 16), dtypes.i32)):
      for _ in bh.loop(3): v = x.read().scalar()
      return bh.splat(v).pack()
    with self.assertRaisesRegex(ValueError, "escapes its region"): escaped_load.lower()

  def test_large_ring_credit(self):
    @dsl.kernel(cores=1)
    def deep(x: bh.dram((2051, 1, 16), dtypes.bf16)):
      out = bh.dram.empty(x)
      for i in bh.loop(2051):
        out[i] = x[i].read(depth=2050).unpack_dst().pack(dtypes.bf16)
      return out

    p = deep.lower()
    self.assertIn(2049, [o.arg.credits for o in p.ops if o.kind == "SYNC"])
    self.assertTrue(all(-2048 <= ins.imm < 2048 for s in p.assembly for ins in s if ins.op == "addi"))

  def test_relocation(self):
    from tinybh.compiler.lower import pack_plan
    from tinybh.compiler.ir import TX, MemRef, Row

    x = MemRef(0, "dst", (5,), dtypes.f32, rows=2)
    y = MemRef(1, "l1", (5,), dtypes.f32, rows=2, row_major=True)
    word = tt.SFPLOAD(lreg=3, format=tt.SfpuFormat.INT32_ALL, addr_mod=7, addr=63)
    load = TX(word, tt.SfpuMem.addr, Row(x, 2))
    for base in (16, 80, 0):
      self.assertEqual(load.bind(lambda _: base), word.replace(addr=base + 2))
    with self.assertRaisesRegex(ValueError, "does not fit"):
      load.bind(lambda _: -3)
    with self.assertRaisesRegex(TypeError, "repeated field"):
      tt.SFPLOAD(1, lreg=2)
    # Each row starts at face 1 and switches to face 4 after the partial group.
    body = pack_plan(x, y, False, start=1).body
    self.assertEqual([w.bind(lambda _: 16).value for w in body if isinstance(w, TX)], [1, 4, 1, 4])

  def test_direct_mad(self):
    from tinybh.compiler import sfpu as lr
    from tinybh.compiler.lower import _simple_map
    from tinybh.compiler.ir import TX, MemRef

    a, b, c = (lr.LParam(i) for i in range(3))
    src = [MemRef(i, "dst", (n,), dtypes.f32) for i, n in enumerate((2, 1, 2))]
    dst = MemRef(3, "dst", (2,), dtypes.f32)
    fp = tt.SfpuFormat.FP32
    for expr in (a + b, a * b, a * a, a * b + c, c + a * b, b * a + b):
      body, stride = _simple_map(expr, src, dst)
      self.assertEqual(stride, 4)
      actual = [w.bind(lambda x: 16 * x.id) if isinstance(w, TX) else w for w in body]
      generic = lr.compile_sfpu([expr], [0, 16, 32], [fp, tt.SfpuFormat.INT32_ALL, fp], [((48,), fp)])
      self.assertEqual(actual, lr.interleave2(generic))
    self.assertIsNone(_simple_map((a + b) * c, src, dst))

  def test_hazards(self):
    with self.assertRaisesRegex(ValueError, "PACR"):
      check_words([tt.PACR(flush=1)])
    with self.assertRaisesRegex(ValueError, "SFPNOP"):
      check_words([tt.SFPMAD(dest=1), tt.SFPSHFT2(src=1, dest=2, mode=3)])

  def test_guarded_ring(self):
    @dsl.kernel(cores=1)
    def guarded(x: bh.dram((4, 16, 16), dtypes.f32)):
      out = bh.dram.empty((2, 16, 16))
      for i in bh.loop(4):
        with bh.when(i % 2 == 0):
          out[i // 2] = x[i].read(depth=2).unpack_dst().pack()
      return out

    p = guarded.lower(to="place")
    read = next(o for o in p.ops if o.kind == "COPY")
    slot = p.placement[read.dst[0].id]
    self.assertEqual(slot.size, 2048)
    self.assertEqual(slot.index.arg, 0)

  def test_scope(self):
    @dsl.kernel(cores=1)
    def leak():
      for _ in bh.loop(4):
        v = bh.zeros((16, 16))
      v.pack()

    with self.assertRaisesRegex(ValueError, "escapes"):
      leak.lower()

  def test_mutable_dram_void_kernel(self):
    @dsl.kernel(cores=1)
    def inplace(x: bh.dram((1, 16, 16), dtypes.f32)):
      x[0] = x[0].read()

    p = inplace.lower()
    self.assertEqual(p.updates, ((0, 0),))
    self.assertEqual(len(p.outputs), 1)
    self.assertEqual(p.outputs[0].id, p.inputs[0].id)

  def test_bounds(self):
    @dsl.kernel(cores=1)
    def bad(x: bh.dram((1, 16, 16), dtypes.f32)):
      x[1].read()

    with self.assertRaisesRegex(IndexError, "axis 0"):
      bad.lower()

  def test_alias(self):

    # Bump-first L1 placement keeps bias, input ring, and output disjoint -> zero alias SYNCs!
    p = activate.lower(n=11, to="place")
    syncs = [o.arg for o in p.ops if o.kind == "SYNC"]
    self.assertFalse(any(s.reason == "alias" for s in syncs))
    self.assertTrue(any(s.credits == 1 for s in syncs))
    # Uneven shard(11) carries its range directly, so no runtime clamp is needed.
    self.assertNotIn("clamp", p.summary())
    maps = [o for o in p.ops if o.kind == "SFPU"]
    self.assertEqual(len(maps), 1)
    self.assertEqual(len(maps[0].arg.origins), 3)

    # Off-by-one shard access must still fail statically at trace time.
    @dsl.kernel(cores=4)
    def bad_shard(x: bh.dram((11, 16, 16), dtypes.f32)):
      out = bh.dram.empty(x)
      for i in bh.shard(11):
        out[i] = x[i + 1].read().unpack_dst().pack()
      return out

    with self.assertRaisesRegex(IndexError, "axis 0"):
      bad_shard.lower()

  def test_approximation(self):
    @dsl.kernel(cores=1)
    def fast(x: bh.dram((1, 16, 16), dtypes.f32)):
      out = bh.dram.empty(x)
      out[:] = x.read().unpack_dst().silu(fast=True).pack()
      return out

    p = fast.lower()
    plan = next(o.arg for o in p.ops if o.kind == "SFPU")
    self.assertEqual(plan.approx, ("silu_fast",))
    from tinybh.compiler.ir import TX

    self.assertTrue(any(isinstance(w, TX) and w.bind(lambda _: 0).op == tt.TensixOp.SFPLOADMACRO for w in plan.body))

  def test_dram_read_ports_flag(self):
    from tinybh.runtime.abi import PROG_READ_PORTS

    @dsl.kernel(cores=1)
    def read_only(x: bh.dram((4, 16, 16), dtypes.f32)):
      return x.read()[:1].unpack_dst().pack()

    @dsl.kernel(cores=1)
    def read_heavy(a: bh.dram((4, 16, 16), dtypes.f32), b: bh.dram((4, 16, 16), dtypes.f32)):
      out = bh.dram.empty(a)
      out[:] = (a.read().unpack_dst() + b.read().unpack_dst()).pack()
      return out

    @dsl.kernel(cores=1)
    def balanced(x: bh.dram((4, 16, 16), dtypes.f32)):
      out = bh.dram.empty(x)
      out[:] = x.read().unpack_dst().pack()
      return out

    # Non-multicast read-only and 2:1 read-heavy kernels get PROG_READ_PORTS; 1:1 keeps 2 write ports.
    self.assertTrue(read_only.lower().binary.flags & PROG_READ_PORTS)
    self.assertTrue(read_heavy.lower().binary.flags & PROG_READ_PORTS)
    self.assertFalse(balanced.lower().binary.flags & PROG_READ_PORTS)

  def test_expression(self):
    from tinybh.compiler.ir import alu, node, val

    x = node("special", (), "id", 0, 31)
    self.assertIs(alu("select", 0, x, 1), val(1))
    self.assertIs(alu("select", 1, x, 1), x)
    self.assertIs(x + 1, x + 1)
    self.assertEqual((x % 3).vmax, 2)
    self.assertNotIn("select", add.lower(n=12, to="trace").summary())

  def test_raw_kernel_ten_and_noc(self):
    from tinybh.autogen import cfg

    @bh.raw_kernel(cores=1)
    def manual_demo(s, iters=2):
      b, n, u, m, p = s
      b.read(arg=0, to=0x16000, nbytes=512)
      b.signal(0x50A0, 1)

      u.wait(0x50A0, 1)
      u.cfg(cfg.UNPACK[0].base_addr[0](0x16000 // 16 - 1))
      u.tx(tt.SETADCZW(counters=tt.Adc.UNPACK0, mask=15), tt.UNPACR(unpacker=0, per_ctx=1, set_dvalid=1, last=1))

      with m.loop(iters):
        m.tx(
          tt.ZEROACC(mode=1, fp32=1),
          tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.MATH),
          tt.SFPMAD(a=0, b=0, c=9, dest=0, mode=0),
          tt.SFPSHFT2(src=0, dest=1, mode=3),
        )
      m.tx(tt.SEMPOST(sems=1))

      p.tx(tt.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=1))
      p.signal(0x50A8, 1)

      n.wait(0x50A8, 1)
      n.write(src=0x16200, arg=1, nbytes=512)

    program = manual_demo.compile()
    self.assertEqual(program.name, "manual_demo")
    self.assertEqual(program.cores, 1)
    self.assertEqual(program.ctrl, 0xB0)
    tabs = {t["name"].split()[0]: t["src"] for t in disassemble(program.image)}
    self.assertIn("FW_STREAM", tabs["BRISC"])
    self.assertIn("FW_WAIT", tabs["NCRISC"])
    self.assertIn("UNPACR", tabs["TRISC0"])
    self.assertIn("SFPNOP", tabs["TRISC1"])
    self.assertIn("SEMGET", tabs["TRISC2"])
    stalls = [l.strip() for l in tabs["TRISC1"].splitlines() if "STALLWAIT" in l]
    self.assertFalse(any(a == b for a, b in zip(stalls, stalls[1:])))

    @bh.raw_kernel(cores=1)
    def bad_brisc_ten(s):
      s.brisc.tx(tt.NOP())

    @bh.raw_kernel(cores=1)
    def bad_math_read(s):
      s.math.read(arg=0, to=0x16000, nbytes=512)

    with self.assertRaisesRegex(ValueError, "only TRISCs"):
      bad_brisc_ten.compile()
    with self.assertRaisesRegex(ValueError, "only BRISC/NCRISC"):
      bad_math_read.compile()

  def test_new_dsl_features(self):
    # 1. Mutable Dst accumulators in nested loops/blocks + auto depth + element shapes + void DRAM mutation
    @dsl.kernel(cores=4)
    def swiglu_new(x: bh.dram((16, 1, 16), dtypes.bf16), w: bh.dram((8, 2, 16, 4, 16, 16), dtypes.bfp4), out: bh.dram((8, 4, 1, 16), dtypes.bf16)):
      x_l1 = x.multicast(root=(0, 0), to=bh.core.all)
      for j in bh.shard(8):
        gate = bh.zeros((1, 64), dtypes.f32)
        up = bh.zeros((1, 64), dtypes.f32)
        for span in bh.blocks(16, 8):
          wg = w[j, 0, span].read()
          wu = w[j, 1, span].read()
          for i in bh.loop(span.length):
            b = x_l1[span.start + i].unpack_b()
            gate.mvmul(b, wg[i].unpack_a(), fidelity=1)
            up.mvmul(b, wu[i].unpack_a(), fidelity=1)
        out[j] = (bh.silu(gate) * up).pack(dtypes.bf16)

    p = swiglu_new.lower()
    self.assertEqual(p.updates, ((0, 2),))
    self.assertGreater(len(p.binary.image), 0)
    self.assertIsNotNone(p.precision())
    # Auto depth should pick >1 for pipelined reads inside the blocks loop.
    copy_depths = [p.placement[o.dst[0].id].depth for o in p.ops if o.kind == "COPY" and o.scope and o.arg == "read"]
    self.assertTrue(copy_depths and all(d >= 2 for d in copy_depths))

    # 2. Bound refinement inside `with when(...)` eliminates redundant clamps, plus mutable L1.empty + pack(add=) + explicit round=False
    @dsl.kernel(cores=2)
    def embed_and_l1_acc(lo: bh.dram((16, 4, 1, 16), dtypes.bf16), hi: bh.dram((16, 4, 1, 16), dtypes.bf16),
                         h: bh.dram((4, 1, 16), dtypes.f32), tok: dtypes.i32[0:32]):
      scratch = bh.l1.empty((2, 1, 64), dtypes.bf16)
      with bh.when(tok < 16):
        raw = lo[tok].read()
        raw.unpack_dst().pack(to=scratch[0], add=False, round=False)
        h[:] = scratch[0].unpack_dst().pack(dtypes.f32)
      with bh.when(tok >= 16):
        raw = hi[tok - 16].read()
        raw.unpack_dst().pack(to=scratch[1], add=False, round=False)
        h[:] = scratch[1].unpack_dst().pack(dtypes.f32)

    p2 = embed_and_l1_acc.lower()
    self.assertNotIn("clamp", p2.summary())
    self.assertNotIn("round_bf16", p2.summary())
    self.assertGreater(len(p2.binary.image), 0)

    # 3. Mutable Dst accumulator mutated inside `with when(...)` merges cleanly via IF/ELSE/END
    @dsl.kernel(cores=2)
    def cond_acc(x: bh.dram((2, 1, 16), dtypes.f32), out: bh.dram((2, 1, 16), dtypes.f32)):
      acc = bh.zeros((1, 16), dtypes.f32)
      with bh.when(bh.core.id == 0):
        acc += x[0].read().unpack_dst()
      out[bh.core.id] = acc.pack(dtypes.f32)

    p3 = cond_acc.lower()
    self.assertGreater(len(p3.binary.image), 0)

  def test_lanes(self):

    @dsl.kernel(cores=1)
    def custom(x: bh.dram((1, 16, 16), dtypes.f32)):
      out = bh.dram.empty(x)
      out[:] = bh.where(bh.lane() < 4, x.read().unpack_dst(), 0.0).pack()
      return out

    p = custom.lower()
    self.assertIsNotNone(next(o.arg.repeat[2] for o in p.ops if o.kind == "SFPU"))

  def test_correctness_regressions(self):
    from tinybh.compiler.ir import node

    # 1. clamp on disjoint range [5, 9] -> [0, 3] must collapse to const 3, never inverted [5, 3].
    v = node("special", (), "id", 5, 9)
    c = v.clamp(0, 3)
    self.assertEqual((c.vmin, c.vmax), (3, 3))

    # 2. The middle iteration i == 1 is out of bounds under the guard.
    @dsl.kernel(cores=1)
    def bad_cond_loop(x: bh.dram((2, 16, 16), dtypes.f32)):
      out = bh.dram.empty((1, 16, 16))
      for i in bh.loop(3):
        with bh.when(i == 1):
          x[i + 1].read()  # i=1 -> x[2] is OOB!
      out[0] = x[0].read().unpack_dst().pack()
      return out

    with self.assertRaisesRegex(IndexError, "axis 0"):
      bad_cond_loop.lower()

    # 3. Dynamic runtime Param write into a fresh 2-tile output must NOT pass coverage.
    @dsl.kernel(cores=1)
    def bad_dyn_out(x: bh.dram((1, 16, 16), dtypes.f32), pos: dtypes.i32[0:2]):
      out = bh.dram.empty((2, 16, 16))
      out[pos] = x[0].read().unpack_dst().pack()
      return out

    with self.assertRaisesRegex(ValueError, "dynamic output write"):
      bad_dyn_out.lower()

  def test_param_and_core_coords(self):
    @dsl.kernel(cores=4)
    def indexed(x: bh.dram(("n", 16, 16), dtypes.f32), pos: dtypes.i32[0:"n"]):  # noqa: F821
      out = bh.dram.empty((4, 16, 16))
      out[bh.core.id] = x[pos].read().unpack_dst().pack()
      return out

    p1 = indexed.lower(n=16)
    p2 = indexed.lower(n=16, pos=bh.Param("pos", "i"))
    p3 = indexed.lower(n=16, pos=7)
    self.assertEqual(p1.binary.image, p2.binary.image)
    self.assertEqual(p1.binary.image, p3.binary.image)
    self.assertEqual(p1.params, (("pos", 0, 15),))
    # Bounded Param needs zero device-side clamp!
    self.assertNotIn("clamp", p1.summary())
    brisc_src = disassemble(p1.binary.image)[1]["src"]
    self.assertIn("16(s0)", brisc_src)  # 2 buffers (16 B) -> pos at +16(s0)

    # Also verify core.x / core.y load directly from firmware CORE_X / CORE_Y.
    @dsl.kernel(cores=4)
    def coords(x: bh.dram((24, 16, 16), dtypes.f32)):
      out = bh.dram.empty((4, 16, 16))
      out[bh.core.id] = x[bh.core.x + bh.core.y].read().unpack_dst().pack()
      return out

    c_src = disassemble(coords.lower().binary.image)[1]["src"]
    self.assertIn("CORE_X", c_src)
    self.assertIn("CORE_Y", c_src)

    # Verify host-side Param bounds check in _Stream.patch().
    from tinybh.runtime.graph import _Stream

    class DummyCard:
      workers = [(1, 2)]
      timeline = type("M", (), {"addr": 0})()

    st = _Stream(DummyCard())
    st.mv = memoryview(bytearray(64))
    st.patches.append((32, "pos", "i", 0, (0, 15)))
    st.patch(1, {"pos": 15})
    with self.assertRaisesRegex(ValueError, "outside"):
      st.patch(1, {"pos": 16})
    with self.assertRaisesRegex(ValueError, "outside"):
      st.patch(1, {"pos": -1})

  def test_async_dma_and_hoisted_replay(self):
    p = activate.lower(n=11)
    tabs = {t["name"].split()[0]: t["src"] for t in disassemble(p.binary.image)}
    # TRISC1 hoists REPLAY recording before the loop and emits MOP inside the loop.
    trisc1 = tabs["TRISC1"]
    loop_body = trisc1.split("                      L_")[1]
    self.assertIn("tt.MOP", loop_body)
    self.assertNotIn("record=1", loop_body)
    # BRISC issues async FW_STREAM inside the loop without blocking FW_WAIT(0) (drain is after loop exit).
    brisc_loop = tabs["BRISC"].split("                      L_")[1].split("# loop while")[0]
    self.assertIn("call FW_STREAM", brisc_loop)
    self.assertIn("# wait cb_ctrl", brisc_loop)
    self.assertNotIn("# drain NoC", brisc_loop)
    # Multi-SFPU kernel safely re-records replay buffer without exhausting slots.
    p_soft = attention.lower(n=8)
    self.assertGreaterEqual(disassemble(p_soft.binary.image)[4]["src"].count("tt.MOP"), 2)


@unittest.skipUnless(os.getenv("TT_TEST_DEVICE"), "requires a locked device")
class TestSilicon(unittest.TestCase):
  def test_face_coordinates(self):
    @dsl.kernel(cores=1)
    def coords(faces, rows):
      z = bh.zeros((faces, rows, 16), dtypes.i32)
      return (z + bh.lane_row()).pack(), (z + bh.lane_col()).pack()

    # The column-only pass repeats both parities across four-row groups and faces.
    self.assertIn("tt.REPLAY", disassemble(coords.compile(2, 16).image)[4]["src"])
    for faces in (1, 2):
      for rows in (1, 2, 4, 8, 16):
        with self.subTest(faces=faces, rows=rows):
          row, col = coords(faces, rows)
          shape = (faces, rows, 16)
          np.testing.assert_array_equal(row.numpy(worker=0, raw=True), np.broadcast_to(np.arange(rows)[:, None], shape))
          np.testing.assert_array_equal(col.numpy(worker=0, raw=True), np.broadcast_to(np.arange(16), shape))

  def test_splat(self):
    @dsl.kernel(cores=1)
    def constant():
      return bh.splat(-123456, (2, 16, 16)).pack()

    @dsl.kernel(cores=1)
    def narrow(v: dtypes.i32[0:65536]):
      return bh.splat(v).pack()

    @dsl.kernel(cores=1)
    def signed(v: dtypes.i32):
      return bh.splat(v).pack()

    @dsl.kernel(cores=1)
    def looped(v: dtypes.i32[0:65536]):
      out = bh.dram.empty((4, 1, 16), dtypes.i32)
      for i in bh.loop(4): out[i] = bh.splat(i + v).pack()
      return out

    np.testing.assert_array_equal(constant().numpy(worker=0, raw=True), -123456)
    for v in (0, 32768, 65535):
      with self.subTest(narrow=v): np.testing.assert_array_equal(narrow(v).numpy(worker=0, raw=True), v)
    for v in (-2**31, -0x1234567, -1, 0, 65536, 2**31 - 1):
      with self.subTest(signed=v): np.testing.assert_array_equal(signed(v).numpy(worker=0, raw=True), v)
    np.testing.assert_array_equal(looped(65534).numpy(raw=True), np.broadcast_to(np.arange(65534, 65538)[:, None, None], (4, 1, 16)))

  def test_lane_masks(self):
    @dsl.kernel(cores=1)
    def triangle(x: bh.dram((2, 16, 16))):
      return bh.where(bh.lane_row() >= bh.lane_col(), x.read().unpack_dst(), -1e30).pack()

    @dsl.kernel(cores=1)
    def mask(x: bh.dram((1, 16)), rem: dtypes.i32[0:17]):
      return bh.where(bh.lane_col() < bh.splat(rem), x.read().unpack_dst(), 0.).pack()

    data = np.arange(1, 513, dtype=np.float32).reshape(2, 16, 16)
    got = triangle(bh.Buffer.from_numpy(data, layout=bh.TILED)).numpy(worker=0, raw=True)
    np.testing.assert_array_equal(got, np.where(np.tri(16, dtype=bool), data, -1e30))
    row = data[0, :1]
    x = bh.Buffer.from_numpy(row, layout=bh.TILED)
    for rem in (0, 1, 7, 15, 16):
      with self.subTest(rem=rem):
        np.testing.assert_array_equal(mask(x, rem).numpy(worker=0, raw=True), np.where(np.arange(16) < rem, row, 0.))

  def test_multicast(self):
    @dsl.kernel(cores=20)
    def read(x):
      group = bh.rect(0, bh.core.y, 2, 1, root=(1, bh.core.y))
      bias = x[0, 0, :2].multicast(to=bh.core.all)
      out = bh.dram.empty((20, 5, 2, 16, 16))
      for i in bh.loop(5):
        a = x[bh.core.y, :, i].multicast(depth=3, to=group)
        out[bh.core.id, i] = (a.unpack_dst() + bias.unpack_dst()).pack()
      return out

    data = np.arange(10*2*5*256, dtype=np.float32).reshape(10, 2, 5, 16, 16)
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device):
        result = read(bh.Buffer.from_numpy(data, layout=bh.TILED, device=device))
        np.testing.assert_array_equal(result.numpy(raw=True), np.tile(data.swapaxes(1, 2) + data[0, 0, :2], (2, 1, 1, 1, 1)))

  def test_gdn(self):
    from examples.gdn import check

    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device):
        check(device)

  def test_add(self):
    for n in (3, 11):
      a, b = np.random.default_rng(1).integers(-8, 8, (2, n, 16, 16)).astype(np.float32)
      args = [bh.Buffer.from_numpy(x, shape=bh.Buffer((n, 16, 16), dtypes.bf16)) for x in (a, b)]
      np.testing.assert_array_equal(add(*args).numpy(raw=True), a + b)

  def test_products(self):
    x = np.arange(128, dtype=np.float32).reshape(8, 1, 16) % 5 - 2
    w = np.random.default_rng(2).integers(-4, 5, (2, 8, 4, 16, 16)).astype(np.float32)

    (local,) = bh.Buffer.shard_l1(bh.Buffer.from_numpy(x, dtypes.bf16, layout=bh.TILED), [0], lambda rank, x, y: () if x == y == 0 else None)
    weights = bh.Buffer.from_numpy(w, dtypes.bf16, layout=bh.TILED)
    result = two_products(local, weights).numpy(raw=True)
    np.testing.assert_array_equal(result, np.einsum("kri,pkcij->pcrj", x, w))

  def test_jit(self):
    step = bh.jit(lambda x, y: add(x, y))
    for i in (1, 7):
      a = np.full((3, 16, 16), i, dtype=np.float32)
      b = np.full_like(a, 2 * i)
      args = [bh.Buffer.from_numpy(x, shape=bh.Buffer((3, 16, 16), dtypes.bf16)) for x in (a, b)]
      np.testing.assert_array_equal(step(*args).numpy(raw=True), a + b)
    self.assertEqual(len(step.cache), 1)

  def test_recurrence(self):
    x = np.arange(1024, dtype=np.float32).reshape(4, 16, 16)
    out = recurrence(bh.Buffer.from_numpy(x, shape=bh.Buffer((4, 16, 16), dtypes.f32)))
    np.testing.assert_array_equal(out.numpy(raw=True), x * np.array([1, 1, 1, 2])[:, None, None])

  def test_activate(self):
    a = np.random.default_rng(2).integers(-8, 8, (11, 16, 16)).astype(np.float32)
    b = np.random.default_rng(3).normal(size=(1, 16, 16)).astype(np.float32)
    x = bh.Buffer.from_numpy(a, shape=bh.Buffer((11, 16, 16), dtypes.bf16))
    bias = bh.Buffer.from_numpy(b, shape=bh.Buffer((1, 16, 16), dtypes.f32))
    got = activate(x, bias).numpy(raw=True)
    np.testing.assert_allclose(
      (got.astype(np.uint32) << 16).view(np.float32), (a + b) / (1 + np.exp(-a - b)), rtol=0.005, atol=1e-6
    )

  def test_sum_exp(self):
    @dsl.kernel(cores=1)
    def sum_exp(x):
      value = x.read().unpack_dst().exp().sum().pack()
      result = bh.dram.empty(value)
      result[...] = value
      return result

    for n in (100, 101, 112):
      x = np.linspace(-2, 2, n, dtype=np.float32).reshape(1, n)
      got = sum_exp(bh.Buffer.from_numpy(x, tilize=True)).numpy()
      np.testing.assert_allclose(got, np.exp(x).sum(), rtol=2e-5)

  def test_row_stats(self):
    @dsl.kernel(cores=1)
    def stats(x):
      v = x.read().unpack_dst()
      peak = v.max(over=bh.cols)
      weights = bh.exp2(v - peak)
      out = bh.dram.empty(x)
      out[:] = weights.sum(over=bh.cols).pack()
      return out

    data = np.random.default_rng(77).normal(size=(2, 16, 16)).astype(np.float32)
    buf = bh.Buffer.from_numpy(data, shape=bh.Buffer((2, 16, 16), dtypes.f32))
    out = stats(buf)
    ref = np.exp2(data - data.max(-1, keepdims=True)).sum(-1, keepdims=True)
    np.testing.assert_allclose(out.numpy(raw=True), np.broadcast_to(ref, data.shape), rtol=3e-6)

  def test_matmul(self):
    @dsl.kernel(cores=1)
    def matmul(x: bh.dram((4, "k", 16, 16), dtypes.bf16), w: bh.dram(("k", 4, 16, 16), dtypes.bf16)):
      left, weights = x.read(), w.read()
      acc = bh.zeros((4, 4, 16, 16))
      for k in bh.loop(x.shape[1]): acc.mvmul(left[:, k].unpack_b(), weights[k].unpack_a())
      result = bh.dram.empty(acc)
      result[...] = acc.pack()
      return result

    rng = np.random.default_rng(13)
    for k in (16, 48, 128):
      x, w = (rng.integers(-4, 5, shape).astype(np.float32) for shape in ((64, k), (k, 64)))
      got = matmul(*(bh.Buffer.from_numpy(a, dtypes.bf16, tilize=True).view(a.shape[0] // 16, a.shape[1] // 16, 16, 16) for a in (x, w)))
      np.testing.assert_array_equal(got.view(64, 64).numpy(), x @ w)

  def test_attention(self):
    rng = np.random.default_rng(73)
    q, kt, v = [rng.integers(-4, 5, (n, 16, 16)).astype(np.float32) / 4 for n in (1, 5, 5)]
    args = [bh.Buffer.from_numpy(x, shape=bh.Buffer((len(x), 16, 16), dtypes.bf16)) for x in (q, kt, v)]
    init = bh.Buffer.from_numpy(np.full_like(q, -1e5), shape=bh.Buffer((1, 16, 16), dtypes.f32))
    got = attention(*args, init).numpy(raw=True)
    scores = q @ kt
    probs = np.exp2(scores - scores.max((0, 2), keepdims=True))
    want = (probs @ v).sum(0) / probs.sum((0, 2))[:, None]
    np.testing.assert_allclose(got, want, atol=6e-4)

  def test_math(self):
    from tinybh.compiler.dsl import MATH_APPROX

    @dsl.kernel(cores=1)
    def unary(x, *, name, fast):
      v = x.read().unpack_dst()
      out = bh.dram.empty(x)
      out[:] = (getattr(v, name)(fast=True) if fast else getattr(v, name)()).pack()
      return out

    x = np.linspace(0.125, 3, 256, dtype=np.float32).reshape(1, 16, 16)
    buf = bh.Buffer.from_numpy(x, shape=bh.Buffer((1, 16, 16), dtypes.f32))
    def sig(x): return 1 / (1 + np.exp(-x))
    for name, ref in {
      "exp": np.exp,
      "exp2": np.exp2,
      "log2": np.log2,
      "recip": np.reciprocal,
      "sqrt": np.sqrt,
      "rsqrt": lambda x: 1 / np.sqrt(x),
      "sigmoid": sig,
      "silu": lambda x: x * sig(x),
      "tanh": np.tanh,
      "gelu": lambda x: x * sig(1.59576912 * x * (1 + 0.044715 * x * x)),
    }.items():
      for fast in (False, True):
        if fast and name not in MATH_APPROX:
          continue
        with self.subTest(name=name, fast=fast):
          got = unary(buf, name=name, fast=fast).numpy(raw=True)
          np.testing.assert_allclose(got, ref(x), rtol=0.06 if fast else 1e-5, atol=0.02 if fast else 1e-6)

  def test_guarded_read(self):
    @dsl.kernel(cores=1)
    def blocks(x: bh.dram((8, 16, 16), dtypes.f32)):
      out = bh.dram.empty((4, 16, 16))
      for i in bh.loop(8):
        with bh.when(i % 2 == 0):
          v = x[i].read(depth=2).unpack_dst()
          out[i // 2] = v.silu(fast=True).pack()
      return out

    x = np.random.default_rng(3).normal(size=(8, 16, 16)).astype(np.float32)
    got = blocks(bh.Buffer.from_numpy(x, shape=bh.Buffer((8, 16, 16), dtypes.f32))).numpy(raw=True)
    np.testing.assert_allclose(got, x[::2] / (1 + np.exp(-x[::2])), atol=0.02, rtol=0.03)

  def test_swap(self):
    @dsl.kernel(cores=1)
    def swap(x: bh.dram((2, 16, 16), dtypes.f32)):
      a, b = (x[i].read().unpack_dst() for i in range(2))
      u, v = bh.var(a), bh.var(b)
      for _ in bh.loop(3):
        old = u.value
        u.set(v)
        v.set(old)
      out = bh.dram.empty((4, 16, 16))
      for i, value in enumerate((u, v, a, b)): out[i] = value.pack()
      return out

    x = np.arange(512, dtype=np.float32).reshape(2, 16, 16)
    got = swap(bh.Buffer.from_numpy(x, shape=bh.Buffer((2, 16, 16), dtypes.f32))).numpy(raw=True)
    np.testing.assert_array_equal(got, x[[1, 0, 0, 1]])

  def test_collectives_bcast_send_gather(self):
    rng = np.random.default_rng(101)

    @dsl.kernel(cores=16)
    def k_bcast_live(X: bh.dram(("N", "M", 16, 16), dtypes.f32)):
      Y = bh.dram.empty(X)
      x = X[bh.core.id].read()
      b = x.multicast()
      Y[bh.core.id] = (x.unpack_dst() + b.unpack_dst()).pack()
      return Y

    x1 = rng.standard_normal((256, 16)).astype(np.float32)
    y1 = k_bcast_live(bh.Buffer.from_numpy(x1, dtypes.f32, tilize=True).view(16, 1, 16, 16)).view(x1.shape).numpy()
    e1 = (x1.reshape(16, 16, 16) + x1[:16].reshape(1, 16, 16)).reshape(256, 16)
    np.testing.assert_array_equal(y1, e1)

    @dsl.kernel(cores=20)
    def k_send_swap(X: bh.dram(("N", "M", 16, 16), dtypes.f32)):
      Y = bh.dram.empty(X)
      x = X[bh.core.id].read()
      p = x.send(to=((bh.core.x + 1) % 2, bh.core.y))
      Y[bh.core.id] = (x.unpack_dst() - p.unpack_dst()).pack()
      return Y

    x2 = rng.standard_normal((320, 16)).astype(np.float32)
    y2 = k_send_swap(bh.Buffer.from_numpy(x2, dtypes.f32, tilize=True).view(20, 1, 16, 16)).view(x2.shape).numpy()
    x2r = x2.reshape(2, 10, 16, 16)
    e2 = (x2r - np.concatenate([x2r[1:2], x2r[0:1]], axis=0)).reshape(320, 16)
    np.testing.assert_array_equal(y2, e2)

    @dsl.kernel(cores=80)
    def k_gather_ksplit(X: bh.dram(("M", "K", 16, 16), dtypes.bf16), W: bh.dram(("K", "N", 16, 16), dtypes.bf16)):
      Y = bh.dram.empty((1, 10, 16, 16), dtypes.f32)
      a, b = X[0, bh.core.x].read(), W[bh.core.x, bh.core.y].read()
      part = bh.zeros((16, 16), dtypes.f32).mvmul(a.unpack_b(), b.unpack_a()).pack()
      g = part.gather(root=(0, bh.core.y), at=bh.core.x, count=8)
      with bh.when(bh.core.x == 0):
        tot = bh.zeros((16, 16), dtypes.f32)
        for k in bh.loop(8): tot += g[k].unpack_dst()
        Y[0, bh.core.y] = tot.pack()
      return Y

    xa = rng.standard_normal((16, 128)).astype(np.float32)
    wb = rng.standard_normal((128, 160)).astype(np.float32)
    ba, bb = bh.Buffer.from_numpy(xa, dtypes.bf16, tilize=True), bh.Buffer.from_numpy(wb, dtypes.bf16, tilize=True)
    y3 = k_gather_ksplit(ba.view(1, 8, 16, 16), bb.view(8, 10, 16, 16)).view(16, 160).numpy()
    def bf16_f32(u): return (u.astype(np.uint32) << 16).view(np.float32)
    e3 = bf16_f32(ba.numpy()) @ bf16_f32(bb.numpy())
    self.assertLess(float(np.linalg.norm(y3 - e3) / np.linalg.norm(e3)), 1e-3)

  def test_collectives_looped(self):
    @dsl.kernel(cores=10)
    def k_loop(X: bh.dram(("T", "C", 16, 16), dtypes.f32)):
      Y = bh.dram.empty(X)
      for t in bh.loop(4):
        x = X[t, bh.core.id].read()
        p = x.send(to=(0, (bh.core.y + 1) % 10), source=(0, (bh.core.y + 9) % 10))
        g = p.gather(root=(0, 0), at=bh.core.y, count=10)
        tot = bh.zeros((16, 16), dtypes.f32)
        for k in bh.loop(10): tot += g[k].unpack_dst()
        b = tot.pack().multicast()
        Y[t, bh.core.id] = (p.unpack_dst() + b.unpack_dst()).pack()
      return Y

    x = np.random.default_rng(102).standard_normal((64, 160)).astype(np.float32)
    got = k_loop(bh.Buffer.from_numpy(x, dtypes.f32, tilize=True).view(4, 10, 16, 16)).view(x.shape).numpy()
    xt = x.reshape(4, 16, 10, 16).transpose(0, 2, 1, 3)
    p = np.roll(xt, 1, axis=1)
    want = (p + p.sum(axis=1, keepdims=True)).transpose(0, 2, 1, 3).reshape(64, 160)
    np.testing.assert_array_equal(got, want)

  def test_i32_pack_unpack_scalar(self):
    @dsl.kernel(cores=1)
    def k_i32_add(x: bh.dram((1, 1, 16), dtypes.i32)):
      out = bh.dram.empty((1, 1, 16), dtypes.i32)
      out[0] = (x.read().unpack_dst() + 7).pack(dtypes.i32)
      return out

    vals = np.array([-100000, -42, -7, -1, 0, 1, 7, 127, 99999, -99999, 123456, -123456, 3, -3, 15, -15], dtype=np.int32).reshape(1, 16)
    got = k_i32_add(bh.Buffer.from_numpy(vals, dtypes.i32, shape=bh.Buffer((1, 1, 16), dtypes.i32))).numpy(raw=True).reshape(1, 16)
    np.testing.assert_array_equal(got, vals + 7)

    @dsl.kernel(cores=1)
    def k_lookup(x: bh.dram((1, 1, 16), dtypes.f32), table: bh.dram((8, 1, 16), dtypes.f32)):
      out = bh.dram.empty((1, 1, 16), dtypes.f32)
      idx = x.read().unpack_dst().pack(dtypes.i32).scalar(0, clamp=(0, 7))
      out[0] = table[idx].read()
      return out

    tab = np.arange(8 * 16, dtype=np.float32).reshape(8, 1, 16)
    table = bh.Buffer.from_numpy(tab, dtypes.f32, shape=bh.Buffer((8, 1, 16), dtypes.f32))
    for idx_f in (0.0, 3.7, 7.0, -2.0, 99.0):
      xf = np.full((1, 16), idx_f, dtype=np.float32)
      got2 = k_lookup(bh.Buffer.from_numpy(xf, dtypes.f32, shape=bh.Buffer((1, 1, 16), dtypes.f32)), table).numpy(raw=True)
      np.testing.assert_array_equal(got2.reshape(1, 16), tab[min(max(int(idx_f), 0), 7)])

  def test_pacr_odd_bf16_row_no_l1_spill(self):
    # Regression test: Blackhole PACR(f32->bf16) writes 64-byte L1 beats; an odd BF16 row count must not clobber adjacent L1 slots.
    for nf in (1, 3):
      @dsl.kernel(cores=1)
      def k_spill(a: bh.dram((nf, 1, 16), dtypes.f32), sentinel: bh.dram((2, 16, 16), dtypes.bf16)):
        out_a = bh.dram.empty((nf, 1, 16), dtypes.bf16)
        out_s = bh.dram.empty((2, 16, 16), dtypes.bf16)
        a_l1 = a.read().unpack_dst().pack(dtypes.bf16)
        s_l1 = sentinel.read()
        out_a[:] = a_l1
        out_s[:] = s_l1
        return out_a, out_s

      ba = bh.Buffer.from_numpy(np.ones((nf, 1, 16), np.float32) * 3.0, dtypes.f32, shape=bh.Buffer((nf, 1, 16), dtypes.f32))
      bs = bh.Buffer.from_numpy(np.ones((2, 16, 16), np.float32) * 7.0, dtypes.bf16, shape=bh.Buffer((2, 16, 16), dtypes.bf16))
      _, os = k_spill(ba, bs)
      got = (os.numpy(raw=True).astype(np.uint32) << 16).view(np.float32)
      np.testing.assert_array_equal(got, np.full((2, 16, 16), 7.0, np.float32))
