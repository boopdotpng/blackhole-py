import os
import unittest
from unittest.mock import patch

import numpy as np

import tinybh as bh
from tests.kernels import activate, attention, two_products
from tinybh.autogen import tensix as tt
from tinybh.compiler.hazard import check_words
from tinybh.tools.disasm import disassemble


@bh.kernel(cores=4)
def add(x: bh.Tile[bh.bf16, "n"], y: bh.Tile[bh.bf16, "n"]):  # noqa: F821
  out = bh.dram.alloc(x.shape, bh.f32)
  for i in bh.shard(x.tiles[0]):
    b = bh.unpack.b(bh.noc.read(x[i]))
    a = bh.unpack.a(bh.noc.read(y[i]))
    out[i] = bh.fpu.add(b, a)
  return out


@bh.kernel(cores=4)
def recurrence(x: bh.Tile[bh.f32, 4]):
  v = bh.load(x[bh.core.id])
  a, b = bh.fold(bh.core.id, (v, bh.dst.zeros(())), lambda _, a, b: (a + b, a))
  out = bh.dram.alloc((4,), bh.f32)
  out[bh.core.id] = bh.cond(bh.core.id < 2, lambda: a, lambda: b)
  return out


class TestCompiler(unittest.TestCase):
  def test_device_workers(self):
    from tinybh.runtime import cluster

    cards = [object.__new__(bh.Card) for _ in range(2)]
    with patch.dict(cluster._cards, enumerate(cards)):
      for i, (grid, count) in enumerate(((bh.P150, 138), (bh.P100A, 118))):
        cards[i].grid = grid
        dev = bh.device(i)
        self.assertEqual(len(dev.all), count)

        @bh.kernel(cores=dev.all)
        def identity(x: bh.Tile[bh.f32]):
          return bh.noc.read(x, multicast=bh.all_cores())

        p = identity.lower()
        self.assertEqual((p.grid, p.binary.cores), (grid, count))
        self.assertEqual(p.ops[0].arg.peers.arg, count - 1)
        self.assertEqual(p.outputs[0].space, "L1")
        dev.l1_allocs = {}
        with patch.object(dev, "alloc_l1", return_value=bh.Mem(dev, 0, 1024, "l1")) as alloc:
          buf = bh.Buffer.l1(bh.Tile[bh.f32], cores=dev.all)
          alloc.assert_called_once_with(1024, (1 << count) - 1)
          self.assertIs(buf.card, dev)

      x = bh.Buffer(1, mem=bh.Mem(cards[0], 0, 1024, "dram"))
      with self.assertRaisesRegex(ValueError, "share a device"):
        identity.lower(x)
      with self.assertRaisesRegex(ValueError, "grid"):
        identity.lower(grid=bh.P150)

  def test_buffer_results(self):
    @bh.kernel(cores=1)
    def pair(x: bh.Tile[bh.f32, 3]):
      local, remote = bh.L1.alloc(x, bh.bf16), bh.dram.alloc(x)
      for i in bh.loop(3):
        v = bh.load(x[i])
        local[i] = v
        remote[i] = v + 1
      return local, remote

    p = pair.lower()
    local, remote = p.outputs
    self.assertEqual((local.space, local.dtype, remote.space), ("L1", bh.bf16, "DRAM"))
    self.assertEqual(p.placement[local.id].output, local.id)
    self.assertEqual(p.placement[local.id].size, 3 * 512)
    self.assertEqual(sum(o.kind == "PACK" for o in p.ops), 2)
    self.assertEqual(sum(o.kind == "COPY" for o in p.ops), 2)

    @bh.kernel(cores=1)
    def bad(x: bh.L1[bh.Tile[bh.f32]], *, mode):
      out = bh.L1.alloc(x)
      if mode == "alias":
        return out, bh.pack(bh.load(x), to=out[0])
      if mode == "read":
        out[...] = bh.load(out)
      if mode == "shape":
        out[...] = bh.dst.zeros(2)
      return out

    for mode, msg in (("read", "write-only"), ("shape", "mismatch"), ("empty", "unwritten"), ("alias", "once")):
      with self.subTest(mode=mode), self.assertRaisesRegex((TypeError, ValueError), msg):
        bad.lower(mode=mode)

  def test_products(self):
    p = two_products.lower()
    self.assertEqual([o.arg.release for o in p.ops if o.kind == "FPU"], [1, 3])
    self.assertEqual(len(p.binary.entries), 5)
    text = "\n".join(s["src"] for s in disassemble(p.binary.image))
    for name in ("MVMUL", "UNPACR", "PACR", "FW_STREAM"):
      self.assertIn(name, text)

  def test_fold(self):
    calls = []

    @bh.kernel(cores=1)
    def f():
      def step(i, x):
        calls.append(i)
        return bh.fold(5, x, lambda j, y: y + y)

      v = bh.fold(0, bh.dst.zeros((1,)), step)
      out = bh.dram.alloc((1,))
      out[0] = v
      return out

    p = f.lower(to="trace")
    self.assertEqual(len(calls), 1)
    self.assertEqual(
      [o.kind for o in p.ops if o.kind in ("RANGE", "YIELD", "END")], ["RANGE", "RANGE", "YIELD", "END", "YIELD", "END"]
    )
    p.lower()
    self.assertEqual(len(calls), 1)

  def test_shared_init(self):
    @bh.kernel(cores=1)
    def shared(x: bh.Tile[bh.f32, 1]):
      v = bh.load(x)
      a, b = bh.fold(2, (v[0], v[0]), lambda _, a, b: (a + a, b))
      out = bh.dram.alloc((2,))
      out[0] = a
      out[1] = b
      return out

    p = shared.lower(to="place")
    a, b = next(o.dst for o in p.ops if o.kind == "RANGE")
    self.assertNotEqual(p.placement[a.id].at, p.placement[b.id].at)
    p.lower()

  def test_captured_zero(self):
    @bh.kernel(cores=1)
    def captured(x: bh.Tile[bh.bf16, 1]):
      v = bh.dst.zeros(())
      out = bh.dram.alloc((2,))
      for i in bh.loop(2):
        tile = bh.noc.read(x[0])
        out[i] = bh.fold(1, v, lambda _, a, tile=tile: bh.fpu.mvmul(a, bh.unpack.b(tile), bh.unpack.a(tile)))
      return out

    p = captured.lower()
    self.assertNotIn("zeroacc", [o.arg.kind for o in p.ops if o.kind == "MAP"])

  def test_invalid_fold(self):
    @bh.kernel(cores=1)
    def bad():
      bh.fold(3, bh.dst.zeros((1,)), lambda i, x: bh.dst.zeros((2,)))

    with self.assertRaisesRegex(TypeError, "YIELD"):
      bad.lower()

  def test_coverage(self):
    for n in (1, 3, 4, 11):
      add.compile(n=n)

    @bh.kernel(cores=2)
    def dup(x: bh.Tile[bh.f32, 1]):
      out = bh.dram.alloc(x)
      out[0] = bh.noc.read(x[0])
      return out

    with self.assertRaisesRegex(ValueError, "duplicate"):
      dup.compile()

  def test_dense_shard(self):
    self.assertEqual(len(add.lower(n=1_000_000, to="trace").ops), len(add.lower(n=4, to="trace").ops))

  def test_symbolic_compile(self):
    from tinybh.compiler.uop import Val

    @bh.kernel(cores=1)
    def transpose(x: bh.Tile[bh.f32, "n", "n"]):  # noqa: F821
      out = bh.dram.alloc(x)
      for i in bh.loop(x.tiles[0]):
        for j in bh.loop(x.tiles[1]):
          out[j, i] = bh.noc.read(x[i, j])
      return out

    with patch.object(Val, "evaluate", side_effect=AssertionError):
      small = transpose.lower(n=4)
      large = transpose.lower(n=1024)
    self.assertEqual(len(small.ops), len(large.ops))

  def test_stream_chain(self):
    @bh.kernel(cores=1)
    def chain(x: bh.L1[bh.Tile[bh.f32]], steps):
      for _ in range(steps):
        x = bh.pack(bh.unpack.dst(x) + 1.)
      return x

    for n in (1, 8, 32):
      p = chain.lower(steps=n, to="place")
      self.assertEqual(sum(o.kind == "SYNC" for o in p.ops), 3 * n - 1)

  def test_scalar_region_inputs(self):
    from tinybh.compiler.uop import BRISC, MATH, UNPACK

    @bh.kernel(cores=1)
    def guarded(x: bh.Tile[bh.i32], y: bh.L1[bh.Tile[bh.f32]]):
      flag = bh.noc.read(x)
      return bh.pack(bh.cond(bh.scalar(flag), lambda: bh.unpack.dst(y) + 1., lambda: bh.unpack.dst(y)))

    p = guarded.lower()
    before = p.ops[:next(i for i, o in enumerate(p.ops) if o.kind == "IF")]
    self.assertEqual({(o.arg.src, o.arg.dst) for o in before if o.kind == "SYNC"}, {(BRISC, UNPACK), (BRISC, MATH)})

  def test_large_ring_credit(self):
    @bh.kernel(cores=1)
    def deep(x: bh.Row[bh.bf16, 2051]):
      out = bh.dram.alloc(x)
      for i in bh.loop(2051):
        out[i] = bh.load(x[i], stages=2050)
      return out

    p = deep.lower()
    self.assertIn(2049, [o.arg.credits for o in p.ops if o.kind == "SYNC"])
    self.assertTrue(all(-2048 <= ins.imm < 2048 for s in p.assembly for ins in s if ins.op == "addi"))

  def test_relocation(self):
    from tinybh.compiler.select import pack_plan
    from tinybh.compiler.uop import TX, MemRef, Row

    x = MemRef(0, "dst", (5,), bh.f32, rows=2)
    y = MemRef(1, "l1", (5,), bh.f32, rows=2, row_major=True)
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
    from tinybh.compiler import lregs as lr
    from tinybh.compiler.select import _simple_map
    from tinybh.compiler.uop import TX, MemRef

    a, b, c = (lr.LParam(i) for i in range(3))
    src = [MemRef(i, "dst", (n,), bh.f32) for i, n in enumerate((2, 1, 2))]
    dst = MemRef(3, "dst", (2,), bh.f32)
    fp = tt.SfpuFormat.FP32
    for expr in (a + b, a * b, a * a, a * b + c, c + a * b, b * a + b):
      body, stride = _simple_map(expr, src, dst)
      self.assertEqual(stride, 4)
      actual = [w.bind(lambda x: 16 * x.id) if isinstance(w, TX) else w for w in body]
      generic = lr.compile_sfpu(expr, [0, 16, 32], [fp, tt.SfpuFormat.INT32_ALL, fp], [48], fp)
      self.assertEqual(actual, lr.interleave2(generic))
    self.assertIsNone(_simple_map((a + b) * c, src, dst))

  def test_hazards(self):
    with self.assertRaisesRegex(ValueError, "PACR"):
      check_words([tt.PACR(flush=1)])
    with self.assertRaisesRegex(ValueError, "SFPNOP"):
      check_words([tt.SFPMAD(dest=1), tt.SFPSHFT2(src=1, dest=2, mode=3)])

  def test_guarded_ring(self):
    @bh.kernel(cores=1)
    def guarded(x: bh.Tile[bh.f32, 4]):
      out = bh.dram.alloc((2,))
      for i in bh.loop(4):
        with bh.on(i % 2 == 0):
          out[i // 2] = bh.load(x[i], stages=2)
      return out

    p = guarded.lower(to="place")
    read = next(o for o in p.ops if o.kind == "COPY")
    slot = p.placement[read.dst[0].id]
    self.assertEqual(slot.size, 2048)
    self.assertEqual(slot.index.arg, 0)

  def test_scope(self):
    @bh.kernel(cores=1)
    def leak():
      for _ in bh.loop(4):
        v = bh.dst.zeros(())
      bh.pack(v)

    with self.assertRaisesRegex(ValueError, "escapes"):
      leak.lower()

  def test_mutable_dram_void_kernel(self):
    @bh.kernel(cores=1)
    def inplace(x: bh.Tile[bh.f32, 1]):
      x[0] = bh.read(x[0])

    p = inplace.lower()
    self.assertEqual(p.updates, ((0, 0),))
    self.assertEqual(len(p.outputs), 1)
    self.assertEqual(p.outputs[0].id, p.inputs[0].id)

  def test_bounds(self):
    @bh.kernel(cores=1)
    def bad(x: bh.Tile[bh.f32, 1]):
      bh.noc.read(x[1])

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
    maps = [o for o in p.ops if o.kind == "MAP"]
    self.assertEqual(len(maps), 1)
    self.assertEqual(len(maps[0].arg.origins), 3)

    # Off-by-one shard access must still fail statically at trace time.
    @bh.kernel(cores=4)
    def bad_shard(x: bh.Tile[bh.f32, 11]):
      out = bh.dram.alloc(x)
      for i in bh.shard(11):
        out[i] = bh.load(x[i + 1])
      return out

    with self.assertRaisesRegex(IndexError, "axis 0"):
      bad_shard.lower()

  def test_approximation(self):
    @bh.kernel(cores=1)
    def fast(x: bh.Tile[bh.f32, 1]):
      out = bh.dram.alloc(x)
      out[:] = bh.sfpu.silu(bh.load(x), approx="fast")
      return out

    p = fast.lower()
    plan = next(o.arg for o in p.ops if o.kind == "MAP")
    self.assertEqual(plan.approx, ("silu_fast",))
    from tinybh.compiler.uop import TX

    self.assertTrue(any(isinstance(w, TX) and w.bind(lambda _: 0).op == tt.TensixOp.SFPLOADMACRO for w in plan.body))

  def test_dram_read_ports_flag(self):
    from tinybh.runtime.abi import PROG_READ_PORTS

    @bh.kernel(cores=1)
    def read_only(x: bh.Tile[bh.f32, 4]):
      return bh.pack(bh.unpack.dst(bh.noc.read(x)[:1]))

    @bh.kernel(cores=1)
    def read_heavy(a: bh.Tile[bh.f32, 4], b: bh.Tile[bh.f32, 4]):
      out = bh.dram.alloc(a)
      out[:] = bh.load(a) + bh.load(b)
      return out

    @bh.kernel(cores=1)
    def balanced(x: bh.Tile[bh.f32, 4]):
      out = bh.dram.alloc(x)
      out[:] = bh.load(x)
      return out

    # Non-multicast read-only and 2:1 read-heavy kernels get PROG_READ_PORTS; 1:1 keeps 2 write ports.
    self.assertTrue(read_only.lower().binary.flags & PROG_READ_PORTS)
    self.assertTrue(read_heavy.lower().binary.flags & PROG_READ_PORTS)
    self.assertFalse(balanced.lower().binary.flags & PROG_READ_PORTS)

  def test_expression(self):
    from tinybh.compiler.uop import alu, node, val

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
    @bh.kernel(cores=4)
    def swiglu_new(x: bh.Row[bh.bf16, 16], w: bh.Tile[bh.bfp4, 8, 2, 16, 4], out: bh.Row[bh.bf16, 8, 4]):
      x_l1 = bh.multicast(x, root=(0, 0), to=bh.core.all)
      for j in bh.shard(8):
        gate = bh.zeros((1, 64), bh.f32)
        up = bh.zeros((1, 64), bh.f32)
        for span in bh.blocks(16, 8):
          wg = bh.read(w[j, 0, span.slice])
          wu = bh.read(w[j, 1, span.slice])
          for i in bh.loop(span.length):
            b = bh.unpack_b(x_l1[span.start + i])
            bh.mvmul(gate, b, bh.unpack_a(wg[i]), fidelity=1)
            bh.mvmul(up, b, bh.unpack_a(wu[i]), fidelity=1)
        out[j] = bh.pack(gate.silu() * up, bh.bf16)

    p = swiglu_new.lower()
    self.assertEqual(p.updates, ((0, 2),))
    self.assertGreater(len(p.binary.image), 0)
    self.assertIsNotNone(p.precision())
    # Auto depth should pick >1 for pipelined reads inside the blocks loop.
    copy_depths = [p.placement[o.dst[0].id].depth for o in p.ops if o.kind == "COPY" and o.scope and o.arg == "read"]
    self.assertTrue(all(d >= 2 for d in copy_depths))

    # 2. Bound refinement inside `with when(...)` eliminates redundant clamps, plus mutable L1.empty + l1_acc + explicit round=False
    @bh.kernel(cores=2)
    def embed_and_l1_acc(lo: bh.Row[bh.bf16, 16, 4], hi: bh.Row[bh.bf16, 16, 4], h: bh.Row[bh.f32, 4], tok: bh.i32[0:32]):
      scratch = bh.L1.empty((2, 1, 64), bh.bf16)
      with bh.when(tok < 16):
        raw = bh.read(lo[tok])
        bh.pack(bh.unpack_dst(raw), to=scratch[0], l1_acc=False, round=False)
        h[:] = bh.pack(bh.unpack_dst(scratch[0]), bh.f32)
      with bh.when(tok >= 16):
        raw = bh.read(hi[tok - 16])
        bh.pack(bh.unpack_dst(raw), to=scratch[1], l1_acc=False, round=False)
        h[:] = bh.pack(bh.unpack_dst(scratch[1]), bh.f32)

    p2 = embed_and_l1_acc.lower()
    self.assertNotIn("clamp", p2.summary())
    self.assertNotIn("round_bf16", p2.summary())
    self.assertGreater(len(p2.binary.image), 0)

    # 3. Mutable Dst accumulator mutated inside `with when(...)` merges cleanly via IF/ELSE/YIELD
    @bh.kernel(cores=2)
    def cond_acc(x: bh.Row[bh.f32, 2], out: bh.Row[bh.f32, 2]):
      acc = bh.zeros((1, 16), bh.f32)
      with bh.when(bh.core.id == 0):
        acc += bh.unpack_dst(bh.read(x[0]))
      out[bh.core.id] = bh.pack(acc, bh.f32)

    p3 = cond_acc.lower()
    self.assertGreater(len(p3.binary.image), 0)

  def test_lanes(self):
    from tinybh.compiler import lregs as lr

    @bh.kernel(cores=1)
    def custom(x: bh.Tile[bh.f32, 1]):
      out = bh.dram.alloc(x)
      out[:] = bh.sfpu.map(lambda v: lr.where(lr.lane() < 4, v, 0.0), bh.load(x))
      return out

    p = custom.lower()
    self.assertIsNotNone(next(o.arg.repeat[2] for o in p.ops if o.kind == "MAP"))

  def test_correctness_regressions(self):
    from tinybh.compiler.uop import node

    # 1. clamp on disjoint range [5, 9] -> [0, 3] must collapse to const 3, never inverted [5, 3].
    v = node("special", (), "id", 5, 9)
    c = v.clamp(0, 3)
    self.assertEqual((c.vmin, c.vmax), (3, 3))

    # 2. The middle iteration i == 1 is out of bounds under the guard.
    @bh.kernel(cores=1)
    def bad_cond_loop(x: bh.Tile[bh.f32, 2]):
      out = bh.dram.alloc(bh.Tile[bh.f32, 1])
      for i in bh.loop(3):
        with bh.on(i == 1):
          bh.noc.read(x[i + 1])  # i=1 -> x[2] is OOB!
      out[0] = bh.load(x[0])
      return out

    with self.assertRaisesRegex(IndexError, "axis 0"):
      bad_cond_loop.lower()

    # 3. Dynamic runtime Param write into a fresh 2-tile output must NOT pass coverage.
    @bh.kernel(cores=1)
    def bad_dyn_out(x: bh.Tile[bh.f32, 1], pos: bh.i32[0:2]):
      out = bh.dram.alloc(bh.Tile[bh.f32, 2])
      out[pos] = bh.load(x[0])
      return out

    with self.assertRaisesRegex(ValueError, "dynamic output write"):
      bad_dyn_out.lower()

  def test_param_and_core_coords(self):
    @bh.kernel(cores=4)
    def indexed(x: bh.Tile[bh.f32, "n"], pos: bh.i32[0:"n"]):  # noqa: F821
      out = bh.dram.alloc(bh.Tile[bh.f32, 4])
      out[bh.core.id] = bh.load(x[pos])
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
    @bh.kernel(cores=4)
    def coords(x: bh.Tile[bh.f32, 24]):
      out = bh.dram.alloc(bh.Tile[bh.f32, 4])
      out[bh.core.id] = bh.load(x[bh.core.x + bh.core.y])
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
  def test_multicast(self):
    @bh.kernel(cores=20)
    def read(x):
      group = bh.rect(0, bh.core.y, 2, 1, root=bh.coord(1, bh.core.y))
      bias = bh.noc.read(x[0, 0, :2], multicast=bh.all_cores())
      out = bh.dram.alloc((20, 5, 2))
      for i in bh.loop(5):
        a = bh.noc.read(x[bh.core.y, :, i], multicast=group, stages=3)
        out[bh.core.id, i] = bh.unpack.dst(a) + bh.unpack.dst(bias)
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
      args = [bh.Buffer.from_numpy(x, shape=bh.Tile[bh.bf16, n]) for x in (a, b)]
      np.testing.assert_array_equal(add(*args).numpy(raw=True), a + b)

  def test_products(self):
    x = np.arange(128, dtype=np.float32).reshape(8, 1, 16) % 5 - 2
    w = np.random.default_rng(2).integers(-4, 5, (2, 8, 4, 16, 16)).astype(np.float32)

    (local,) = bh.Buffer.shard_l1(bh.Buffer.from_numpy(x, bh.bf16, layout=bh.TILED), [0], lambda rank, x, y: () if x == y == 0 else None)
    weights = bh.Buffer.from_numpy(w, bh.bf16, layout=bh.TILED)
    result = two_products(local, weights).numpy(raw=True)
    np.testing.assert_array_equal(result, np.einsum("kri,pkcij->pcrj", x, w))

  def test_jit(self):
    step = bh.jit(lambda x, y: add(x, y))
    for i in (1, 7):
      a = np.full((3, 16, 16), i, dtype=np.float32)
      b = np.full_like(a, 2 * i)
      args = [bh.Buffer.from_numpy(x, shape=bh.Tile[bh.bf16, 3]) for x in (a, b)]
      np.testing.assert_array_equal(step(*args).numpy(raw=True), a + b)
    self.assertEqual(len(step.cache), 1)

  def test_recurrence(self):
    x = np.arange(1024, dtype=np.float32).reshape(4, 16, 16)
    out = recurrence(bh.Buffer.from_numpy(x, shape=bh.Tile[bh.f32, 4]))
    np.testing.assert_array_equal(out.numpy(raw=True), x * np.array([1, 1, 1, 2])[:, None, None])

  def test_activate(self):
    a = np.random.default_rng(2).integers(-8, 8, (11, 16, 16)).astype(np.float32)
    b = np.random.default_rng(3).normal(size=(1, 16, 16)).astype(np.float32)
    x = bh.Buffer.from_numpy(a, shape=bh.Tile[bh.bf16, 11])
    bias = bh.Buffer.from_numpy(b, shape=bh.Tile[bh.f32])
    got = activate(x, bias).numpy(raw=True)
    np.testing.assert_allclose(
      (got.astype(np.uint32) << 16).view(np.float32), (a + b) / (1 + np.exp(-a - b)), rtol=0.005, atol=1e-6
    )

  def test_sum_exp(self):
    @bh.kernel(cores=1)
    def sum_exp(x):
      return bh.noc.write(bh.sfpu.sum(bh.exp(bh.load(x))))

    for n in (100, 101, 112):
      x = np.linspace(-2, 2, n, dtype=np.float32).reshape(1, n)
      got = sum_exp(bh.Buffer.from_numpy(x, face=1, tilize=True)).numpy()
      np.testing.assert_allclose(got, np.exp(x).sum(), rtol=2e-5)

  def test_row_stats(self):
    @bh.kernel(cores=1)
    def stats(x):
      v = bh.load(x)
      peak = bh.sfpu.row_max(v)
      weights = bh.sfpu.exp2(v - peak)
      out = bh.dram.alloc(x)
      out[:] = bh.sfpu.row_sum(weights)
      return out

    data = np.random.default_rng(77).normal(size=(2, 16, 16)).astype(np.float32)
    buf = bh.Buffer.from_numpy(data, shape=bh.Tile[bh.f32, 2])
    out = stats(buf)
    ref = np.exp2(data - data.max(-1, keepdims=True)).sum(-1, keepdims=True)
    np.testing.assert_allclose(out.numpy(raw=True), np.broadcast_to(ref, data.shape), rtol=3e-6)

  def test_matmul(self):
    @bh.kernel(cores=1)
    def matmul(x: bh.Tile[bh.bf16, 4, "k"], w: bh.Tile[bh.bf16, "k", 4]):  # noqa: F821
      left, weights = bh.noc.read(x), bh.noc.read(w)
      return bh.noc.write(bh.fold(x.tiles[1], bh.dst.zeros((4, 4)), lambda k, acc: bh.fpu.mvmul(acc, bh.unpack.b(left[:, k]), bh.unpack.a(weights[k]))))

    rng = np.random.default_rng(13)
    for k in (16, 48, 128):
      x, w = (rng.integers(-4, 5, shape).astype(np.float32) for shape in ((64, k), (k, 64)))
      got = matmul(*(bh.Buffer.from_numpy(a, bh.bf16, tilize=True) for a in (x, w)))
      np.testing.assert_array_equal(got.numpy(), x @ w)

  def test_attention(self):
    rng = np.random.default_rng(73)
    q, kt, v = [rng.integers(-4, 5, (n, 16, 16)).astype(np.float32) / 4 for n in (1, 5, 5)]
    args = [bh.Buffer.from_numpy(x, shape=bh.Tile[bh.bf16, len(x)]) for x in (q, kt, v)]
    init = bh.Buffer.from_numpy(np.full_like(q, -1e5), shape=bh.Tile[bh.f32])
    got = attention(*args, init).numpy(raw=True)
    scores = q @ kt
    probs = np.exp2(scores - scores.max((0, 2), keepdims=True))
    want = (probs @ v).sum(0, keepdims=True) / probs.sum((0, 2), keepdims=True)
    np.testing.assert_allclose(got, want, atol=6e-4)

  def test_math(self):
    @bh.kernel(cores=1)
    def unary(x, *, fn):
      v = bh.load(x)
      out = bh.dram.alloc(x)
      out[:] = fn(v)
      return out

    x = np.linspace(0.125, 3, 256, dtype=np.float32).reshape(1, 16, 16)
    buf = bh.Buffer.from_numpy(x, shape=bh.Tile[bh.f32, 1])
    sig = lambda x: 1 / (1 + np.exp(-x))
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
      for suffix in ("", "_fast"):
        if not hasattr(bh.sfpu, name + suffix):
          continue
        with self.subTest(name=name + suffix):
          got = unary(buf, fn=getattr(bh.sfpu, name + suffix)).numpy(raw=True)
          np.testing.assert_allclose(got, ref(x), rtol=0.06 if suffix else 1e-5, atol=0.02 if suffix else 1e-6)

  def test_guarded_read(self):
    @bh.kernel(cores=1)
    def blocks(x: bh.Tile[bh.f32, 8]):
      out = bh.dram.alloc((4,))
      for i in bh.loop(8):
        with bh.on(i % 2 == 0):
          v = bh.load(x[i], stages=2)
          out[i // 2] = bh.sfpu.silu(v, approx="fast")
      return out

    x = np.random.default_rng(3).normal(size=(8, 16, 16)).astype(np.float32)
    got = blocks(bh.Buffer.from_numpy(x, shape=bh.Tile[bh.f32, 8])).numpy(raw=True)
    np.testing.assert_allclose(got, x[::2] / (1 + np.exp(-x[::2])), atol=0.02, rtol=0.03)

  def test_swap(self):
    @bh.kernel(cores=1)
    def swap(x: bh.Tile[bh.f32, 2]):
      a, b = (bh.load(x[i]) for i in range(2))
      u, v = bh.fold(3, (a, b), lambda _, i, j: (j, i))
      out = bh.dram.alloc((4,))
      out[0] = u
      out[1] = v
      out[2] = a
      out[3] = b
      return out

    x = np.arange(512, dtype=np.float32).reshape(2, 16, 16)
    got = swap(bh.Buffer.from_numpy(x, shape=bh.Tile[bh.f32, 2])).numpy(raw=True)
    np.testing.assert_array_equal(got, x[[1, 0, 0, 1]])

  def test_collectives_bcast_send_gather(self):
    rng = np.random.default_rng(101)

    @bh.kernel(cores=16)
    def k_bcast_live(X: bh.Tile[bh.f32, "N", "M"]):
      Y = bh.dram.alloc(X)
      x = bh.noc.read(X[bh.core.id])
      b = bh.noc.broadcast(x, group=bh.all_cores(root=(0, 0)))
      bh.noc.write(bh.pack(bh.unpack.dst(x) + bh.unpack.dst(b)), to=Y[bh.core.id])
      return Y

    x1 = rng.standard_normal((256, 16)).astype(np.float32)
    y1 = k_bcast_live(bh.Buffer.from_numpy(x1, bh.f32, tilize=True)).numpy()
    e1 = (x1.reshape(16, 16, 16) + x1[:16].reshape(1, 16, 16)).reshape(256, 16)
    np.testing.assert_array_equal(y1, e1)

    @bh.kernel(cores=20)
    def k_send_swap(X: bh.Tile[bh.f32, "N", "M"]):
      Y = bh.dram.alloc(X)
      x = bh.noc.read(X[bh.core.id])
      p = bh.noc.send(x, peer=((bh.core.x + 1) % 2, bh.core.y))
      bh.noc.write(bh.pack(bh.unpack.dst(x) - bh.unpack.dst(p)), to=Y[bh.core.id])
      return Y

    x2 = rng.standard_normal((320, 16)).astype(np.float32)
    y2 = k_send_swap(bh.Buffer.from_numpy(x2, bh.f32, tilize=True)).numpy()
    x2r = x2.reshape(2, 10, 16, 16)
    e2 = (x2r - np.concatenate([x2r[1:2], x2r[0:1]], axis=0)).reshape(320, 16)
    np.testing.assert_array_equal(y2, e2)

    @bh.kernel(cores=80)
    def k_gather_ksplit(X: bh.Tile[bh.bf16, "M", "K"], W: bh.Tile[bh.bf16, "K", "N"]):
      Y = bh.dram.alloc((1, 10), bh.f32)
      a, b = bh.noc.read(X[0, bh.core.x]), bh.noc.read(W[bh.core.x, bh.core.y])
      part = bh.pack(bh.fpu.mvmul(bh.dst.zeros((), bh.f32), bh.unpack.b(a), bh.unpack.a(b)))
      g = bh.noc.gather(part, root=(0, bh.core.y), at=bh.core.x, count=8)
      with bh.on(bh.core.x == 0):
        tot = bh.fold(8, bh.dst.zeros((), bh.f32), lambda k, acc: acc + bh.unpack.dst(g[k]))
        bh.noc.write(bh.pack(tot), to=Y[0, bh.core.y])
      return Y

    xa = rng.standard_normal((16, 128)).astype(np.float32)
    wb = rng.standard_normal((128, 160)).astype(np.float32)
    ba, bb = bh.Buffer.from_numpy(xa, bh.bf16, tilize=True), bh.Buffer.from_numpy(wb, bh.bf16, tilize=True)
    y3 = k_gather_ksplit(ba, bb).numpy()
    bf16_f32 = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
    e3 = bf16_f32(ba.numpy()) @ bf16_f32(bb.numpy())
    self.assertLess(float(np.linalg.norm(y3 - e3) / np.linalg.norm(e3)), 1e-3)

  def test_collectives_looped(self):
    @bh.kernel(cores=10)
    def k_loop(X: bh.Tile[bh.f32, "T", "C"]):
      Y = bh.dram.alloc(X)
      for t in bh.loop(4):
        x = bh.noc.read(X[t, bh.core.id])
        p = bh.noc.send(x, peer=(0, (bh.core.y + 1) % 10), from_peer=(0, (bh.core.y + 9) % 10))
        g = bh.noc.gather(p, root=(0, 0), at=bh.core.y, count=10)
        tot = bh.pack(bh.fold(10, bh.dst.zeros((), bh.f32), lambda k, acc: acc + bh.unpack.dst(g[k])))
        b = bh.noc.broadcast(tot, group=bh.all_cores(root=(0, 0)))
        bh.noc.write(bh.pack(bh.unpack.dst(p) + bh.unpack.dst(b)), to=Y[t, bh.core.id])
      return Y

    x = np.random.default_rng(102).standard_normal((64, 160)).astype(np.float32)
    got = k_loop(bh.Buffer.from_numpy(x, bh.f32, tilize=True)).numpy()
    xt = x.reshape(4, 16, 10, 16).transpose(0, 2, 1, 3)
    p = np.roll(xt, 1, axis=1)
    want = (p + p.sum(axis=1, keepdims=True)).transpose(0, 2, 1, 3).reshape(64, 160)
    np.testing.assert_array_equal(got, want)

  def test_i32_pack_unpack_scalar(self):
    @bh.kernel(cores=1)
    def k_i32_add(x: bh.Row[bh.i32]):
      out = bh.dram.alloc((1,), bh.i32, face=1)
      out[0] = bh.sfpu.map(lambda a: a + 7, bh.load(x))
      return out

    vals = np.array([-100000, -42, -7, -1, 0, 1, 7, 127, 99999, -99999, 123456, -123456, 3, -3, 15, -15], dtype=np.int32).reshape(1, 16)
    got = k_i32_add(bh.Buffer.from_numpy(vals, bh.i32, shape=bh.Row[bh.i32])).numpy(raw=True).reshape(1, 16)
    np.testing.assert_array_equal(got, vals + 7)

    @bh.kernel(cores=1)
    def k_lookup(x: bh.Row[bh.f32], table: bh.Row[bh.f32, 8]):
      out = bh.dram.alloc((1,), bh.f32, face=1)
      idx = bh.scalar(bh.pack(bh.load(x), dtype=bh.i32), 0, clamp=(0, 7))
      out[0] = bh.noc.read(table[idx])
      return out

    tab = np.arange(8 * 16, dtype=np.float32).reshape(8, 1, 16)
    for idx_f in (0.0, 3.7, 7.0, -2.0, 99.0):
      xf = np.full((1, 16), idx_f, dtype=np.float32)
      got2 = k_lookup(bh.Buffer.from_numpy(xf, bh.f32, shape=bh.Row[bh.f32]), bh.Buffer.from_numpy(tab, bh.f32, shape=bh.Row[bh.f32, 8])).numpy(raw=True)
      np.testing.assert_array_equal(got2.reshape(1, 16), tab[min(max(int(idx_f), 0), 7)])

  def test_pacr_odd_bf16_row_no_l1_spill(self):
    # Regression test: Blackhole PACR(f32->bf16) writes 64-byte L1 beats; odd Row[bf16] must not clobber adjacent L1 slots.
    for nf in (1, 3):
      @bh.kernel(cores=1)
      def k_spill(a: bh.Row[bh.f32, nf], sentinel: bh.Tile[bh.bf16, 2]):
        out_a = bh.dram.alloc((nf,), bh.bf16, face=1)
        out_s = bh.dram.alloc((2,), bh.bf16)
        a_l1 = bh.pack(bh.load(a), dtype=bh.bf16)
        s_l1 = bh.noc.read(sentinel)
        out_a[:] = a_l1
        out_s[:] = s_l1
        return out_a, out_s

      ba = bh.Buffer.from_numpy(np.ones((nf, 1, 16), np.float32) * 3.0, bh.f32, shape=bh.Row[bh.f32, nf])
      bs = bh.Buffer.from_numpy(np.ones((2, 16, 16), np.float32) * 7.0, bh.bf16, shape=bh.Tile[bh.bf16, 2])
      _, os = k_spill(ba, bs)
      got = (os.numpy(raw=True).astype(np.uint32) << 16).view(np.float32)
      np.testing.assert_array_equal(got, np.full((2, 16, 16), 7.0, np.float32))
