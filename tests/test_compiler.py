import os
import unittest
from unittest.mock import patch

import numpy as np

import tinybh as bh
from tinybh import dtypes
from tests.kernels import PRODUCTS, activate, activation_args, attention, attention_args, two_products
from tinybh.autogen import tensix as tt
from tinybh.compiler.emit import check_words
from tinybh.tools.disasm import disassemble


@bh.kernel(cores=4)
def add(g, x, y):
  out = g.dram(x.shape, dtypes.f32)
  for i in g.shard(x.shape[0]):
    b = x[i].read()
    a = y[i].read()
    out[i] = b.elwadd(a).pack()
  return out


@bh.kernel(cores=4)
def recurrence(g, x):
  for _, s in g.loop(g.core.id, carry=dict(a=x[g.core.id].read(), b=bh.zeros((16, 16)))):
    s.next(a=s.a + s.b, b=s.a)
  out = g.dram((4, 16, 16))
  out[g.core.id] = (g.core.id < 2).where(s.a, s.b)
  return out


@bh.kernel(cores=3)
def write_columns(g, x):
  n, rows = x.shape[:2]
  out = g.dram((rows, n, 16, 16))
  out[:, g.core.id] = x[g.core.id].read()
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

        @bh.kernel(cores=dev.all)
        def identity(g, x):
          return x.multicast(to=g.core.all)

        p = identity.lower(bh.Buffer((1, 16, 16)))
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
        identity.lower(bh.Buffer((1, 16, 16)), grid=bh.P150)

  def test_buffer_results(self):
    @bh.kernel(cores=1)
    def pair(g, x):
      local, remote = g.l1(x.shape, dtypes.bf16), g.dram(x)
      for i in g.loop(3):
        v = x[i].read()
        v.pack(to=local[i])
        remote[i] = (v + 1).pack()
      return local, remote

    p = pair.lower(bh.Buffer((3, 16, 16)))
    local, remote = p.outputs
    self.assertEqual((local.space, local.dtype, remote.space), ("L1", dtypes.bf16, "DRAM"))
    self.assertEqual(p.placement[local.id].output, local.id)
    self.assertEqual(p.placement[local.id].size, 3 * 512)
    self.assertEqual(sum(o.kind == "PACK" for o in p.ops), 2)
    self.assertEqual(sum(o.kind == "COPY" for o in p.ops), 2)

    @bh.kernel(cores=1)
    def bad(g, x, *, mode):
      out = g.l1(x.shape)
      if mode == "alias":
        return out, x.pack(to=out[0])
      if mode == "read":
        out.pack(to=out)
      if mode == "shape":
        bh.zeros((2, 16, 16)).pack(to=out)
      return out

    for mode, msg in (("read", "unwritten"), ("shape", "mismatch"), ("empty", "unwritten"), ("alias", "once")):
      with self.subTest(mode=mode), self.assertRaisesRegex((TypeError, ValueError), msg):
        bad.specialize(mode=mode).lower(bh.l1((1, 16, 16)))

  def test_products(self):
    p = two_products.lower(*PRODUCTS)
    self.assertEqual([o.arg.release for o in p.ops if o.kind == "FPU"], [1, 3])
    self.assertEqual(len(p.binary.entries), 5)
    text = "\n".join(s["src"] for s in disassemble(p.binary.image))
    for name in ("MVMUL", "UNPACR", "PACR", "FW_STREAM"):
      self.assertIn(name, text)

  def test_nested_loops(self):
    calls = []

    @bh.kernel(cores=1)
    def f(g):
      for i, outer in g.loop(0, carry=dict(v=bh.zeros((16, 16)))):
        calls.append(i)
        for _, inner in g.loop(5, carry=outer.result): inner.next(v=inner.v + inner.v)
        outer.next(v=inner.v)
      out = g.dram((1, 16, 16))
      out[0] = outer.v
      return out

    p = f.lower(to="trace")
    self.assertEqual(len(calls), 1)
    # Each loop carries `v`: its END takes the value the body hands back and defines the value after the loop.
    shape = [(o.kind, len(o.src), len(o.dst)) for o in p.ops if o.kind in ("RANGE", "END")]
    self.assertEqual(shape, [("RANGE", 1, 1), ("RANGE", 1, 1), ("END", 1, 1), ("END", 1, 1)])
    p.lower()
    self.assertEqual(len(calls), 1)

  def test_shared_init(self):
    @bh.kernel(cores=1)
    def shared(g, x):
      v = g.eval(x.read())[0]
      for _, s in g.loop(2, carry=dict(a=v, b=v)): s.next(a=s.a + s.a, b=s.b)
      out = g.dram((2, 16, 16))
      out[0], out[1] = s.a, s.b
      return out

    p = shared.lower(bh.Buffer((1, 16, 16)), to="place")
    a, b = next(o.dst for o in p.ops if o.kind == "RANGE")
    self.assertNotEqual(p.placement[a.id].at, p.placement[b.id].at)
    p.lower()

  def test_captured_zero(self):
    @bh.kernel(cores=1)
    def captured(g, x):
      zero = g.eval(bh.zeros((16, 16)))
      out = g.dram((2, 16, 16))
      for i in g.loop(2):
        tile = x[0].read()
        for _, s in g.loop(1, carry=dict(acc=zero)): s.next(acc=s.acc + tile @ tile)
        out[i] = s.acc
      return out

    p = captured.lower(bh.Buffer((1, 16, 16), dtypes.bf16))
    self.assertNotIn("zeroacc", [o.arg.kind for o in p.ops if o.kind == "SFPU"])

  def test_invalid_update(self):
    @bh.kernel(cores=1)
    def bad(g):
      for _, s in g.loop(3, carry=dict(acc=bh.zeros((1, 16, 16)))):
        s.next(acc=bh.zeros((2, 16, 16)))
      return s.acc.pack()

    with self.assertRaisesRegex((TypeError, ValueError), "shape"):
      bad.lower()

  def test_coverage(self):
    for n in (1, 3, 4, 11):
      add.compile(*[bh.Buffer((n, 16, 16), dtypes.bf16)] * 2)

    @bh.kernel(cores=2)
    def dup(g, x):
      out = g.dram(x)
      out[0] = x[0].read()
      return out

    with self.assertRaisesRegex(ValueError, "duplicate"):
      dup.compile(bh.Buffer((1, 16, 16)))

  def test_dense_shard(self):
    def size(n):
      x = bh.Buffer((n, 16, 16), dtypes.bf16)
      return len(add.lower(x, x, to="trace").ops)
    self.assertEqual(size(1_000_000), size(4))

  def test_symbolic_compile(self):
    from tinybh.compiler.ir import Val

    @bh.kernel(cores=1)
    def transpose(g, x):
      out = g.dram(x)
      for i in g.loop(x.shape[0]):
        for j in g.loop(x.shape[1]):
          out[j, i] = x[i, j].read()
      return out

    with patch.object(Val, "evaluate", side_effect=AssertionError):
      small = transpose.lower(bh.Buffer((4, 4, 16, 16)))
      large = transpose.lower(bh.Buffer((1024, 1024, 16, 16)))
    self.assertEqual(len(small.ops), len(large.ops))

  def test_stream_chain(self):
    @bh.kernel(cores=1)
    def chain(g, x, *, steps):
      for _ in range(steps):
        x = (x + 1.).pack()
      return x

    for n in (1, 8, 32):
      p = chain.specialize(steps=n).lower(bh.l1((1, 16, 16)), to="place")
      self.assertEqual(sum(o.kind == "SYNC" for o in p.ops), 3 * n - 1)

  def test_scalar_region_inputs(self):
    from tinybh.compiler.ir import BRISC, MATH, UNPACK

    @bh.kernel(cores=1)
    def guarded(g, x, y):
      flag = x.read()
      return flag.scalar().where(y + 1., y).pack()

    p = guarded.lower(bh.Buffer((1, 16, 16), dtypes.i32), bh.l1((1, 16, 16)))
    before = p.ops[:next(i for i, o in enumerate(p.ops) if o.kind == "IF")]
    self.assertEqual({(o.arg.src, o.arg.dst) for o in before if o.kind == "SYNC"}, {(BRISC, UNPACK), (BRISC, MATH)})

  def test_splat_l1_dependency(self):
    from tinybh.compiler.ir import BRISC, MATH, Scalar, op_load_refs
    from tinybh.sim.graph import encode

    @bh.kernel(cores=1)
    def load(g, x):
      return g.eval(bh.splat(x.read().scalar(3).clamp(0, 15) + 1, shape=(2, 8, 16))).pack()

    trace = load.lower(bh.Buffer((1, 16), dtypes.i32), to="trace")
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
    @bh.kernel(cores=1)
    def escaped(g):
      for i in g.loop(3): pass
      return g.eval(bh.splat(i)).pack()
    with self.assertRaisesRegex(ValueError, "escapes its loop"): escaped.lower()

    @bh.kernel(cores=1)
    def escaped_load(g, x):
      for _ in g.loop(3): v = x.read().scalar()
      return g.eval(bh.splat(v)).pack()
    with self.assertRaisesRegex(ValueError, "escapes its region"): escaped_load.lower(bh.Buffer((1, 16), dtypes.i32))

  def test_large_ring_credit(self):
    @bh.kernel(cores=1)
    def deep(g, x):
      out = g.dram(x)
      for i in g.loop(2051):
        out[i] = x[i].read(depth=2050).pack(dtypes.bf16)
      return out

    p = deep.lower(bh.Buffer((2051, 1, 16), dtypes.bf16))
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

  def test_thread_config_hoisting_keeps_whole_words(self):
    from tinybh.autogen import cfg
    from tinybh.compiler.emit import Emitter
    from tinybh.compiler.ir import MATH

    # Widen and MMA disagree on only two fields. Rewriting those two
    # SETC16 words must also restore the invariant clear bits in each.
    am = cfg.ADDR_MOD[2]
    emitter = object.__new__(Emitter)
    emitter.role = MATH
    emitter._op_cfg = lambda v: (cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=v, dst_clear=1, fidelity_clear=v), ())
    hoisted, forgotten, _ = emitter._config_split((0, 1), True)
    self.assertTrue({am.srca_clear, am.srcb_clear, am.dst_clear, am.fidelity_clear} <= forgotten)
    self.assertFalse(any(w.field in forgotten for w in hoisted))

  def test_pitched_write(self):
    spec = bh.Buffer((3, 5, 16, 16))
    p = write_columns.lower(spec, to="trace")
    self.assertEqual(p.ops[-1].dst[0].row_pitch, 3)
    self.assertEqual(bh.parse_uir(bh.print_uir(p)).lower().binary, p.lower().binary)
    self.assertEqual(bh.check(write_columns, lambda x: x.transpose(0, 1), spec).verdict, bh.EQUAL)

  def test_guarded_ring(self):
    @bh.kernel(cores=1)
    def guarded(g, x):
      out = g.dram((2, 16, 16))
      for i in g.loop(4):
        with g.when(i % 2 == 0):
          out[i // 2] = x[i].read(depth=2).pack()
      return out

    p = guarded.lower(bh.Buffer((4, 16, 16)), to="place")
    read = next(o for o in p.ops if o.kind == "COPY")
    slot = p.placement[read.dst[0].id]
    self.assertEqual(slot.size, 2048)
    self.assertEqual(slot.index.arg, 0)

  def test_scope(self):
    @bh.kernel(cores=1)
    def leak(g):
      for _ in g.loop(4):
        v = g.eval(bh.zeros((16, 16)))
      v.pack()

    with self.assertRaisesRegex(ValueError, "escapes"):
      leak.lower()

  def test_mutable_dram_void_kernel(self):
    @bh.kernel(cores=1)
    def inplace(g, x):
      x[0] = x[0].read()

    p = inplace.lower(bh.Buffer((1, 16, 16)))
    self.assertEqual(p.updates, ((0, 0),))
    self.assertEqual(len(p.outputs), 1)
    self.assertEqual(p.outputs[0].id, p.inputs[0].id)

  def test_bounds(self):
    @bh.kernel(cores=1)
    def bad(g, x):
      x[1].read()

    with self.assertRaisesRegex(IndexError, "axis 0"):
      bad.lower(bh.Buffer((1, 16, 16)))

  def test_alias(self):

    # Bump-first L1 placement keeps bias, input ring, and output disjoint -> zero alias SYNCs!
    p = activate.lower(*activation_args(11), to="place")
    syncs = [o.arg for o in p.ops if o.kind == "SYNC"]
    self.assertFalse(any(s.reason == "alias" for s in syncs))
    self.assertTrue(any(s.credits == 1 for s in syncs))
    # Uneven shard(11) carries its range directly, so no runtime clamp is needed.
    self.assertNotIn("clamp", p.summary())
    maps = [o for o in p.ops if o.kind == "SFPU"]
    self.assertEqual(len(maps), 1)
    self.assertEqual(len(maps[0].arg.origins), 3)

    # Off-by-one shard access must still fail statically at trace time.
    @bh.kernel(cores=4)
    def bad_shard(g, x):
      out = g.dram(x)
      for i in g.shard(11):
        out[i] = x[i + 1].read().pack()
      return out

    with self.assertRaisesRegex(IndexError, "axis 0"):
      bad_shard.lower(bh.Buffer((11, 16, 16)))

  def test_approximation(self):
    @bh.kernel(cores=1)
    def fast(g, x):
      out = g.dram(x)
      out[:] = x.read().silu(fast=True).pack()
      return out

    p = fast.lower(bh.Buffer((1, 16, 16)))
    plan = next(o.arg for o in p.ops if o.kind == "SFPU")
    self.assertEqual(plan.approx, ("silu_fast",))
    from tinybh.compiler.ir import TX

    self.assertTrue(any(isinstance(w, TX) and w.bind(lambda _: 0).op == tt.TensixOp.SFPLOADMACRO for w in plan.body))

  def test_dram_read_ports_flag(self):
    from tinybh.runtime.abi import PROG_READ_PORTS

    @bh.kernel(cores=1)
    def read_only(g, x):
      return x.read()[:1].pack()

    @bh.kernel(cores=1)
    def read_heavy(g, a, b):
      out = g.dram(a)
      out[:] = (a.read() + b.read()).pack()
      return out

    @bh.kernel(cores=1)
    def balanced(g, x):
      out = g.dram(x)
      out[:] = x.read().pack()
      return out

    # Non-multicast read-only and 2:1 read-heavy kernels get PROG_READ_PORTS; 1:1 keeps 2 write ports.
    self.assertTrue(read_only.lower(bh.Buffer((4, 16, 16))).binary.flags & PROG_READ_PORTS)
    self.assertTrue(read_heavy.lower(bh.Buffer((4, 16, 16)), bh.Buffer((4, 16, 16))).binary.flags & PROG_READ_PORTS)
    self.assertFalse(balanced.lower(bh.Buffer((4, 16, 16))).binary.flags & PROG_READ_PORTS)

  def test_expression(self):
    from tinybh.compiler.ir import alu, node, val

    x = node("special", (), "id", 0, 31)
    self.assertIs(alu("select", 0, x, 1), val(1))
    self.assertIs(alu("select", 1, x, 1), x)
    self.assertIs(x + 1, x + 1)
    self.assertEqual((x % 3).vmax, 2)
    self.assertNotIn("select", add.lower(*[bh.Buffer((12, 16, 16), dtypes.bf16)] * 2, to="trace").summary())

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

  def test_blocked_graph(self):
    # Two reductions sharing their left operand over blocked, double-buffered weights.
    @bh.kernel(cores=4)
    def swiglu(g, x, w, out):
      local = x.mcast(to=g.core.all)
      for j in g.shard(8):
        for t, s in g.loop(2, carry=dict(gate=bh.zeros((1, 64)), up=bh.zeros((1, 64)))):
          wg, wu = (w[j, j0, 8*t:8*t+8].read().view(8, 16, 64) for j0 in range(2))
          i = g.range(8)
          b = local[8*t + i]
          s.next(gate=s.gate + b.matmul(wg[i], fidelity=1).sum(i), up=s.up + b.matmul(wu[i], fidelity=1).sum(i))
        out[j] = s.gate.silu() * s.up

    p = swiglu.lower(bh.Buffer((16, 1, 16), dtypes.bf16), bh.Buffer((8, 2, 16, 4, 16, 16), dtypes.bfp4),
                     bh.Buffer((8, 4, 1, 16), dtypes.bf16))
    self.assertEqual(p.updates, ((0, 2),))
    self.assertGreater(len(p.binary.image), 0)
    self.assertIsNotNone(p.precision())
    # Auto depth should pick >1 for pipelined reads inside the blocks loop.
    copy_depths = [p.placement[o.dst[0].id].depth for o in p.ops if o.kind == "COPY" and o.scope and o.arg == "read"]
    self.assertTrue(copy_depths and all(d >= 2 for d in copy_depths))

    # 2. Bound refinement inside `with when(...)` eliminates redundant clamps, plus mutable L1.empty + pack(add=) + explicit round=False
    @bh.kernel(cores=2)
    def embed_and_l1_acc(g, lo, hi, h):
      tok = g.param("tok", 0, 32)
      scratch = g.l1((2, 1, 64), dtypes.bf16)
      with g.when(tok < 16):
        raw = lo[tok].read()
        raw.pack(to=scratch[0], add=False, round=False)
        h[:] = scratch[0].pack(dtypes.f32)
      with g.when(tok >= 16):
        raw = hi[tok - 16].read()
        raw.pack(to=scratch[1], add=False, round=False)
        h[:] = scratch[1].pack(dtypes.f32)

    p2 = embed_and_l1_acc.lower(bh.Buffer((16, 4, 1, 16), dtypes.bf16), bh.Buffer((16, 4, 1, 16), dtypes.bf16), bh.Buffer((4, 1, 16)))
    self.assertNotIn("clamp", p2.summary())
    self.assertNotIn("round_bf16", p2.summary())
    self.assertGreater(len(p2.binary.image), 0)

    # Select on a worker predicate and merge the Dst result via IF/ELSE/END.
    @bh.kernel(cores=2)
    def cond_acc(g, x, out):
      out[g.core.id] = (g.core.id == 0).where(x[0].read(), 0.)

    p3 = cond_acc.lower(bh.Buffer((2, 1, 16)), bh.Buffer((2, 1, 16)))
    self.assertGreater(len(p3.binary.image), 0)

  def test_lanes(self):

    @bh.kernel(cores=1)
    def custom(g, x):
      out = g.dram(x)
      out[:] = (bh.lane() < 4).where(x.read(), 0.0).pack()
      return out

    p = custom.lower(bh.Buffer((1, 16, 16)))
    self.assertIsNotNone(next(o.arg.repeat[2] for o in p.ops if o.kind == "SFPU"))

  def test_correctness_regressions(self):
    from tinybh.compiler.ir import node

    # 1. clamp on disjoint range [5, 9] -> [0, 3] must collapse to const 3, never inverted [5, 3].
    v = node("special", (), "id", 5, 9)
    c = v.clamp(0, 3)
    self.assertEqual((c.vmin, c.vmax), (3, 3))

    # 2. The middle iteration i == 1 is out of bounds under the guard.
    @bh.kernel(cores=1)
    def bad_cond_loop(g, x):
      out = g.dram((1, 16, 16))
      for i in g.loop(3):
        with g.when(i == 1):
          x[i + 1].read()  # i=1 -> x[2] is OOB!
      out[0] = x[0].read().pack()
      return out

    with self.assertRaisesRegex(IndexError, "axis 0"):
      bad_cond_loop.lower(bh.Buffer((2, 16, 16)))

    # 3. Dynamic runtime Param write into a fresh 2-tile output must NOT pass coverage.
    @bh.kernel(cores=1)
    def bad_dyn_out(g, x):
      pos = g.param("pos", 0, 2)
      out = g.dram((2, 16, 16))
      out[pos] = x[0].read().pack()
      return out

    with self.assertRaisesRegex(ValueError, "dynamic output write"):
      bad_dyn_out.lower(bh.Buffer((1, 16, 16)))

  def test_param_and_core_coords(self):
    @bh.kernel(cores=4)
    def indexed(g, x):
      pos = g.param("pos")
      out = g.dram((4, 16, 16))
      out[g.core.id] = x[pos].read().pack()
      return out

    p1 = indexed.lower(bh.Buffer((16, 16, 16)))
    p2 = indexed.lower(bh.Buffer((16, 16, 16)), pos=bh.Param("pos", "i"))
    p3 = indexed.lower(bh.Buffer((16, 16, 16)), pos=7)
    self.assertEqual(p1.binary.image, p2.binary.image)
    self.assertEqual(p1.binary.image, p3.binary.image)
    self.assertEqual(p1.params, (("pos", 0, 15),))
    # Bounded Param needs zero device-side clamp!
    self.assertNotIn("clamp", p1.summary())
    brisc_src = disassemble(p1.binary.image)[1]["src"]
    self.assertIn("16(s0)", brisc_src)  # 2 buffers (16 B) -> pos at +16(s0)

    # Also verify core.x / core.y load directly from firmware CORE_X / CORE_Y.
    @bh.kernel(cores=4)
    def coords(g, x):
      out = g.dram((4, 16, 16))
      out[g.core.id] = x[g.core.x + g.core.y].read().pack()
      return out

    c_src = disassemble(coords.lower(bh.Buffer((24, 16, 16))).binary.image)[1]["src"]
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

  def test_alu_folds_and_step_unpack(self):
    from tinybh.compiler.ir import UNPACK, alu, param, val
    x = param(0, "x", 0, 7)
    self.assertIs(x % 8, x)
    self.assertIs(x % 16, x)
    self.assertEqual((x % 4).op, "rem")
    y = param(0, "y", 0, 63)
    self.assertIs((y // 4) * 4 + (y % 4), y)
    self.assertIs((y % 4) + 4 * (y // 4), y)
    self.assertIs((y // 4) * 8 + (y % 4) * 2, y * 2)
    self.assertIs((y % 4) * 2 + 8 * (y // 4), y * 2)
    z = param(0, "z", 0, 15)
    p = z < 8
    self.assertIs(~~p, p)
    self.assertIs((z >= 8) ^ 1, p)
    a, b = param(0, "a", 0, 3), param(1, "b", 4, 7)
    self.assertIs(a == a, val(1))
    self.assertIs(a != a, val(0))
    self.assertIs(a == b, val(0))
    self.assertIs(a != b, val(1))
    self.assertIs(1 * a, a)
    self.assertIs(alu("select", a < 2, b, b), b)
    self.assertIs(a & 3, a)
    self.assertIs(3 & a, a)
    self.assertIs(a & 0, val(0))
    self.assertIs(a | 0, a)
    self.assertIs(0 | a, a)
    self.assertIs(a ^ 0, a)
    self.assertIs(0 ^ a, a)

    @bh.kernel(cores=1)
    def narrowed(g, u, v):
      idx = g.param("idx", 0, 16)
      out = g.l1((1, 16, 16))
      with g.when(idx >= 8): out[0] = v[idx - 8].read()
      with g.otherwise(): out[0] = u[idx].read()
      return out
    self.assertTrue(narrowed.compile(bh.Buffer((8, 16, 16)), bh.Buffer((8, 16, 16))).image)

    @bh.kernel(cores=1)
    def gemm_step(g, u, w):
      k = g.range(16)
      return u[k // 4, k % 4].matmul(w[k], fidelity=2).sum(k).pack()
    prog = gemm_step.lower(bh.l1((4, 4, 16, 16), dtypes.bf16), bh.l1((16, 4, 16, 16), dtypes.bf16))
    self.assertTrue(any("hardware counters step" in n for ns in prog.notes[UNPACK].values() for n in ns))
    tr = gemm_step.lower(bh.l1((4, 4, 1, 16), dtypes.bf16), bh.l1((16, 4, 16, 16), dtypes.bf16), to="trace")
    unpack_b = next(o for o in tr.ops if o.kind == "UNPACK" and o.dst[0].space == "B")
    self.assertEqual(unpack_b.src[0].offset.op, "index")

  def test_async_dma_and_hoisted_replay(self):
    p = activate.lower(*activation_args(11))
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
    p_soft = attention.lower(*attention_args(8))
    self.assertGreaterEqual(disassemble(p_soft.binary.image)[4]["src"].count("tt.MOP"), 2)


@unittest.skipUnless(os.getenv("TT_TEST_DEVICE"), "requires a locked device")
class TestSilicon(unittest.TestCase):
  def test_pitched_write(self):
    x = np.arange(3 * 5 * 256, dtype=np.float32).reshape(3, 5, 16, 16)
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device):
        got = write_columns(bh.Buffer.from_numpy(x, layout=bh.TILED, device=device))
        np.testing.assert_array_equal(got.numpy(), x.swapaxes(0, 1))

  def test_face_coordinates(self):
    @bh.kernel(cores=1)
    def coords(g, *, faces, rows):
      z = g.eval(bh.zeros((faces, rows, 16), dtypes.i32))
      return (z + bh.lane_row()).pack(), (z + bh.lane_col()).pack()

    # The column-only pass repeats both parities across four-row groups and faces.
    self.assertIn("tt.REPLAY", disassemble(coords.specialize(faces=2, rows=16).compile().image)[4]["src"])
    for faces in (1, 2):
      for rows in (1, 2, 4, 8, 16):
        with self.subTest(faces=faces, rows=rows):
          row, col = coords.specialize(faces=faces, rows=rows)()
          shape = (faces, rows, 16)
          np.testing.assert_array_equal(row.numpy(worker=0, raw=True), np.broadcast_to(np.arange(rows)[:, None], shape))
          np.testing.assert_array_equal(col.numpy(worker=0, raw=True), np.broadcast_to(np.arange(16), shape))

  def test_splat(self):
    @bh.kernel(cores=1)
    def constant(g):
      return g.eval(bh.splat(-123456, (2, 16, 16))).pack()

    @bh.kernel(cores=1)
    def narrow(g):
      v = g.param("v", 0, 65536)
      return g.eval(bh.splat(v)).pack()

    @bh.kernel(cores=1)
    def signed(g):
      v = g.param("v")
      return g.eval(bh.splat(v)).pack()

    @bh.kernel(cores=1)
    def looped(g):
      v = g.param("v", 0, 65536)
      out = g.dram((4, 1, 16), dtypes.i32)
      for i in g.loop(4): out[i] = bh.splat(i + v)
      return out

    np.testing.assert_array_equal(constant().numpy(worker=0, raw=True), -123456)
    for v in (0, 32768, 65535):
      with self.subTest(narrow=v): np.testing.assert_array_equal(narrow(v=v).numpy(worker=0, raw=True), v)
    for v in (-2**31, -0x1234567, -1, 0, 65536, 2**31 - 1):
      with self.subTest(signed=v): np.testing.assert_array_equal(signed(v=v).numpy(worker=0, raw=True), v)
    np.testing.assert_array_equal(looped(v=65534).numpy(raw=True), np.broadcast_to(np.arange(65534, 65538)[:, None, None], (4, 1, 16)))

  def test_lane_masks(self):
    @bh.kernel(cores=1)
    def triangle(g, x):
      return (bh.lane_row() >= bh.lane_col()).where(x.read(), -1e30).pack()

    @bh.kernel(cores=1)
    def mask(g, x):
      rem = g.param("rem", 0, 17)
      return (bh.lane_col() < bh.splat(rem)).where(x.read(), 0.).pack()

    data = np.arange(1, 513, dtype=np.float32).reshape(2, 16, 16)
    got = triangle(bh.Buffer.from_numpy(data, layout=bh.TILED)).numpy(worker=0, raw=True)
    np.testing.assert_array_equal(got, np.where(np.tri(16, dtype=bool), data, -1e30))
    row = data[0, :1]
    x = bh.Buffer.from_numpy(row, layout=bh.TILED)
    for rem in (0, 1, 7, 15, 16):
      with self.subTest(rem=rem):
        np.testing.assert_array_equal(mask(x, rem=rem).numpy(worker=0, raw=True), np.where(np.arange(16) < rem, row, 0.))

  def test_multicast(self):
    @bh.kernel(cores=20)
    def read(g, x):
      group = bh.rect(0, g.core.y, 2, 1, root=(1, g.core.y))
      bias = x[0, 0, :2].multicast(to=g.core.all)
      out = g.dram((20, 5, 2, 16, 16))
      for i in g.loop(5):
        a = x[g.core.y, :, i].multicast(depth=3, to=group)
        out[g.core.id, i] = (a + bias).pack()
      return out

    data = np.arange(10*2*5*256, dtype=np.float32).reshape(10, 2, 5, 16, 16)
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device):
        result = read(bh.Buffer.from_numpy(data, layout=bh.TILED, device=device))
        np.testing.assert_array_equal(result.numpy(raw=True), np.tile(data.swapaxes(1, 2) + data[0, 0, :2], (2, 1, 1, 1, 1)))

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
    @bh.kernel(cores=1)
    def sum_exp(g, x):
      value = x.read().exp().sum().pack()
      result = g.dram(value)
      result[...] = value
      return result

    for n in (100, 101, 112):
      x = np.linspace(-2, 2, n, dtype=np.float32).reshape(1, n)
      got = sum_exp(bh.Buffer.from_numpy(x, tilize=True)).numpy()
      np.testing.assert_allclose(got, np.exp(x).sum(), rtol=2e-5)

  def test_row_stats(self):
    @bh.kernel(cores=1)
    def stats(g, x):
      v = x.read()
      peak = v.max(over=bh.cols)
      weights = (v - peak).exp2()
      out = g.dram(x)
      out[:] = weights.sum(over=bh.cols).pack()
      return out

    data = np.random.default_rng(77).normal(size=(2, 16, 16)).astype(np.float32)
    buf = bh.Buffer.from_numpy(data, shape=bh.Buffer((2, 16, 16), dtypes.f32))
    out = stats(buf)
    ref = np.exp2(data - data.max(-1, keepdims=True)).sum(-1, keepdims=True)
    np.testing.assert_allclose(out.numpy(raw=True), np.broadcast_to(ref, data.shape), rtol=3e-6)

  def test_matmul(self):
    @bh.kernel(cores=1)
    def matmul(g, x, w):
      left, weights = x.read(), w.read()
      k = g.range(x.shape[1])
      acc = (left[:, k] @ weights[k]).sum(k)
      result = g.dram(acc)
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
    from tinybh.compiler.authored import MATH_APPROX

    @bh.kernel(cores=1)
    def unary(g, x, *, name, fast):
      v = x.read()
      out = g.dram(x)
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
          got = unary.specialize(name=name, fast=fast)(buf).numpy(raw=True)
          np.testing.assert_allclose(got, ref(x), rtol=0.06 if fast else 1e-5, atol=0.02 if fast else 1e-6)

  def test_guarded_read(self):
    @bh.kernel(cores=1)
    def blocks(g, x):
      out = g.dram((4, 16, 16))
      for i in g.loop(8):
        with g.when(i % 2 == 0):
          v = x[i].read(depth=2)
          out[i // 2] = v.silu(fast=True).pack()
      return out

    x = np.random.default_rng(3).normal(size=(8, 16, 16)).astype(np.float32)
    got = blocks(bh.Buffer.from_numpy(x, shape=bh.Buffer((8, 16, 16), dtypes.f32))).numpy(raw=True)
    np.testing.assert_allclose(got, x[::2] / (1 + np.exp(-x[::2])), atol=0.02, rtol=0.03)

  def test_swap(self):
    @bh.kernel(cores=1)
    def swap(g, x):
      a, b = (x[i].read() for i in range(2))
      for _, s in g.loop(3, carry=dict(u=a, v=b)): s.next(u=s.v, v=s.u)
      out = g.dram((4, 16, 16))
      for i, value in enumerate((s.u, s.v, a, b)): out[i] = value
      return out

    x = np.arange(512, dtype=np.float32).reshape(2, 16, 16)
    got = swap(bh.Buffer.from_numpy(x, shape=bh.Buffer((2, 16, 16), dtypes.f32))).numpy(raw=True)
    np.testing.assert_array_equal(got, x[[1, 0, 0, 1]])

  def test_collectives_bcast_send_gather(self):
    rng = np.random.default_rng(101)

    @bh.kernel(cores=16)
    def k_bcast_live(g, X):
      Y = g.dram(X)
      x = X[g.core.id].read()
      b = x.multicast()
      Y[g.core.id] = (x + b).pack()
      return Y

    x1 = rng.standard_normal((256, 16)).astype(np.float32)
    y1 = k_bcast_live(bh.Buffer.from_numpy(x1, dtypes.f32, tilize=True).view(16, 1, 16, 16)).view(x1.shape).numpy()
    e1 = (x1.reshape(16, 16, 16) + x1[:16].reshape(1, 16, 16)).reshape(256, 16)
    np.testing.assert_array_equal(y1, e1)

    @bh.kernel(cores=20)
    def k_send_swap(g, X):
      Y = g.dram(X)
      x = X[g.core.id].read()
      p = x.send(to=((g.core.x + 1) % 2, g.core.y))
      Y[g.core.id] = (x - p).pack()
      return Y

    x2 = rng.standard_normal((320, 16)).astype(np.float32)
    y2 = k_send_swap(bh.Buffer.from_numpy(x2, dtypes.f32, tilize=True).view(20, 1, 16, 16)).view(x2.shape).numpy()
    x2r = x2.reshape(2, 10, 16, 16)
    e2 = (x2r - np.concatenate([x2r[1:2], x2r[0:1]], axis=0)).reshape(320, 16)
    np.testing.assert_array_equal(y2, e2)

    @bh.kernel(cores=80)
    def k_gather_ksplit(g, X, W):
      Y = g.dram((1, 10, 16, 16), dtypes.f32)
      a, b = X[0, g.core.x].read(), W[g.core.x, g.core.y].read()
      part = a.matmul(b).pack()
      parts = part.gather(root=(0, g.core.y), at=g.core.x, count=8)
      with g.when(g.core.x == 0):
        k = g.range(8)
        tot = parts[k].sum(k)
        Y[0, g.core.y] = tot.pack()
      return Y

    xa = rng.standard_normal((16, 128)).astype(np.float32)
    wb = rng.standard_normal((128, 160)).astype(np.float32)
    ba, bb = bh.Buffer.from_numpy(xa, dtypes.bf16, tilize=True), bh.Buffer.from_numpy(wb, dtypes.bf16, tilize=True)
    y3 = k_gather_ksplit(ba.view(1, 8, 16, 16), bb.view(8, 10, 16, 16)).view(16, 160).numpy()
    def bf16_f32(u): return (u.astype(np.uint32) << 16).view(np.float32)
    e3 = bf16_f32(ba.numpy()) @ bf16_f32(bb.numpy())
    self.assertLess(float(np.linalg.norm(y3 - e3) / np.linalg.norm(e3)), 1e-3)

  def test_collectives_looped(self):
    @bh.kernel(cores=10)
    def k_loop(g, X):
      Y = g.dram(X)
      for t in g.loop(4):
        x = X[t, g.core.id].read()
        p = x.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))
        parts = p.gather(root=(0, 0), at=g.core.y, count=10)
        k = g.range(10)
        tot = parts[k].sum(k)
        b = tot.pack().multicast()
        Y[t, g.core.id] = (p + b).pack()
      return Y

    x = np.random.default_rng(102).standard_normal((64, 160)).astype(np.float32)
    got = k_loop(bh.Buffer.from_numpy(x, dtypes.f32, tilize=True).view(4, 10, 16, 16)).view(x.shape).numpy()
    xt = x.reshape(4, 16, 10, 16).transpose(0, 2, 1, 3)
    p = np.roll(xt, 1, axis=1)
    want = (p + p.sum(axis=1, keepdims=True)).transpose(0, 2, 1, 3).reshape(64, 160)
    np.testing.assert_array_equal(got, want)

  def test_i32_pack_unpack_scalar(self):
    @bh.kernel(cores=1)
    def k_i32_add(g, x):
      out = g.dram((1, 1, 16), dtypes.i32)
      out[0] = (x.read() + 7).pack(dtypes.i32)
      return out

    vals = np.array([-100000, -42, -7, -1, 0, 1, 7, 127, 99999, -99999, 123456, -123456, 3, -3, 15, -15], dtype=np.int32).reshape(1, 16)
    got = k_i32_add(bh.Buffer.from_numpy(vals, dtypes.i32, shape=bh.Buffer((1, 1, 16), dtypes.i32))).numpy(raw=True).reshape(1, 16)
    np.testing.assert_array_equal(got, vals + 7)

    @bh.kernel(cores=1)
    def k_lookup(g, x, table):
      out = g.dram((1, 1, 16), dtypes.f32)
      idx = x.read().pack(dtypes.i32).scalar(0).clamp(0, 7)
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
      @bh.kernel(cores=1)
      def k_spill(g, a, sentinel):
        out_a = g.dram((nf, 1, 16), dtypes.bf16)
        out_s = g.dram((2, 16, 16), dtypes.bf16)
        a_l1 = a.read().pack(dtypes.bf16)
        s_l1 = sentinel.read()
        out_a[:] = a_l1
        out_s[:] = s_l1
        return out_a, out_s

      ba = bh.Buffer.from_numpy(np.ones((nf, 1, 16), np.float32) * 3.0, dtypes.f32, shape=bh.Buffer((nf, 1, 16), dtypes.f32))
      bs = bh.Buffer.from_numpy(np.ones((2, 16, 16), np.float32) * 7.0, dtypes.bf16, shape=bh.Buffer((2, 16, 16), dtypes.bf16))
      _, os = k_spill(ba, bs)
      got = (os.numpy(raw=True).astype(np.uint32) << 16).view(np.float32)
      np.testing.assert_array_equal(got, np.full((2, 16, 16), 7.0, np.float32))
