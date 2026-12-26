import os
import unittest
from dataclasses import replace

from examples.two_products import four_faces, two_products
from tinybh import (
  Buffer,
  Tile,
  bf16,
  cond,
  core,
  dram,
  dst,
  f32,
  fold,
  fpu,
  kernel,
  loop,
  noc,
  pack,
  shard,
  unpack,
)
from tinybh.autogen import tensix as tt
from tinybh.compiler.hazard import check_words
from tinybh.tools.disasm import disassemble


@kernel(cores=4)
def add(x: Tile[bf16, "n"], y: Tile[bf16, "n"]):  # noqa: F821
  out = dram.alloc(x.shape, f32)
  for i in shard(x.tiles[0]):
    b = unpack.b(noc.read(x[i]))
    a = unpack.a(noc.read(y[i]))
    out[i] = pack(fpu.add(b, a))
  return out


@kernel(cores=4)
def recurrence(x: Tile[f32, 4]):
  v = unpack.dst(noc.read(x[core.id]))
  a, b = fold(core.id, (v, dst.zeros(())), lambda _, a, b: (a + b, a))
  out = dram.alloc((4,), f32)
  out[core.id] = pack(cond(core.id < 2, lambda: a, lambda: b))
  return out


class TestCompiler(unittest.TestCase):
  def test_products(self):
    p = two_products.lower()
    p.check()
    self.assertEqual(p.binary.image, two_products.compile(mm=four_faces).image)
    self.assertEqual([o.arg.release for o in p.ops if o.kind == "FPU"], [1, 3])
    self.assertEqual(len(p.binary.entries), 5)
    text = "\n".join(s["src"] for s in disassemble(p.binary.image))
    for name in ("MVMUL", "UNPACR", "PACR", "FW_STREAM"):
      self.assertIn(name, text)

  def test_bad_tx(self):
    from tinybh import tx

    def early(acc, b, a):
      with tx.math(b, a, update=acc) as t:
        t.emit(tt.MVMUL, dst=t.row(t.out), addr_mod=2, release=3)
      return t.out

    def empty(acc, b, a):
      with tx.math(b, a, update=acc) as t:
        pass
      return t.out

    with self.assertRaisesRegex(ValueError, "early release"):
      two_products.compile(mm=early)
    with self.assertRaisesRegex(ValueError, "empty tx block"):
      two_products.compile(mm=empty)

  def test_sync(self):
    p = two_products.lower(to="place")
    first = next(o for o in p.ops if o.kind == "SYNC")
    with self.assertRaisesRegex(ValueError, "missing SYNC"):
      replace(p, ops=tuple(o for o in p.ops if o is not first)).lower()
    s = p.lower("streams")
    with self.assertRaisesRegex(ValueError, "WAIT"):
      replace(s, streams=tuple(tuple(o for o in stream if o.kind != "WAIT") for stream in s.streams)).lower()

  def test_fold(self):
    calls = []

    @kernel(cores=1)
    def f():
      def step(i, x):
        calls.append(i)
        return fold(5, x, lambda j, y: y + y)

      v = fold(0, dst.zeros((1,)), step)
      out = dram.alloc((1,))
      out[0] = pack(v)
      return out

    p = f.lower(to="trace")
    self.assertEqual(len(calls), 1)
    self.assertEqual(
      [o.kind for o in p.ops if o.kind in ("RANGE", "YIELD", "END")], ["RANGE", "RANGE", "YIELD", "END", "YIELD", "END"]
    )
    p.lower().check()
    self.assertEqual(len(calls), 1)

  def test_shared_init(self):
    @kernel(cores=1)
    def shared(x: Tile[f32, 1]):
      v = unpack.dst(noc.read(x))
      a, b = fold(2, (v[0], v[0]), lambda _, a, b: (a + a, b))
      out = dram.alloc((2,))
      out[0] = pack(a)
      out[1] = pack(b)
      return out

    p = shared.lower(to="place")
    a, b = next(o.dst for o in p.ops if o.kind == "RANGE")
    self.assertNotEqual(p.placement[a.id].at, p.placement[b.id].at)
    p.lower().check()

  def test_captured_zero(self):
    @kernel(cores=1)
    def captured(x: Tile[bf16, 1]):
      v = dst.zeros(())
      out = dram.alloc((2,))
      for i in loop(2):
        tile = noc.read(x[0])
        out[i] = pack(fold(1, v, lambda _, a, tile=tile: fpu.mvmul(a, unpack.b(tile), unpack.a(tile))))
      return out

    p = captured.lower()
    self.assertNotIn("zeroacc", [o.arg.kind for o in p.ops if o.kind == "MAP"])

  def test_invalid_fold(self):
    @kernel(cores=1)
    def bad():
      fold(3, dst.zeros((1,)), lambda i, x: dst.zeros((2,)))

    with self.assertRaisesRegex(TypeError, "YIELD"):
      bad.lower()

  def test_coverage(self):
    for n in (1, 3, 4, 11):
      add.lower(n=n).check()

    @kernel(cores=2)
    def dup(x: Tile[f32, 1]):
      out = dram.alloc(x)
      out[0] = noc.read(x[0])
      return out

    with self.assertRaisesRegex(ValueError, "duplicate"):
      dup.compile()

  def test_dense_shard(self):
    self.assertEqual(len(add.lower(n=1_000_000, to="trace").ops), len(add.lower(n=4, to="trace").ops))

  def test_hazards(self):
    with self.assertRaisesRegex(ValueError, "PACR"):
      check_words([tt.PACR(flush=1)])
    with self.assertRaisesRegex(ValueError, "SFPNOP"):
      check_words([tt.SFPMAD(dest=1), tt.SFPSHFT2(src=1, dest=2, mode=3)])

  def test_exact(self):
    from tinybh.compiler.split import semaphore

    p = two_products.lower(to="streams")
    wait = next(o for s in p.streams for o in s if o.kind == "WAIT" and o.arg.kind == "sem")
    words = semaphore(wait)
    self.assertEqual(p.lower().binary.image, p.replace(wait, *words).lower().binary.image)
    with self.assertRaisesRegex(ValueError, "exact WAIT"):
      p.replace(wait, words[0]).check()

  def test_guarded_ring(self):
    from tinybh import on

    @kernel(cores=1)
    def guarded(x: Tile[f32, 4]):
      out = dram.alloc((2,))
      for i in loop(4):
        with on(i % 2 == 0):
          out[i // 2] = pack(unpack.dst(noc.read(x[i], stages=2)))
      return out

    p = guarded.lower(to="place")
    read = next(o for o in p.ops if o.kind == "COPY")
    slot = p.placement[read.dst[0].id]
    self.assertEqual(slot.size, 2048)
    self.assertEqual(slot.index.arg, 0)
    p.lower().check()
    credit = next(o for o in p.ops if o.kind == "SYNC" and o.arg.credits)
    bad = replace(credit, arg=replace(credit.arg, credits=2))
    with self.assertRaisesRegex(ValueError, "missing SYNC"):
      replace(p, ops=tuple(bad if o is credit else o for o in p.ops)).check()

  def test_scope(self):
    @kernel(cores=1)
    def leak():
      for _ in loop(4):
        v = dst.zeros(())
      pack(v)

    with self.assertRaisesRegex(ValueError, "escapes"):
      leak.lower()

  def test_immutable(self):
    @kernel(cores=1)
    def bad(x: Tile[f32, 1]):
      x[0] = noc.read(x[0])

    with self.assertRaisesRegex(ValueError, "immutable"):
      bad.lower()

  def test_bounds(self):
    @kernel(cores=1)
    def bad(x: Tile[f32, 1]):
      noc.read(x[1])

    with self.assertRaisesRegex(IndexError, "axis 0"):
      bad.lower()

  def test_alias(self):
    from examples.activate import activate

    # Bump-first L1 placement keeps bias, input ring, and output disjoint -> zero alias SYNCs!
    p = activate.lower(n=11, to="place")
    syncs = [o.arg for o in p.ops if o.kind == "SYNC"]
    self.assertFalse(any(s.reason == "alias" for s in syncs))
    self.assertTrue(any(s.credits == 1 for s in syncs))
    # Uneven shard(11) proves exact per-core bounds statically -> zero runtime clamp ops!
    self.assertNotIn("clamp", p.summary())
    maps = [o for o in p.ops if o.kind == "MAP"]
    self.assertEqual(len(maps), 1)
    self.assertEqual(len(maps[0].arg.origins), 3)

    # Off-by-one shard access must still fail statically at trace time.
    @kernel(cores=4)
    def bad_shard(x: Tile[f32, 11]):
      out = dram.alloc(x)
      for i in shard(11):
        out[i] = pack(unpack.dst(noc.read(x[i + 1])))
      return out

    with self.assertRaisesRegex(IndexError, "axis 0"):
      bad_shard.lower()

  def test_approximation(self):
    from tinybh import sfpu

    @kernel(cores=1)
    def fast(x: Tile[f32, 1]):
      out = dram.alloc(x)
      out[:] = pack(sfpu.silu(unpack.dst(noc.read(x)), approx="fast"))
      return out

    p = fast.lower()
    plan = next(o.arg for o in p.ops if o.kind == "MAP")
    self.assertEqual(plan.approx, ("silu_fast",))
    from tinybh.compiler.uop import TX

    self.assertTrue(any(isinstance(w, TX) and w.bind(lambda _: 0).op == tt.TensixOp.SFPLOADMACRO for w in plan.body))

  def test_expression(self):
    from tinybh.compiler.uop import alu, node, val

    x = node("special", (), "id", 0, 31)
    self.assertIs(alu("select", 0, x, 1), val(1))
    self.assertIs(alu("select", 1, x, 1), x)
    self.assertIs(x + 1, x + 1)
    self.assertEqual((x % 3).vmax, 2)
    self.assertNotIn("select", add.lower(n=12, to="trace").summary())

  def test_raw(self):
    from tinybh.compiler import FiveStreams

    s = FiveStreams()
    s.brisc.fw.drain()
    s.math.tx(tt.ZEROACC(mode=1, fp32=1), tt.SEMPOST(sems=1))
    s.pack.tx(tt.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=1))
    program = s.compile(cores=1, name="raw")
    text = "\n".join(x["src"] for x in disassemble(program.image))
    self.assertIn("STALLWAIT", text)
    self.assertIn("SEMGET", text)
    with self.assertRaisesRegex(ValueError, "only TRISCs"):
      s.brisc.tx(tt.NOP())

  def test_lanes(self):
    from tinybh import sfpu
    from tinybh.compiler import lregs as lr

    @kernel(cores=1)
    def custom(x: Tile[f32, 1]):
      out = dram.alloc(x)
      out[:] = pack(sfpu.map(lambda v: lr.where(lr.lane() < 4, v, 0.0), unpack.dst(noc.read(x))))
      return out

    p = custom.lower()
    self.assertIsNotNone(next(o.arg.repeat[2] for o in p.ops if o.kind == "MAP"))

  def test_custom_tx_and_stream_replace(self):
    from tinybh import tx
    from tinybh.autogen import cfg

    def custom_lofi(acc, b, a):
      with tx.math(b, a, update=acc) as t:
        t.cfg(cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_clear=1))
        for k in range(4):
          t.emit(tt.MVMUL, dst=t.row(t.out) + 16 * k, addr_mod=2, release=t.release if k == 3 else 0)
      return t.out

    p = two_products.lower(mm=custom_lofi)
    p.check()
    self.assertTrue(all(o.arg.custom for o in p.ops if o.kind == "TX"))

    # Out-of-bounds t.row(t.out) + 64 on a 4-face alloc must fail (for both MVMUL and SFPU!).
    def oob_mvmul(acc, b, a):
      with tx.math(b, a, update=acc) as t:
        t.emit(tt.MVMUL, dst=t.row(t.out) + 64, addr_mod=2, release=t.release)
      return t.out

    with self.assertRaisesRegex(ValueError, "outside"):
      two_products.compile(mm=oob_mvmul)

    @kernel(cores=1)
    def oob_sfpu(x: Tile[f32, 1]):
      v = unpack.dst(noc.read(x[0]))
      with tx.math(v, out=Tile[f32]) as t:
        t.emit(tt.SFPSTORE, lreg=0, format=tt.SfpuFormat.FP32, addr=t.row(t.out) + 16)
      out = dram.alloc(x)
      out[0] = pack(t.out)
      return out

    with self.assertRaisesRegex(ValueError, "outside"):
      oob_sfpu.lower()

    # Post-split streams.replace on a TRISC compute op.
    s = two_products.lower(to="streams")
    fpu_op = next(o for o in s.streams[3] if o.kind == "FPU")
    edited = s.replace(fpu_op, tt.MVMUL(dst=0, addr_mod=2, release=1))
    edited.check()
    self.assertIn("tt.MVMUL", disassemble(edited.lower().binary.image)[4]["src"])

  def test_tx_dsl_all_three_triscs_and_hazards(self):
    from tinybh import tx
    from tinybh.autogen import cfg

    @kernel(cores=1)
    def all_raw(x: Tile[f32, 1], w: Tile[bf16, 1]):
      d = unpack.dst(noc.read(x[0]))
      # Raw SFPU omitting SFPNOP: Scoreboard inserts it automatically without failing Stage 2!
      with tx.math(d, out=Tile[f32]) as t:
        t.emit(tt.SFPLOAD, lreg=0, format=tt.SfpuFormat.FP32, addr=t.row(d))
        t.emit(tt.SFPMAD, a=0, b=0, c=9, dest=0, mode=0)
        t.emit(tt.SFPSHFT2, src=0, dest=1, mode=3)
        t.emit(tt.SFPSTORE, lreg=1, format=tt.SfpuFormat.FP32, addr=t.row(t.out))
      d2 = t.out
      # Raw MOVD2B (Dst -> SrcB, zero L1 round-trip!) + explicit STALLWAIT (no duplicate STALLWAIT!).
      with tx.math(d2, out=Tile[bf16], space="B") as t:
        t.emit(tt.STALLWAIT, stall=tt.Stall.THREAD, wait=tt.Wait.SFPU)
        t.emit(tt.MOVD2B, src=t.row(d2), dst=0)
      b = t.out
      # Raw unpack into SrcA.
      wl = noc.read(w[0])
      with tx.unpack(wl, space="A") as t:
        up = cfg.UNPACK[t.unit]
        t.cfg(up.x_dim(256), up.z_dim(1))
        t.base(up.base_addr[0], wl)
        t.emit(tt.SETADCZW, counters=tt.Adc.UNPACK0, mask=15)
        t.emit(tt.UNPACR, unpacker=t.unit, per_ctx=1, set_dvalid=1, last=1)
      a = t.out
      res = fpu.mvmul(dst.zeros(()), b, a)
      out = dram.alloc(Tile[f32, 1])
      with tx.pack(res, dtype=f32) as t:
        pc = cfg.PACK.ctx[0]
        t.cfg(pc.out_fmt(cfg.DF.FLOAT32))
        t.base(pc.l1_dest_addr, t.out)
        t.emit(tt.SETADCZW, counters=tt.Adc.PACK, mask=5, ch0_z=t.dst_z(res))
        t.emit(tt.PACR, rows=15, addr_mod=1, last=1)
      out[0] = t.out
      return out

    prog = all_raw.lower()
    prog.check()
    tabs = {t["name"].split()[0]: t["src"] for t in disassemble(prog.binary.image)}
    self.assertIn("UNPACR", tabs["TRISC0"])
    self.assertIn("MOVD2B", tabs["TRISC1"])
    self.assertIn("SFPNOP", tabs["TRISC1"])
    self.assertIn("MVMUL", tabs["TRISC1"])
    self.assertIn("PACR", tabs["TRISC2"])
    # Explicit STALLWAIT must not produce two identical consecutive STALLWAITs!
    trisc1_lines = [l.strip() for l in tabs["TRISC1"].splitlines() if "STALLWAIT" in l]
    self.assertFalse(any(a == b for a, b in zip(trisc1_lines, trisc1_lines[1:])))

    # Safety checks still catch wrong CFG owner and missing DValid on raw unpack!
    @kernel(cores=1)
    def bad_owner(x: Tile[f32, 1]):
      d = unpack.dst(noc.read(x[0]))
      with tx.math(d, out=Tile[f32]) as t:
        t.cfg(cfg.PACK.read_32b(1))
        t.emit(tt.ZEROACC, mode=1, fp32=1)
      out = dram.alloc(x)
      out[0] = pack(t.out)
      return out

    with self.assertRaisesRegex(ValueError, "wrong owner"):
      bad_owner.lower()

    @kernel(cores=1)
    def missing_dvalid(x: Tile[bf16, 1]):
      xl = noc.read(x[0])
      with tx.unpack(xl, space="A") as t:
        t.emit(tt.UNPACR, unpacker=0, per_ctx=1, set_dvalid=0, last=1)
      out = dram.alloc(Tile[f32, 1])
      out[0] = pack(fpu.mvmul(dst.zeros(()), unpack.b(xl), t.out))
      return out

    with self.assertRaisesRegex(ValueError, "DValid"):
      missing_dvalid.lower()

  def test_correctness_regressions(self):
    from tinybh import i32, on
    from tinybh.compiler.uop import node

    # 1. clamp on disjoint range [5, 9] -> [0, 3] must collapse to const 3, never inverted [5, 3].
    v = node("special", (), "id", 5, 9)
    c = v.clamp(0, 3)
    self.assertEqual((c.vmin, c.vmax), (3, 3))

    # 2. _prove_bounds must NOT skip middle iteration i == 1 under an IF conditional.
    @kernel(cores=1)
    def bad_cond_loop(x: Tile[f32, 2]):
      out = dram.alloc(Tile[f32, 1])
      for i in loop(3):
        with on(i == 1):
          noc.read(x[i + 1])  # i=1 -> x[2] is OOB!
      out[0] = pack(unpack.dst(noc.read(x[0])))
      return out

    with self.assertRaisesRegex(IndexError, "axis 0"):
      bad_cond_loop.lower()

    # 3. Dynamic runtime Param write into a fresh 2-tile output must NOT pass coverage.
    @kernel(cores=1)
    def bad_dyn_out(x: Tile[f32, 1], pos: i32[0:2]):
      out = dram.alloc(Tile[f32, 2])
      out[pos] = pack(unpack.dst(noc.read(x[0])))
      return out

    with self.assertRaisesRegex(ValueError, "dynamic output write"):
      bad_dyn_out.lower()

  def test_param_and_core_coords(self):
    from tinybh import Param, i32

    @kernel(cores=4)
    def indexed(x: Tile[f32, "n"], pos: i32[0:"n"]):  # noqa: F821
      out = dram.alloc(Tile[f32, 4])
      out[core.id] = pack(unpack.dst(noc.read(x[pos])))
      return out

    p1 = indexed.lower(n=16)
    p2 = indexed.lower(n=16, pos=Param("pos", "i"))
    p3 = indexed.lower(n=16, pos=7)
    self.assertEqual(p1.binary.image, p2.binary.image)
    self.assertEqual(p1.binary.image, p3.binary.image)
    self.assertEqual(p1.params, (("pos", 0, 15),))
    # Bounded Param needs zero device-side clamp!
    self.assertNotIn("clamp", p1.summary())
    brisc_src = disassemble(p1.binary.image)[1]["src"]
    self.assertIn("16(s0)", brisc_src)  # 2 buffers (16 B) -> pos at +16(s0)

    # Also verify core.x / core.y load directly from firmware CORE_X / CORE_Y.
    @kernel(cores=4)
    def coords(x: Tile[f32, 24]):
      out = dram.alloc(Tile[f32, 4])
      out[core.id] = pack(unpack.dst(noc.read(x[core.x + core.y])))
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
    from examples.activate import activate
    from examples.online_softmax import online_softmax

    p = activate.lower(n=11)
    tabs = {t["name"].split()[0]: t["src"] for t in disassemble(p.binary.image)}
    # TRISC1 hoists REPLAY recording before the loop and emits MOP inside the loop.
    trisc1 = tabs["TRISC1"]
    loop_body = trisc1.split("                      L_")[1]
    self.assertIn("tt.MOP", loop_body)
    self.assertNotIn("record=1", loop_body)
    # BRISC issues async FW_STREAM inside the loop without blocking FW_WAIT(0) (drain is after loop exit).
    brisc_loop = tabs["BRISC"].split("                      L_")[1].split("                    L_")[0]
    self.assertIn("call FW_STREAM", brisc_loop)
    self.assertIn("# wait cb_ctrl", brisc_loop)
    self.assertNotIn("# drain NoC", brisc_loop)
    # Multi-SFPU kernel safely re-records replay buffer without exhausting slots.
    p_soft = online_softmax.lower(n=8)
    p_soft.check()
    self.assertGreaterEqual(disassemble(p_soft.binary.image)[4]["src"].count("tt.MOP"), 2)


@unittest.skipUnless(os.getenv("TT_TEST_DEVICE"), "requires a locked device")
class TestSilicon(unittest.TestCase):
  def test_add(self):
    import numpy as np

    for n in (3, 11):
      a, b = np.random.default_rng(1).integers(-8, 8, (2, n, 16, 16)).astype(np.float32)
      args = [Buffer.from_numpy(x, shape=Tile[bf16, n]) for x in (a, b)]
      np.testing.assert_array_equal(add(*args).numpy(raw=True), a + b)

  def test_products(self):
    import numpy as np

    x = np.arange(128, dtype=np.float32).reshape(8, 1, 16) % 5 - 2
    w = np.random.default_rng(2).integers(-4, 5, (2, 8, 4, 16, 16)).astype(np.float32)
    from tinybh import TILED

    (local,) = Buffer.shard_l1(Buffer.from_numpy(x, bf16, layout=TILED), [0], lambda rank, x, y: () if x == y == 0 else None)
    weights = Buffer.from_numpy(w, bf16, layout=TILED)
    result = two_products(local, weights).numpy(raw=True)
    np.testing.assert_array_equal(result, np.einsum("kri,pkcij->pcrj", x, w))

  def test_jit(self):
    import numpy as np

    from tinybh import jit

    step = jit(lambda x, y: add(x, y))
    for i in (1, 7):
      a = np.full((3, 16, 16), i, dtype=np.float32)
      b = np.full_like(a, 2 * i)
      args = [Buffer.from_numpy(x, shape=Tile[bf16, 3]) for x in (a, b)]
      np.testing.assert_array_equal(step(*args).numpy(raw=True), a + b)
    self.assertEqual(len(step.cache), 1)

  def test_recurrence(self):
    import numpy as np

    x = np.arange(1024, dtype=np.float32).reshape(4, 16, 16)
    out = recurrence(Buffer.from_numpy(x, shape=Tile[f32, 4]))
    np.testing.assert_array_equal(out.numpy(raw=True), x * np.array([1, 1, 1, 2])[:, None, None])

  def test_activate(self):
    import numpy as np

    from examples.activate import activate

    a = np.random.default_rng(2).integers(-8, 8, (11, 16, 16)).astype(np.float32)
    b = np.random.default_rng(3).normal(size=(1, 16, 16)).astype(np.float32)
    x = Buffer.from_numpy(a, shape=Tile[bf16, 11])
    bias = Buffer.from_numpy(b, shape=Tile[f32])
    got = activate(x, bias).numpy(raw=True)
    np.testing.assert_allclose(
      (got.astype(np.uint32) << 16).view(np.float32), (a + b) / (1 + np.exp(-a - b)), rtol=0.005, atol=1e-6
    )

  def test_sum_exp(self):
    import numpy as np

    from examples.activate import sum_exp

    for n in (100, 101, 112):
      x = np.linspace(-2, 2, n, dtype=np.float32).reshape(1, n)
      got = sum_exp(Buffer.from_numpy(x, face=1, tilize=True)).numpy()
      np.testing.assert_allclose(got, np.exp(x).sum(), rtol=2e-5)

  def test_row_stats(self):
    import numpy as np

    from tinybh import sfpu

    @kernel(cores=1)
    def stats(x):
      v = unpack.dst(noc.read(x))
      peak = sfpu.row_max(v)
      weights = sfpu.exp2(v - peak)
      out = dram.alloc(x)
      out[:] = pack(sfpu.row_sum(weights))
      return out

    data = np.random.default_rng(77).normal(size=(2, 16, 16)).astype(np.float32)
    buf = Buffer.from_numpy(data, shape=Tile[f32, 2])
    out = stats(buf)
    ref = np.exp2(data - data.max(-1, keepdims=True)).sum(-1, keepdims=True)
    np.testing.assert_allclose(out.numpy(raw=True), np.broadcast_to(ref, data.shape), rtol=3e-6)

  def test_matmul(self):
    import numpy as np

    from examples.fold_matmul import matmul

    rng = np.random.default_rng(13)
    for k in (16, 48, 128):
      x, w = (rng.integers(-4, 5, shape).astype(np.float32) for shape in ((64, k), (k, 64)))
      got = matmul(*(Buffer.from_numpy(a, bf16, tilize=True) for a in (x, w)))
      np.testing.assert_array_equal(got.numpy(), x @ w)

  def test_online_softmax(self):
    import numpy as np

    from examples.online_softmax import online_softmax

    scores, values = np.random.default_rng(42).normal(size=(2, 5, 16, 16)).astype(np.float32)
    init = np.full((1, 16, 16), -1e5, dtype=np.float32)
    args = [Buffer.from_numpy(x, shape=Tile[f32, len(x)]) for x in (scores, values, init)]
    got = online_softmax(*args).numpy(raw=True)
    peak = scores.max((0, 2), keepdims=True)
    probs = np.exp2(scores - peak)
    want = np.concatenate((peak, probs.sum((0, 2), keepdims=True), (probs * values).sum((0, 2), keepdims=True)))
    np.testing.assert_allclose(got, np.broadcast_to(want, got.shape), rtol=5e-6, atol=2e-6)

  def test_attention(self):
    import numpy as np

    from examples.online_softmax import attention

    rng = np.random.default_rng(73)
    q, kt, v = [rng.integers(-4, 5, (n, 16, 16)).astype(np.float32) / 4 for n in (1, 5, 5)]
    args = [Buffer.from_numpy(x, shape=Tile[bf16, len(x)]) for x in (q, kt, v)]
    init = Buffer.from_numpy(np.full_like(q, -1e5), shape=Tile[f32])
    got = attention(*args, init).numpy(raw=True)
    scores = q @ kt
    probs = np.exp2(scores - scores.max((0, 2), keepdims=True))
    want = (probs @ v).sum(0, keepdims=True) / probs.sum((0, 2), keepdims=True)
    np.testing.assert_allclose(got, want, atol=6e-4)

  def test_math(self):
    import numpy as np

    from tinybh import sfpu

    @kernel(cores=1)
    def unary(x, *, fn):
      v = unpack.dst(noc.read(x))
      out = dram.alloc(x)
      out[:] = pack(fn(v))
      return out

    x = np.linspace(0.125, 3, 256, dtype=np.float32).reshape(1, 16, 16)
    buf = Buffer.from_numpy(x, shape=Tile[f32, 1])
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
        if not hasattr(sfpu, name + suffix):
          continue
        with self.subTest(name=name + suffix):
          got = unary(buf, fn=getattr(sfpu, name + suffix)).numpy(raw=True)
          np.testing.assert_allclose(got, ref(x), rtol=0.06 if suffix else 1e-5, atol=0.02 if suffix else 1e-6)

  def test_guarded_read(self):
    import numpy as np

    from tinybh import on, sfpu

    @kernel(cores=1)
    def blocks(x: Tile[f32, 8]):
      out = dram.alloc((4,))
      for i in loop(8):
        with on(i % 2 == 0):
          v = unpack.dst(noc.read(x[i], stages=2))
          out[i // 2] = pack(sfpu.silu(v, approx="fast"))
      return out

    x = np.random.default_rng(3).normal(size=(8, 16, 16)).astype(np.float32)
    got = blocks(Buffer.from_numpy(x, shape=Tile[f32, 8])).numpy(raw=True)
    np.testing.assert_allclose(got, x[::2] / (1 + np.exp(-x[::2])), atol=0.02, rtol=0.03)

  def test_swap(self):
    import numpy as np

    @kernel(cores=1)
    def swap(x: Tile[f32, 2]):
      a, b = (unpack.dst(noc.read(x[i])) for i in range(2))
      u, v = fold(3, (a, b), lambda _, i, j: (j, i))
      out = dram.alloc((4,))
      out[0] = pack(u)
      out[1] = pack(v)
      out[2] = pack(a)
      out[3] = pack(b)
      return out

    x = np.arange(512, dtype=np.float32).reshape(2, 16, 16)
    got = swap(Buffer.from_numpy(x, shape=Tile[f32, 2])).numpy(raw=True)
    np.testing.assert_array_equal(got, x[[1, 0, 0, 1]])
