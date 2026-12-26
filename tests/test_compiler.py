import os
import unittest
from dataclasses import replace

from examples.two_products import two_products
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
    self.assertEqual([o.arg.release for o in p.ops if o.kind == "FPU"], [1, 3])
    self.assertEqual(len(p.binary.entries), 5)
    text = "\n".join(s["src"] for s in disassemble(p.binary.image))
    for name in ("MVMUL", "UNPACR", "PACR", "FW_STREAM"):
      self.assertIn(name, text)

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

  def test_raw_kernel_ten_and_noc(self):
    from tinybh import raw_kernel

    @raw_kernel(cores=1)
    def manual_demo(iters=2):
      with brisc:
        read(arg=0, to=0x16000, nbytes=512)
        signal(0x50A0, 1)

      with unpack:
        wait(0x50A0, 1)
        cfg(UNPACK[0].base_addr[0](0x16000 // 16 - 1))
        SETADCZW(counters="UNPACK0", mask=15)
        UNPACR(unpacker=0, per_ctx=1, set_dvalid=1, last=1)

      with math:
        for _ in loop(iters):
          # Explicit STALLWAIT must not duplicate; omitted SFPNOP is inserted automatically by Scoreboard.
          ZEROACC(mode=1, fp32=1)
          STALLWAIT(stall="THREAD", wait="MATH")
          SFPMAD(a=0, b=0, c=9, dest=0, mode=0)
          SFPSHFT2(src=0, dest=1, mode=3)
        SEMPOST(sems=1)

      with pack:
        SEMWAIT(stall=Stall.THREAD, sems=1, cond=SemWait.STALL_ON_ZERO)
        SEMGET(sems=1)
        signal(0x50A8, 1)

      with ncrisc:
        wait(0x50A8, 1)
        write(src=0x16200, arg=1, nbytes=512)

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
    # Explicit STALLWAIT must not produce two identical consecutive STALLWAITs!
    stalls = [l.strip() for l in tabs["TRISC1"].splitlines() if "STALLWAIT" in l]
    self.assertFalse(any(a == b for a, b in zip(stalls, stalls[1:])))

    @raw_kernel(cores=1)
    def bad_brisc_ten():
      brisc.NOP()

    @raw_kernel(cores=1)
    def bad_math_read():
      math.read(arg=0, to=0x16000, nbytes=512)

    @raw_kernel(cores=1)
    def bad_outside_with():
      NOP()

    with self.assertRaisesRegex(ValueError, "only TRISCs"):
      bad_brisc_ten.compile()
    with self.assertRaisesRegex(ValueError, "only BRISC/NCRISC"):
      bad_math_read.compile()
    with self.assertRaisesRegex(RuntimeError, "with brisc"):
      bad_outside_with.compile()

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
    brisc_loop = tabs["BRISC"].split("                      L_")[1].split("# loop while")[0]
    self.assertIn("call FW_STREAM", brisc_loop)
    self.assertIn("# wait cb_ctrl", brisc_loop)
    self.assertNotIn("# drain NoC", brisc_loop)
    # Multi-SFPU kernel safely re-records replay buffer without exhausting slots.
    p_soft = online_softmax.lower(n=8)
    p_soft.check()
    self.assertGreaterEqual(disassemble(p_soft.binary.image)[4]["src"].count("tt.MOP"), 2)


@unittest.skipUnless(os.getenv("TT_TEST_DEVICE"), "requires a locked device")
class TestSilicon(unittest.TestCase):
  def test_multicast(self):
    import numpy as np

    from tinybh import TILED, all_cores, coord, rect

    @kernel(cores=20)
    def read(x):
      group = rect(0, core.y, 2, 1, root=coord(1, core.y))
      bias = noc.read(x[0, 0, :2], multicast=all_cores())
      out = dram.alloc((20, 5, 2))
      for i in loop(5):
        a = noc.read(x[core.y, :, i], multicast=group, stages=3)
        out[core.id, i] = pack(unpack.dst(a) + unpack.dst(bias))
      return out

    data = np.arange(10*2*5*256, dtype=np.float32).reshape(10, 2, 5, 16, 16)
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device):
        result = read(Buffer.from_numpy(data, layout=TILED, device=device))
        np.testing.assert_array_equal(result.numpy(raw=True), np.tile(data.swapaxes(1, 2) + data[0, 0, :2], (2, 1, 1, 1, 1)))

  def test_gdn(self):
    from examples.gdn import check

    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device):
        check(device)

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

  def test_collectives_bcast_send_gather(self):
    import numpy as np

    from tinybh import all_cores, on

    rng = np.random.default_rng(101)

    @kernel(cores=16)
    def k_bcast_live(X: Tile[f32, "N", "M"]):
      Y = dram.alloc(X)
      x = noc.read(X[core.id])
      b = noc.broadcast(x, group=all_cores(root=(0, 0)))
      noc.write(pack(unpack.dst(x) + unpack.dst(b)), to=Y[core.id])
      return Y

    x1 = rng.standard_normal((256, 16)).astype(np.float32)
    y1 = k_bcast_live(Buffer.from_numpy(x1, f32, tilize=True)).numpy()
    e1 = (x1.reshape(16, 16, 16) + x1[:16].reshape(1, 16, 16)).reshape(256, 16)
    np.testing.assert_array_equal(y1, e1)

    @kernel(cores=20)
    def k_send_swap(X: Tile[f32, "N", "M"]):
      Y = dram.alloc(X)
      x = noc.read(X[core.id])
      p = noc.send(x, peer=((core.x + 1) % 2, core.y))
      noc.write(pack(unpack.dst(x) - unpack.dst(p)), to=Y[core.id])
      return Y

    x2 = rng.standard_normal((320, 16)).astype(np.float32)
    y2 = k_send_swap(Buffer.from_numpy(x2, f32, tilize=True)).numpy()
    x2r = x2.reshape(2, 10, 16, 16)
    e2 = (x2r - np.concatenate([x2r[1:2], x2r[0:1]], axis=0)).reshape(320, 16)
    np.testing.assert_array_equal(y2, e2)

    @kernel(cores=80)
    def k_gather_ksplit(X: Tile[bf16, "M", "K"], W: Tile[bf16, "K", "N"]):
      Y = dram.alloc((1, 10), f32)
      a, b = noc.read(X[0, core.x]), noc.read(W[core.x, core.y])
      part = pack(fpu.mvmul(dst.zeros((), f32), unpack.b(a), unpack.a(b)))
      g = noc.gather(part, root=(0, core.y), at=core.x, count=8)
      with on(core.x == 0):
        tot = fold(8, dst.zeros((), f32), lambda k, acc: acc + unpack.dst(g[k]))
        noc.write(pack(tot), to=Y[0, core.y])
      return Y

    xa = rng.standard_normal((16, 128)).astype(np.float32)
    wb = rng.standard_normal((128, 160)).astype(np.float32)
    ba, bb = Buffer.from_numpy(xa, bf16, tilize=True), Buffer.from_numpy(wb, bf16, tilize=True)
    y3 = k_gather_ksplit(ba, bb).numpy()
    bf16_f32 = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
    e3 = bf16_f32(ba.numpy()) @ bf16_f32(bb.numpy())
    self.assertLess(float(np.linalg.norm(y3 - e3) / np.linalg.norm(e3)), 1e-3)

  def test_collectives_looped(self):
    import numpy as np

    from tinybh import all_cores

    @kernel(cores=10)
    def k_loop(X: Tile[f32, "T", "C"]):
      Y = dram.alloc(X)
      for t in loop(4):
        x = noc.read(X[t, core.id])
        p = noc.send(x, peer=(0, (core.y + 1) % 10), from_peer=(0, (core.y + 9) % 10))
        g = noc.gather(p, root=(0, 0), at=core.y, count=10)
        tot = pack(fold(10, dst.zeros((), f32), lambda k, acc: acc + unpack.dst(g[k])))
        b = noc.broadcast(tot, group=all_cores(root=(0, 0)))
        noc.write(pack(unpack.dst(p) + unpack.dst(b)), to=Y[t, core.id])
      return Y

    x = np.random.default_rng(102).standard_normal((64, 160)).astype(np.float32)
    got = k_loop(Buffer.from_numpy(x, f32, tilize=True)).numpy()
    xt = x.reshape(4, 16, 10, 16).transpose(0, 2, 1, 3)
    p = np.roll(xt, 1, axis=1)
    want = (p + p.sum(axis=1, keepdims=True)).transpose(0, 2, 1, 3).reshape(64, 160)
    np.testing.assert_array_equal(got, want)

  def test_i32_pack_unpack_scalar(self):
    import numpy as np

    from tinybh import Row, i32, scalar, sfpu

    @kernel(cores=1)
    def k_i32_add(x: Row[i32]):
      out = dram.alloc((1,), i32, face=1)
      out[0] = pack(sfpu.map(lambda a: a + 7, unpack.dst(noc.read(x))), dtype=i32)
      return out

    vals = np.array([-100000, -42, -7, -1, 0, 1, 7, 127, 99999, -99999, 123456, -123456, 3, -3, 15, -15], dtype=np.int32).reshape(1, 16)
    got = k_i32_add(Buffer.from_numpy(vals, i32, shape=Row[i32])).numpy(raw=True).reshape(1, 16)
    np.testing.assert_array_equal(got, vals + 7)

    @kernel(cores=1)
    def k_lookup(x: Row[f32], table: Row[f32, 8]):
      out = dram.alloc((1,), f32, face=1)
      idx = scalar(pack(unpack.dst(noc.read(x)), dtype=i32), 0, clamp=(0, 7))
      out[0] = noc.read(table[idx])
      return out

    tab = np.arange(8 * 16, dtype=np.float32).reshape(8, 1, 16)
    for idx_f in (0.0, 3.7, 7.0, -2.0, 99.0):
      xf = np.full((1, 16), idx_f, dtype=np.float32)
      got2 = k_lookup(Buffer.from_numpy(xf, f32, shape=Row[f32]), Buffer.from_numpy(tab, f32, shape=Row[f32, 8])).numpy(raw=True)
      np.testing.assert_array_equal(got2.reshape(1, 16), tab[min(max(int(idx_f), 0), 7)])

  def test_pacr_odd_bf16_row_no_l1_spill(self):
    import numpy as np

    from tinybh import Row

    # Regression test: Blackhole PACR(f32->bf16) writes 64-byte L1 beats; odd Row[bf16] must not clobber adjacent L1 slots.
    for nf in (1, 3):
      @kernel(cores=1)
      def k_spill(a: Row[f32, nf], sentinel: Tile[bf16, 2]):
        out_a = dram.alloc((nf,), bf16, face=1)
        out_s = dram.alloc((2,), bf16)
        a_l1 = pack(unpack.dst(noc.read(a)), dtype=bf16)
        s_l1 = noc.read(sentinel)
        out_a[:] = a_l1
        out_s[:] = s_l1
        return out_a, out_s

      ba = Buffer.from_numpy(np.ones((nf, 1, 16), np.float32) * 3.0, f32, shape=Row[f32, nf])
      bs = Buffer.from_numpy(np.ones((2, 16, 16), np.float32) * 7.0, bf16, shape=Tile[bf16, 2])
      _, os = k_spill(ba, bs)
      got = (os.numpy(raw=True).astype(np.uint32) << 16).view(np.float32)
      np.testing.assert_array_equal(got, np.full((2, 16, 16), 7.0, np.float32))
