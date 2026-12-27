import itertools
import unittest

import tinybh as bh
from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt
from tinybh.compiler.uop import MATH, PACK, UNPACK

from benchmarks import roofline as roof


def tx(code):
  return [tt.decode(tt.outline(w)) for ins in code for w in ins.words if w & 3 != 3]


def inner_loop(code):
  # The first backward branch closes the innermost loop of these kernels.
  end = next(i for i, ins in enumerate(code) if ins.op == "blt")
  start = next(i for i, ins in enumerate(code[:end]) if ins.op == "label" and ins.label == code[end].label)
  return code[start + 1:end]


def mop_config(code):
  regs, words = {}, []
  for ins in code:
    if ins.op == "li":
      regs[ins.rd] = ins.imm
    elif ins.rd is not None:
      regs.pop(ins.rd, None)
    if ins.op == "sw" and regs.get(ins.rs1) == cfg.MOP_CFG:
      words.append((ins.imm, regs[ins.rs2]))
  assert [off for off, _ in words] == list(range(0, 36, 4)), words
  return [v for _, v in words]


class TestRooflineCodegen(unittest.TestCase):
  def test_unpack_and_add(self):
    for dtype in (bh.f32, bh.i32, bh.u32, bh.bf16, bh.f16, bh.fp8e4m3, bh.bfp4, bh.bfp8):
      with self.subTest(dtype=dtype):
        p = roof.reload.lower(bh.L1[bh.Tile[dtype, 4]], trips=8192, fn=bh.unpack.dst)
        direct = dtype in (bh.f32, bh.i32, bh.u32)
        body = tx(inner_loop(p.assembly[UNPACK]))
        self.assertFalse(any(w.writes_cfg for w in body))
        self.assertEqual([w.set_dvalid for w in body if w.op == roof.O.UNPACR], [int(not direct)])
        if direct:
          self.assertFalse(tx(p.assembly[MATH]))
        else:
          code = p.assembly[MATH]
          math = tx(inner_loop(code))
          if dtype in (bh.f16, bh.fp8e4m3):
            self.assertEqual([w.addr_mod for w in math if w.op == roof.O.MOVA2D], [1] * 7 + [2])
            self.assertIn(tt.SETRWC(release=1), math)
            self.assertIn(tt.MOP(template=1), math)  # SFPU exponent correction.
          else:
            self.assertEqual(math, [tt.MOP(template=1)])
            outer, inner, _, release, _, move, _, last, other = mop_config(code)
            self.assertEqual((outer, inner), (1, 8))
            self.assertEqual(release, tt.SETRWC(release=1))
            self.assertEqual(move, tt.MOVA2D(rows=2, addr_mod=1))
            self.assertEqual(last, tt.MOVA2D(rows=2, addr_mod=2))
            self.assertEqual(other, last)
    p = roof.reload.lower(bh.L1[bh.Tile[bh.bf16, 8]], trips=8192, fn=lambda a: bh.fpu.add(bh.unpack.b(a[:4]), bh.unpack.a(a[4:])))
    self.assertEqual(tx(inner_loop(p.assembly[MATH])), [tt.MOP(template=1)])
    self.assertEqual(mop_config(p.assembly[MATH])[2], tt.replay_exec(7))
    self.assertEqual(mop_config(p.assembly[MATH])[5], tt.ELWADD(addr_mod=2, release=3))
    self.assertEqual([w for w in tx(p.assembly[MATH]) if w.op == roof.O.ELWADD][:7], [tt.ELWADD(addr_mod=1)] * 7)
    self.assertFalse(any(w.op == roof.O.SETC16 and w.word == cfg.ADDR_MOD[6].dst_incr.word for w in tx(p.assembly[MATH])))

  def test_matrix_phases(self):
    for m, n, height, phases in itertools.product(range(1, 5), range(1, 5), (1, 2, 8, 16), range(1, 5)):
      with self.subTest(m=m, n=n, height=height, phases=phases):
        p = roof.matmul.lower(bh.L1[bh.Tile[bh.bf16, m]].replace(face=height), bh.L1[bh.Tile[bh.bf16, n]], trips=17, fidelity=phases)
        code = p.assembly[MATH]
        words = tx(code)
        self.assertEqual(sum(w.op == roof.O.MOP for w in words), 1)
        self.assertFalse(any(i.op == "blt" for i in code))
        outer, inner, _, _, _, loop, second, last, other = mop_config(code)
        self.assertEqual((outer, inner), (17, phases))
        # 4 advances eight rows, 5 changes SrcA face, 3 changes SrcB face.
        row = ([4, 5] if height == 16 else [5]) * n
        row[-1] = 3
        mods = (row * m)[:-1]
        self.assertEqual([w for w in words if w.op == roof.O.MVMUL], [tt.MVMUL(addr_mod=i) for i in mods])
        self.assertEqual([w.length for w in words if w.op == roof.O.REPLAY and w.record], [len(mods)] if mods else [])
        if mods:
          self.assertEqual(loop, tt.replay_exec(len(mods)))
        if phases > 1:
          self.assertEqual(second if mods else loop, tt.MVMUL(addr_mod=6))
        self.assertEqual(last, tt.MVMUL(addr_mod=2, release=3))
        self.assertEqual(other, last)

  def test_reuse_after_sfpu(self):
    @bh.kernel(cores=roof.WORKERS)
    def reuse(a, b):
      def step(_, acc):
        return bh.fpu.mvmul(acc, bh.unpack.b(a), bh.unpack.a(b))

      product = bh.fold(11, bh.dst.zeros((1, 1)), step)
      return bh.pack(bh.fold(11, -product, step))

    # A one-face negate runs inline, leaving the first matrix MOP resident.
    tile = bh.L1[bh.Tile[bh.bf16, 1]]
    words = tx(reuse.lower(tile, tile).assembly[MATH])
    self.assertEqual(sum(w.op == roof.O.REPLAY and w.record for w in words), 1)
    first, second = [i for i, w in enumerate(words) if w.op == roof.O.MOP]
    store = max(i for i, w in enumerate(words) if w.op == roof.O.SFPSTORE)
    self.assertLess(first, store)
    self.assertIn(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.SFPU), words[store + 1:second])

  def test_long_k_and_stepping(self):
    tile = bh.L1[bh.Tile[bh.bf16, 4]]
    code = roof.dynamic_k.lower(tile, tile, trips=4095).assembly[MATH]
    self.assertEqual(mop_config(code)[:2], [1, 3])
    self.assertEqual(tx(inner_loop(code)), [tt.MOP(template=1)])
    for dtype, left, right, cyclic, strided, steps in [
      (bh.bf16, (64, 4), (64, 4), False, False, [1, 1]),
      (bh.bf16, (64, 4), (64, 4), True, False, [0, 0]),
      (bh.bf16, (4, 64), (64, 4), True, True, [17, 17, 17, 0, 0]),
      (bh.bf16, (2, 4), (8, 4), True, False, []),  # Both UNPACRs use dynamic contexts.
      (bh.bfp8, (128, 4), (128, 4), False, False, [0, 0]),
    ]:
      with self.subTest(dtype=dtype, left=left, cyclic=cyclic):
        p = roof.stepping.lower(bh.L1[bh.Tile[dtype, *left]], bh.L1[bh.Tile[dtype, *right]], trips=8191,
                           fidelity=1, cyclic=cyclic, strided=strided)
        code = inner_loop(p.assembly[UNPACK])
        words = tx(code)
        self.assertFalse(any(w.op == roof.O.WRCFG for w in words))
        self.assertEqual([w.steps for w in words if w.op == roof.O.UNPACR], steps)
        self.assertEqual(sum(w.op == roof.O.CFGSHIFTMASK for w in words), 2 if dtype is bh.bfp8 else 0)
        self.assertEqual(sum(i.op == "push_word" for i in code), 2 if cyclic else 0)
        math = inner_loop(p.assembly[MATH])
        self.assertFalse(any(i.op == "sw" for i in math))
        self.assertEqual(tx(math), [tt.MOP(template=1)])

  def test_fast_macros(self):
    for fn, length, loads in [(bh.sfpu.recip_fast, 1, 1), (bh.sfpu.tanh_fast, 1, 1), (bh.sfpu.sigmoid_fast, 3, 1),
                              (bh.sfpu.silu_fast, 3, 1), (bh.sfpu.gelu_fast, 3, 1), (bh.sfpu.exp_fast, 19, 16), (bh.sfpu.exp2_fast, 19, 16)]:
      with self.subTest(fn=fn.__name__):
        code = roof.vector.lower(bh.L1[bh.Tile[bh.f32, roof.FACES]], trips=roof.TRIPS, fn=fn).assembly[MATH]
        words = tx(code)
        config = mop_config(code)
        self.assertEqual(config[:2], [roof.TRIPS, roof.FACES if loads == 16 else roof.FACES * 8])
        self.assertEqual(sum(w.op == roof.O.MOP for w in words), 1)
        self.assertIn(tt.SFPCONFIG(target=8, mode=1), words)
        self.assertEqual([w.length for w in words if w.op == roof.O.REPLAY and w.record], [] if length == 1 else [length])
        if length == 1:
          self.assertEqual(tt.decode(config[5]).op, roof.O.SFPLOADMACRO)
          self.assertEqual(tt.decode(config[7]).addr_mod, 2)
        else:
          self.assertEqual(config[5], tt.replay_exec(length))
          self.assertEqual(sum(w.op == roof.O.SFPLOADMACRO for w in words), loads)

  def test_live_macro_input(self):
    @bh.kernel(cores=roof.WORKERS)
    def saved(a, *, fn):
      v = bh.unpack.dst(a)
      y = fn(v)
      return bh.pack(y), bh.pack(v)

    for fn in (bh.sfpu.recip_fast, bh.sfpu.exp_fast, bh.sfpu.exp2_fast, bh.sfpu.silu_fast, bh.sfpu.sigmoid_fast, bh.sfpu.gelu_fast, bh.sfpu.tanh_fast):
      with self.subTest(fn=fn.__name__):
        p = saved.lower(bh.L1[bh.Tile[bh.f32, 8]], fn=fn)
        op, = (o for o in p.ops if o.kind == "MAP")
        self.assertNotEqual(p.placement[op.src[0].id].at, p.placement[op.dst[0].id].at)
        self.assertFalse(any(w.op == roof.O.SFPLOADMACRO for w in tx(p.assembly[MATH])))
        self.assertEqual(tt.decode(mop_config(p.assembly[MATH])[5]).op, roof.O.SFPSTORE)

  def test_fused_replay(self):
    tile = bh.L1[bh.Tile[bh.f32, roof.FACES]]
    for name, fn, _, budget, _ in roof.FUSED_FAST:
      with self.subTest(fn=name):
        p = roof.vector.lower(tile, trips=roof.TRIPS, fn=fn)
        words = tx(p.assembly[MATH])
        (record,) = [w for w in words if w.op == roof.O.REPLAY and w.record]
        self.assertLessEqual(record.length, budget)
        self.assertEqual(sum(w.op == roof.O.MOP for w in words), 1)
        self.assertFalse(any(w.op == roof.O.SFPLOADMACRO for w in words))
        groups = mop_config(p.assembly[MATH])[1]
        for op in (roof.O.SFPLOAD, roof.O.SFPSTORE):
          self.assertEqual(groups * sum(w.op == op for w in words), roof.FACES * 8)
    # Two interleaved groups hide the MAD latency without any bubbles.
    p = roof.vector.lower(tile, trips=roof.TRIPS, fn=lambda v: v * -1.0 + 3.0)
    words = tx(p.assembly[MATH])
    start = words.index(tt.REPLAY(length=6, record=1)) + 1
    self.assertEqual([w.op for w in words[start:start + 6]], [roof.O.SFPLOAD] * 2 + [roof.O.SFPMAD] * 2 + [roof.O.SFPSTORE] * 2)

  def test_peeled_setup(self):
    p = roof.reload.lower(bh.L1[bh.Tile[bh.f32, roof.FACES]], trips=1024, fn=lambda a: bh.sfpu.exp_fast(bh.unpack.dst(a)))
    for role in (UNPACK, MATH):
      body = inner_loop(p.assembly[role])
      self.assertFalse(any(i.op in ("sw", "push_word") for i in body))
      self.assertFalse(any(w.writes_cfg or w.op in (roof.O.SFPCONFIG, roof.O.SFPLOADI, roof.O.REPLAY) for w in tx(body)))
    self.assertIn(tt.MOP(template=1), tx(inner_loop(p.assembly[MATH])))
    self.assertEqual(sum(w.op == roof.O.UNPACR for w in tx(inner_loop(p.assembly[UNPACK]))), 4)

  def test_dst_allocation(self):
    p = roof.overlapped.lower(bh.L1[bh.Tile[bh.f16, 2, 4]], bh.L1[bh.Tile[bh.f16, 4]], trips=513, k=16)
    mma = next(o for o in p.ops if o.kind == "FPU")
    slot = p.placement[mma.dst[0].id]
    self.assertEqual((slot.at, slot.size, slot.depth), (0, 256, 2))
    self.assertIs(slot, p.placement[mma.src[0].id])
    self.assertEqual([o.arg.credits for o in p.ops if o.kind == "SYNC" and o.arg.src == PACK], [1])
    for role in (MATH, PACK):
      body = tx(inner_loop(p.assembly[role]))
      self.assertIn(tt.MOP(template=1), body)
      self.assertFalse(any(w.op in (roof.O.REPLAY, roof.O.WRCFG) for w in body))
    for share_a in (True, False):
      p = roof.two_products.lower(bh.L1[bh.Tile[bh.bf16, 4]], bh.L1[bh.Tile[bh.bf16, 4]], trips=17, share_a=share_a)
      products = [o for o in p.ops if o.kind == "FPU"]
      self.assertEqual([o.arg.release for o in products], [2 if share_a else 1, 3])
      self.assertEqual({p.placement[o.dst[0].id].at for o in products}, {0, 128})
      self.assertFalse(any(o.kind == "MAP" and o.arg.kind == "copy" for o in p.ops))

  def test_resident_transfers(self):
    for n in (1, 2, 3, 4, 8, 16):
      tile = bh.L1[bh.Tile[bh.f32, n]]
      with self.subTest(faces=n):
        p = roof.reload.lower(tile, trips=8192, fn=bh.unpack.dst)
        body = tx(inner_loop(p.assembly[UNPACK]))
        self.assertEqual([w.op for w in body], [roof.O.UNPACR] if n <= 4 else [roof.O.SETADCZW] + [roof.O.UNPACR] * (n // 4))
        p = roof.store.lower(tile, trips=8192)
        body = tx(inner_loop(p.assembly[PACK]))
        if n == 16:
          self.assertEqual(body, [tt.MOP(template=1)])
        else:
          self.assertEqual(body, [tt.PACR(rows=15)] * (4 * n - 1) + [tt.PACR(rows=15, addr_mod=1, last=1)])
    # A row-major strip has a fixed Z and relocates W at the group boundary.
    p = roof.store.lower(bh.L1[bh.Tile[bh.f32, 8]], trips=8192, start=1, layout=bh.ROW_MAJOR)
    body = tx(inner_loop(p.assembly[PACK]))
    self.assertEqual([w.value for w in body if w.op == roof.O.SETADC], [1, 4] * 16)
    # Last clears Z. An unaligned tiled view still needs to restore it.
    p = roof.store.lower(bh.L1[bh.Tile[bh.f32, 8]], trips=8192, start=2)
    self.assertEqual(tx(inner_loop(p.assembly[PACK]))[0], tt.SETADCZW(counters=tt.Adc.PACK, mask=5, ch0_z=2))
    p = roof.store.lower(bh.L1[bh.Tile[bh.f32, 8]], trips=8192, dtype=bh.bf16)
    self.assertFalse(any(o.kind == "MAP" and o.scope for o in p.ops))
    self.assertTrue(all(w.op == roof.O.PACR for w in tx(inner_loop(p.assembly[PACK]))))

    # A conversion of a fold carry must still execute on every trip.
    @bh.kernel(cores=roof.WORKERS)
    def changing(x, *, trips):
      def step(_, v):
        bh.pack(v, dtype=bh.bf16)
        return -v
      return bh.pack(bh.fold(trips, bh.unpack.dst(x), step))

    p = changing.lower(bh.L1[bh.Tile[bh.f32, 8]], trips=17)
    self.assertTrue(any(o.kind == "MAP" and o.arg.kind == "round_bf16" and o.scope for o in p.ops))

  def test_long_and_competing_replay(self):
    tile = bh.L1[bh.Tile[bh.f32, 16]]
    for fn, tail in ((bh.sfpu.tanh, 4), (bh.sfpu.gelu, 8)):
      code = roof.vector.lower(tile, trips=roof.TRIPS, fn=fn).assembly[MATH]
      self.assertEqual([w.length for w in tx(code) if w.op == roof.O.REPLAY and w.record], [32])
      words = tx(inner_loop(code))
      self.assertEqual(words[0], tt.replay_exec(32))
      self.assertEqual(len(words), 1 + tail)
      self.assertEqual(words[-1].addr_mod, 7)
    code = roof.two_maps.lower(tile, trips=roof.TRIPS).assembly[MATH]
    self.assertEqual(mop_config(code)[:2], [roof.TRIPS, 32])
    self.assertEqual([w.length for w in tx(code) if w.op == roof.O.REPLAY and w.record], [12])
    self.assertEqual([w.addr_mod for w in tx(code) if w.op == roof.O.SFPSTORE], [0, 0, 0, 7])

    # Alternating short branches should not reprogram MOP_CFG or the
    # replay buffer each time the other arm executes.
    code = roof.branch.lower(bh.L1[bh.Tile[bh.f32, 4]], trips=4099).assembly[MATH]
    self.assertFalse(any(i.op == "sw" for i in inner_loop(code)))
    self.assertFalse(any(w.op == roof.O.REPLAY for w in tx(inner_loop(code))))

  def test_feedback_and_accumulation(self):
    for faces in (1, 4, 8):
      p = roof.roundtrip.lower(bh.L1[bh.Tile[bh.f32, faces]], trips=4096)
      self.assertFalse(tx(p.assembly[MATH]))
      loop_links = [o.arg for o in p.ops if o.kind == "SYNC" and o.scope]
      self.assertEqual([(s.src, s.dst, s.credits) for s in loop_links], [(PACK, UNPACK, 0), (UNPACK, PACK, 0)])
      self.assertTrue(any(w.op == roof.O.UNPACR for w in tx(inner_loop(p.assembly[UNPACK]))))
      self.assertTrue(any(w.op in (roof.O.PACR, roof.O.MOP) for w in tx(inner_loop(p.assembly[PACK]))))
    p = roof.changing_store.lower(bh.L1[bh.Tile[bh.f32, 4]], trips=4097, stages=2, dtype=bh.bf16)
    self.assertTrue(any(o.kind == "MAP" and o.scope and o.arg.kind == "round_bf16" for o in p.ops))

  def test_local_composition(self):
    p = roof.residual_mma.lower(bh.L1[bh.Tile[bh.f16, 2, 2]], bh.L1[bh.Tile[bh.f16, 4]], bh.L1[bh.Tile[bh.f32, 2, 4]], trips=513)
    mma = next(o for o in p.ops if o.kind == "FPU")
    self.assertEqual(p.placement[mma.dst[0].id].depth, 1)
    for fn in (roof.rms_norm, roof.softmax, roof.four_live):
      rows = 16 if fn is roof.four_live else 1
      p = roof.reload.lower(bh.L1[bh.Tile[bh.f32, 4]].replace(face=rows), trips=2048, fn=lambda x, fn=fn: fn(bh.unpack.dst(x)))
      self.assertFalse(any(o.kind == "PACK" and o.scope for o in p.ops))
      self.assertEqual(sum(o.kind == "PACK" for o in p.ops), 1)
      self.assertTrue(any(w.op == roof.O.SFPSTORE for w in tx(p.assembly[MATH])))

  def test_partial_rotation(self):
    tile = bh.L1[bh.Tile[bh.f16, 4]]
    p = roof.overlapped.lower(bh.L1[bh.Tile[bh.f16, 2, 2]], tile, trips=513, k=16)
    mma = next(o for o in p.ops if o.kind == "FPU")
    slot = p.placement[mma.dst[0].id]
    self.assertEqual((slot.at, slot.size, slot.depth), (0, 256, 2))
    self.assertEqual([o.arg.credits for o in p.ops if o.kind == "SYNC" and o.arg.src == PACK], [1])

    p = roof.overlapped.lower(bh.L1[bh.Tile[bh.f16, 2, 4]], tile, trips=513, k=16, negate=True)
    epilogue = next(o for o in p.ops if o.kind == "MAP" and o.arg.uses_sfpu)
    self.assertEqual(p.placement[epilogue.dst[0].id].depth, 2)
    body = inner_loop(p.assembly[MATH])
    self.assertFalse(any(i.op == "sw" for i in body))
    self.assertEqual(sum(w.op == roof.O.SFPSTORE for w in tx(body)), 128)

    @bh.kernel(cores=roof.WORKERS)
    def live(a, b):
      keep = bh.unpack.dst(a)
      for _ in bh.loop(17):
        bh.pack(bh.fpu.mvmul(bh.dst.zeros((2, 4)), bh.unpack.b(a[:2]), bh.unpack.a(b)))
      return bh.pack(keep)

    p = live.lower(tile, tile)
    mma = next(o for o in p.ops if o.kind == "FPU")
    self.assertEqual(p.placement[mma.dst[0].id].depth, 1)

  def test_l1_acc(self):
    p = roof.accumulate.lower(bh.L1[bh.Tile[bh.f32, roof.FACES]], trips=4096, dtype=bh.f32)
    code = p.assembly[PACK]
    self.assertFalse(any(w.writes_cfg for w in tx(inner_loop(code))))
    self.assertIn(tt.MOP(template=1), tx(inner_loop(code)))
    config = mop_config(code)
    self.assertEqual(config[:2], [1, 64])
    self.assertEqual((tt.decode(config[5]).last, tt.decode(config[7]).last), (0, 1))
    field = cfg.PACK.ctx[0].l1_acc
    bit = 1 << (field.shift % 8)
    self.assertEqual([w.data & bit for w in tx(code) if w.op == roof.O.RMWCIB2 and w.word == field.word and w.mask & bit], [0, bit])
