"""Authored programs must keep the trace ABI, proof and scheduling fast paths."""
import io
import os
import unittest
from contextlib import redirect_stdout

import ml_dtypes
import numpy as np
from tinygrad import Ops

import tinybh as bh
from examples import authored, gdn, matmul_peak as peak, train_llama3 as llama
from examples.models.llama3 import causal_gqa
from tinybh.verify import Tensor
from tests.test_roofline import inner_loop, two_products, tx
from tests.test_verify import _gdn_probe_data, _ref_gdn, _ref_matmul_peak
from tinybh.autogen import tensix as tt
from tinybh.compiler.authored import lower_authored
from tinybh.compiler.ir import Bcast, MATH, PACK, Lanes, Val
from tinybh.compiler.sfpu import SFPUError


def total_insts(p): return sum(map(len, p.assembly))


def _pressure_expr(x):
  values = [x + i for i in range(8)]
  return sum(values) * sum(reversed(values))


def _split(g, src):
  out = g.dram(src)
  out[...] = _pressure_expr(src.read())
  return out


def _spill(g, src):
  x = src.read()
  values = [(v + 1).eval() for v in x]
  total = values[0]
  for v in values[1:]: total = (total + v).eval()
  out = g.dram(total)
  out[...] = total
  return out


def _ref_attn(q, k, v):
  bs, st, hq, hdt, _, _ = q.shape
  seq, hd, group = st * 16, hdt * 16, hq // k.shape[2]
  def heads(x): return x.permute(0, 1, 4, 2, 3, 5).reshape(bs, seq, x.shape[2], hd)
  q, k, v = map(heads, (q, k, v))
  out = causal_gqa(q, k, v).reshape(bs, st, 16, hq, hdt, 16).permute(0, 1, 3, 4, 2, 5)
  scores = (q.transpose(1, 2) @ k.transpose(1, 2).repeat_interleave(group, dim=1).transpose(-1, -2)) * hd**-0.5
  pos = Tensor.arange(seq)
  scores = (pos[:, None] >= pos).where(scores, -float("inf"))
  lse = scores.logsumexp(-1).reshape(bs, hq, st, 16, 1).transpose(1, 2).expand(bs, st, hq, 16, 16)
  return out, lse


class TestAuthored(unittest.TestCase):
  def roundtrip(self, kernel):
    trace = kernel.lower(to="trace")
    text = bh.print_uir(trace, origins=False)
    self.assertEqual(bh.print_uir(lower_authored(kernel.authored), origins=False), text)
    parsed = bh.parse_uir(text)
    self.assertEqual(bh.print_uir(parsed, origins=False), text)
    self.assertEqual(parsed.lower().binary, trace.lower().binary)
    return text

  def test_axis_movement(self):
    g = bh.Graph("bad", cores=1)
    src, local = g.input((4, 16, 16)), g.input(bh.l1((4, 16, 16)))
    k = g.range(4)
    for move in (lambda: src[k].read(), lambda: src[k].mcast(), lambda: local[k].send(to=(0, 0)),
                 lambda: local.gather(root=(0, 0), at=k, count=4), lambda: local[k].exchange(),
                 lambda: local.mcast(root=(0, k)), lambda: local[0].send(to=(0, 0), when=k < 2)):
      with self.assertRaisesRegex(ValueError, "lazy axis"): move()
    with self.assertRaisesRegex(ValueError, "lazy axis"): src[k] = local[0]
    with self.assertRaisesRegex(ValueError, "lazy axis"): src[0] = local[k] + 1

  def test_lazy_reductions(self):
    for op in ("sum", "max"):
      g = bh.Graph(op, cores=1)
      x = g.input(bh.l1((4, 16, 16)))
      j = g.range(4)
      out = getattr(x[j] * x[j], op)(j)
      kernel = g.build(out.pack())
      self.roundtrip(kernel)
      self.assertEqual([o.kind for o in kernel.trace.ops if o.scope], ["UNPACK", "SFPU", "SFPU"])

  def test_mma_fast_path(self):
    g = bh.Graph("overlapped", cores=4)
    a = g.input(bh.l1((16, 64, 16), bh.f16))
    b = g.input(bh.l1((16, 16, 64), bh.f16))
    total = g.l1((64, 64))
    for i in g.loop(513):
      k = g.range(16)
      g.mma(a[k], b[k]).sum(k).pack(to=total, add=i > 0)
    kernel = g.build(total)
    self.roundtrip(kernel)
    p = kernel.lower()
    self.assertEqual([o.arg.kind for o in p.ops if o.kind == "SFPU"], ["zeroacc"])
    mma, = [o for o in p.ops if o.kind == "FPU"]
    slot = p.placement[mma.dst[0].id]
    self.assertEqual((slot.at, slot.size, slot.depth), (0, 256, 2))
    self.assertIs(slot, p.placement[mma.src[0].id])
    self.assertIn(tt.MOP(template=1), tx(inner_loop(p.assembly[MATH])))
    self.assertIn("one MOP runs all 16 trips", p.summary())
    self.assertIn("hardware counters step", p.summary())

  def test_two_products(self):
    tile = bh.l1((4, 16, 16), bh.bf16)
    for share_a in (True, False):
      kw = dict(cores=4, trips=17, share_a=share_a)
      kernel = bh.build_kernel(authored.two_products, tile, tile, **kw)
      hand = two_products.lower(tile, tile, trips=17, share_a=share_a, to="trace")
      self.oracle(kernel, hand)
      p = kernel.lower()
      self.assertEqual([o.arg.release for o in p.ops if o.kind == "FPU"], [2 if share_a else 1, 3])
      self.assertEqual(sum(o.kind == "UNPACK" for o in p.ops), 3)
      self.assertFalse(any(o.kind == "SFPU" and o.arg.kind == "copy" for o in p.ops))
      other = bh.build_kernel(authored.two_products, tile, tile, **kw)
      with redirect_stdout(io.StringIO()) as text: other.explain()
      self.assertIn("held SrcA" if share_a else "held SrcB", text.getvalue())
      self.assertIn("re-unpacked SrcB" if share_a else "re-unpacked SrcA", text.getvalue())
      self.assertEqual(other.compile(), p.binary)

  def test_fusion(self):
    for dtype in (bh.f32, bh.bf16, bh.f16):
      with self.subTest(dtype=dtype):
        g = bh.Graph("fused", cores=1)
        a, b = (g.input(bh.l1((2, 16, 16), dtype)) for _ in range(2))
        kernel = g.build((bh.silu(a[0]) * b[1]).pack())
        self.roundtrip(kernel)
        p = kernel.lower(to="select")
        self.assertEqual(sum(o.kind == "SFPU" for o in p.ops), 1)
        self.assertEqual(sum(o.kind == "FPU" and o.arg.kind == "widen" for o in p.ops), 0 if dtype is bh.f32 else 2)
    g = bh.Graph("broadcast", cores=1)
    row, tile = g.input(bh.l1((1, 16))), g.input(bh.l1((16, 16)))
    kernel = g.build((row * tile.T).pack())
    self.roundtrip(kernel)
    self.assertEqual([o.arg for o in kernel.trace.ops if isinstance(o.arg, Bcast)], [Bcast(0, None)])
    self.assertIn("transpose", [o.arg for o in kernel.trace.ops])

  def test_inline_reads_and_scalar_math(self):
    g = bh.Graph("inline", cores=1)
    a, b = g.input((16, 16)), g.input((16, 16))
    kernel = g.build((a.read().silu() * b.read()).pack())
    self.assertEqual([o.kind for o in kernel.lower(to="select").ops], ["COPY", "COPY", "UNPACK", "UNPACK", "SFPU", "PACK"])
    self.roundtrip(kernel)

    g = bh.Graph("mask", cores=2)
    x = g.input(bh.l1((16, 16), bh.i32))
    worker = g.splat(g.core.id, shape=x.shape)
    mask = ((x & 1) ^ worker) == g.lane_col()
    score = mask.where(1., 0.)
    self.assertIs(score.dtype, bh.f32)
    self.roundtrip(g.build((score + (x >> 1).cast(bh.f32)).pack()))

  def test_communication(self):
    g = bh.Graph("routes", cores=2)
    c = g.core
    src = g.input((16, 16))
    local = src.mcast(to=c.all).send(to=(0, 1 - c.y))
    gathered = local.gather(root=(0, 0), at=c.id, count=c.all.size)
    kernel = g.build(gathered)
    self.assertEqual([o.kind for o in kernel.trace.ops], ["COPY"] * 3)
    self.roundtrip(kernel)

  def test_views_shard_and_constant_branch(self):
    g = bh.Graph("views", cores=4)
    x, out = g.input((15, 16, 16)), g.dram((3, 5, 16, 16), bh.bf16)
    for b, h in g.shard(3, 5):
      with g.when(True):
        a = x.view(3, -1, 16, 16)[b, h].read()
        out[b, h] = a.view(1, 16, 16)[0] * 2
      with g.otherwise(): out[b, h] = a * 3
    kernel = g.build(out)
    self.roundtrip(kernel)
    self.assertEqual([o.kind for o in kernel.trace.ops], ["RANGE", "COPY", "UNPACK", "SFPU", "SFPU", "PACK", "COPY", "END"])
    self.assertIs(next(o for o in kernel.trace.ops if o.kind == "PACK").dst[0].dtype, bh.bf16)

  def test_carried_movement(self):
    g = bh.Graph("recurrence", cores=2)
    src = g.input((4, 3, 16, 16))
    out = g.dram((4, 16, 16))
    for qt in g.shard(4):
      self.assertIsInstance(qt, Val)
      for i, carry in g.loop(qt + 1, carry=dict(m=g.zeros((16, 16)), l=g.zeros((16, 16)))):
        x = src[qt, i % 3].read()
        carry.next(m=carry.l + x, l=carry.m.maximum(x))
      self.assertIs(carry.m, carry.result["m"])
      with g.when(qt < 2): out[qt] = carry.m
      with g.otherwise(): out[qt] = carry.l
    kernel = g.build(out)
    self.roundtrip(kernel)
    self.assertEqual([len(o.src) for o in kernel.trace.ops if o.kind == "RANGE"], [0, 2])
    self.assertEqual(sum(o.kind == "ELSE" for o in kernel.trace.ops), 1)

  def test_blocks(self):
    g = bh.Graph("peel", cores=1)
    spans = list(g.blocks(23, 4, first=2, last=9))
    self.assertEqual([(s.length, s.first, s.last) for s in spans], [(2, True, False), (4, False, False), (9, False, True)])
    self.assertEqual((spans[0].start, spans[-1].start, spans[-1].stop), (0, 14, 23))

  def oracle(self, kernel, hand):
    text = self.roundtrip(kernel)
    p, q = kernel.lower(), hand.lower()
    self.assertLessEqual(p.cycles(), q.cycles())
    self.assertLessEqual(total_insts(p), total_insts(q))
    self.assertLessEqual(len(p.binary.image), len(q.binary.image))
    return text

  def test_matmul_peak(self):
    cols, rows = bh.P150.shape
    for cfg in peak.CONFIGS:
      with self.subTest(name=cfg.name):
        args = bh.Buffer((rows, peak.RM, peak.KT, 64, 16), cfg.in_dtype), bh.Buffer((cols, peak.RN, peak.KT, 16, 64), cfg.in_dtype)
        kw = dict(slab=cfg.slab, slab_last=cfg.slab_last, a_stages=cfg.a_stages, b_stages=cfg.b_stages, fidelity=cfg.fidelity)
        kernel = bh.build_kernel(authored.matmul_peak, *args, grid=bh.P150, cores=138, **kw)
        hand = peak.matmul_peak.lower(*args, to="trace", **kw)
        self.assertEqual(self.oracle(kernel, hand), bh.print_uir(hand, origins=False))
        # The dynamic config push belongs between the slab and row labels.
        code = kernel.lower().assembly[PACK]
        outer, row = [i for i, ins in enumerate(code) if ins.op == "label"][:2]
        self.assertEqual(sum(ins.op == "push_word" for ins in code[outer:row]), 1)
        result = bh.check(kernel, _ref_matmul_peak, narrow=True, fidelity=cfg.fidelity)
        self.assertEqual(result.verdict, bh.EQUAL)
        reduction, = [u for u in result.trace.math.outputs[0].toposort() if u.op is Ops.REDUCE]
        self.assertEqual([r.src[0].arg for r in reduction.src[1:]], [4096])

  def test_auto_split(self):
    @bh.kernel(cores=1)
    def manual(x: bh.dram((16, 16), bh.f32)):
      return _pressure_expr(x.read().unpack_dst()).pack()
    with self.assertRaisesRegex(SFPUError, "LRegs"): manual.lower()
    kernel = bh.build_kernel(_split, bh.Buffer((16, 16), bh.f32), cores=1)
    self.roundtrip(kernel)
    self.assertIn("auto-split", kernel.lower().summary())
    self.assertTrue(any(isinstance(o.arg, Lanes) and o.arg.pinned for o in kernel.trace.ops))
    g = bh.Graph("tables", cores=1)
    x = g.input(bh.l1((16, 16)))
    kernel = g.build(x.tanh(fast=True).sigmoid(fast=True).pack())
    self.roundtrip(kernel)
    self.assertIn("two lut6 tables", kernel.lower().summary())

  def test_auto_spill(self):
    for n in (8, 9, 17):
      kernel = bh.build_kernel(_spill, bh.Buffer((n, 16, 16), bh.f32), cores=1)
      self.roundtrip(kernel)
      notes = [s for s in kernel.trace.lowering_notes if "auto-spilled" in s]
      self.assertEqual(bool(notes), n > 8)
      spills = [o.dst[0] for o in kernel.trace.ops if o.kind == "PACK"][:-1]
      self.assertEqual(len(notes), len(spills))
      for x in spills:
        self.assertEqual((x.dtype, x.depth), (bh.f32, 1))
        self.assertTrue(any(o.kind == "UNPACK" and o.src[0] is x for o in kernel.trace.ops))
      self.assertEqual(bh.check(kernel, lambda x: (x + 1).sum(axis=0), probe=True).verdict, bh.PROBED_OK)

  def test_spill_loop_invariants(self):
    g = bh.Graph("invariants", cores=1)
    src = g.input(bh.l1((9, 16, 16)))
    values = [(x + 1).eval() for x in src]
    for _, carry in g.loop(4, carry=dict(total=g.zeros((16, 16)))):
      carry.next(total=carry.total + sum(values))
    kernel = g.build(carry.total.pack())
    self.roundtrip(kernel)
    self.assertTrue(any(o.kind == "UNPACK" and o.scope for o in kernel.trace.ops))
    self.assertEqual(bh.check(kernel, lambda x: (x + 1).sum(axis=0) * 4, probe=True).verdict, bh.PROBED_OK)

  def test_scalar_where(self):
    g = bh.Graph("arms", cores=2)
    x = g.input(bh.l1((16, 16)))
    kernel = g.build(g.where(g.core.id == 0, x.exp(), x.log2()).pack())
    self.roundtrip(kernel)
    self.assertEqual([o.kind for o in kernel.trace.ops], ["IF", "UNPACK", "SFPU", "ELSE", "UNPACK", "SFPU", "END", "PACK"])
    g = bh.Graph("diagonal", cores=1)
    x, out = g.input(bh.l1((16, 16))), g.dram((2, 16, 16))
    for i in g.loop(2):
      s = x + 1
      out[i] = g.where(i == 0, g.where(g.lane_row() < g.lane_col(), -1e30, s), s)
    kernel = g.build(out)
    self.roundtrip(kernel)
    self.assertEqual(sum(o.kind == "IF" for o in kernel.trace.ops), 1)

  def test_accumulate(self):
    g = bh.Graph("accumulate", cores=1)
    x, buf = g.input(bh.l1((16, 16))), g.l1((16, 16))
    buf[...] += x
    for _ in g.loop(3): buf[...] += x
    first, other = [o.arg[1] for o in g.build(buf).trace.ops if o.kind == "PACK"]
    self.assertIsNone(first)
    self.assertEqual(other.arg, 1)
    g = bh.Graph("peeled", cores=1)
    buf = g.l1((16, 16))
    for _ in g.blocks(8, 2, first=2, last=2): buf[...] += g.full((16, 16), 1.)
    self.assertEqual([o.arg[1].arg for o in g.build(buf).trace.ops if o.kind == "PACK"], [0, 1, 1])
    buf = g.l1((16, 16), bh.f16)
    with self.assertRaisesRegex(ValueError, "FP16 Pack_L1_Acc"): buf[...] += g.zeros((16, 16))

  def test_attn_fwd(self):
    for bs, hq, hkv, hdt in ((1, 4, 2, 2), (2, 4, 2, 2), (1, 8, 2, 4), (1, 32, 8, 4)):
      with self.subTest(bs=bs, hq=hq, hdt=hdt):
        args = [bh.Buffer((bs, 4, h, hdt, 16, 16), bh.bf16) for h in (hq, hkv, hkv)]
        kernel = bh.build_kernel(authored.attn_fwd, *args, cores=hq)
        self.oracle(kernel, llama.make_attn_fwd(hq).lower(*args, to="trace"))
        with redirect_stdout(io.StringIO()) as report: kernel.explain()
        spills = [note for note in kernel.trace.lowering_notes if "auto-spilled" in note]
        self.assertEqual(bool(spills), hdt == 4)
        for note in spills: self.assertIn(note, report.getvalue())
        if bs == 1 and hq <= 8:
          self.assertEqual(bh.check(kernel, _ref_attn, fidelity=3, narrow=True, probe=True).verdict, bh.PROBED_OK)

  def test_gdn(self):
    hand = gdn.gdn_step_sfpu.lower(to="trace")
    kernel = bh.build_kernel(authored.gdn_step_sfpu, *(x.buffer() for x in hand.inputs), cores=16)
    self.oracle(kernel, hand)
    result = bh.check(kernel, _ref_gdn, probe=True, data=_gdn_probe_data())
    self.assertEqual(result.verdict, bh.PROBED_OK)
    self.assertEqual(result.precision, ())


@unittest.skipUnless(int(os.getenv("TT_TEST_DEVICE") or 0), "requires a locked Blackhole card")
class TestSilicon(unittest.TestCase):
  def upload(self, x, **kw):
    buf = bh.Buffer.from_numpy(x, device=0, **kw)
    self.addCleanup(buf.free)
    return buf

  def test_auto_pressure(self):
    rng = np.random.default_rng(32)
    for fn, shape in ((_split, (16, 16)), (_spill, (17, 16, 16))):
      data = rng.integers(-8, 9, size=shape).astype(np.float32)
      x = self.upload(data, layout=bh.TILED)
      out = bh.build_kernel(fn, x, cores=1)(x)
      self.addCleanup(out.free)
      ref = (8 * data + 28)**2 if fn is _split else (data + 1).sum(axis=0)
      np.testing.assert_array_equal(out.numpy(), ref)

  def test_attn_fwd(self):
    rng = np.random.default_rng(12)
    for hdt in (2, 4):
      hq, hd = 2 * hdt, hdt * 16
      data = [rng.standard_normal((1, 4, h, hdt, 16, 16)).astype(ml_dtypes.bfloat16) for h in (hq, 2, 2)]
      args = [self.upload(x, layout=bh.TILED) for x in data]
      kernel = bh.build_kernel(authored.attn_fwd, *args, cores=hq)
      out, lse = kernel(*args)
      self.addCleanup(out.free)
      self.addCleanup(lse.free)
      def heads(x): return x.astype(np.float32).transpose(0, 2, 1, 4, 3, 5).reshape(-1, 64, hd)
      q, k, v = map(heads, data)
      scores = q @ k.repeat(hq // 2, axis=0).transpose(0, 2, 1) / hd**0.5
      scores[:, *np.triu_indices(64, 1)] = -np.inf
      logsum = np.logaddexp.reduce(scores, axis=-1, keepdims=True)
      ref = np.exp(scores - logsum) @ v.repeat(hq // 2, axis=0)
      actual = heads(out.numpy().view(ml_dtypes.bfloat16))
      sums = lse.numpy().transpose(0, 2, 1, 3, 4).reshape(hq, 64, 16)
      for label, got, want, tol in (("out", actual, ref, 0.01), ("lse", sums, logsum, 0.001)):
        want = np.broadcast_to(want, got.shape)
        err = np.linalg.norm(got - want) / np.linalg.norm(want)
        print(f"attn_fwd hdt={hdt} {label} relative L2 {err:.6g}")
        self.assertLess(err, tol)

  def test_gdn(self):
    data = _gdn_probe_data()
    args = [self.upload(x, layout=bh.TILED) for x in data]
    kernel = bh.build_kernel(authored.gdn_step_sfpu, *args, grid=bh.device(0).grid, cores=16)
    ns, out = kernel(*args)
    self.addCleanup(ns.free)
    self.addCleanup(out.free)
    state, q, k, v, gates = data
    state = state.transpose(0, 1, 3, 2, 4).reshape(16, 64, 64)
    q, k = (x.reshape(16, 64) for x in (q, k))
    q, k = (x / np.sqrt((x * x).sum(1, keepdims=True) + 1e-6) for x in (q, k))
    z, a, b = gates[:, :, :3].transpose(2, 0, 1)
    state *= np.exp(-np.exp(a) * np.logaddexp(z, 0))[:, :, None]
    delta = (v[..., 0].reshape(16, 64) - (state * k[:, None]).sum(2)) / (1 + np.exp(-b))
    state += delta[:, :, None] * k[:, None]
    for label, got, want in (("state", ns.view(16, 64, 64).numpy(), state),
                             ("output", out.numpy().reshape(16, 64, 16), (state * q[:, None]).sum(2, keepdims=True))):
      want = np.broadcast_to(want, got.shape)
      error = np.linalg.norm(got - want) / np.linalg.norm(want)
      print(f"GDN {label} relative L2 {error:.6g}")
      self.assertLess(error, 1e-4)

  def test_matmul_peak(self):
    grid = bh.device(0).grid
    rng = np.random.default_rng(42)
    a = rng.standard_normal((grid.rows, 1, 16, 64, 16)).astype(np.float16)
    b = rng.standard_normal((grid.cols, 1, 16, 16, 64)).astype(np.float16)
    args = [self.upload(x, tilize=True) for x in (a, b)]
    kernel = bh.build_kernel(authored.matmul_peak, *args, grid=grid, slab=8, slab_last=8, a_stages=2, b_stages=1)
    graph = bh.CommandGraph()
    out = kernel.enqueue(graph, *args)
    self.addCleanup(out.free)
    graph.compile().run(wait=True)
    got = out.numpy().view(ml_dtypes.bfloat16).astype(np.float32).reshape(-1, 64, 64)
    x, y = divmod(np.arange(grid.workers), grid.rows)
    ref = a[:, 0].transpose(0, 2, 1, 3).reshape(-1, 64, 256).astype(np.float32)[y] @ b.reshape(-1, 256, 64).astype(np.float32)[x]
    cos = ((got * ref).sum((1, 2)) / (np.linalg.norm(got, axis=(1, 2)) * np.linalg.norm(ref, axis=(1, 2)))).min()
    print(f"matmul K=256 minimum cosine {cos:.8f}")
    self.assertGreater(cos, 0.9999)
