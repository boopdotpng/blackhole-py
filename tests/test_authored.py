"""Authored programs must keep the trace ABI, proof and scheduling fast paths."""
import io
import os
import unittest
from dataclasses import replace
from contextlib import redirect_stdout

import ml_dtypes
import numpy as np
from tinygrad import Ops

import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import dsl
from examples import authored, gdn, matmul_peak as peak, train_llama3 as llama
from examples.models.llama3 import causal_gqa
from infserver.models.inkling import kernels as inkling
from infserver.models.qwen3_8_27b import kernels as qwen
from tinybh.verify import Tensor
from tests.test_roofline import inner_loop, two_products, tx
from tests.test_verify import _gdn_probe_data, _ref_gdn, _ref_matmul_peak
from tinybh.autogen import tensix as tt
from tinybh.compiler import authored as authored_ir
from tinybh.compiler.authored import lower_authored
from tinybh.compiler.ir import Bcast, MATH, PACK, Lanes, Val, load_refs
from tinybh.compiler.lower import fuse, pass_cost
from tinybh.compiler.sfpu import SFPUError


def total_insts(p): return sum(map(len, p.assembly))


def _pressure_expr(x):
  values = [x + i for i in range(8)]
  return sum(values) * sum(reversed(values))


def _random_dag(rng, leaves, ops, outputs, maximum, minimum, where):
  """A random lane DAG whose every value is a small exact integer or half, so any correct lowering gives the same bits."""
  vals = [(x, 8.0, 0) for x in leaves]
  for _ in range(ops):
    (a, ba, da), (b, bb, db) = (vals[int(rng.integers(len(vals)))] for _ in range(2))
    c = float(rng.choice((-2.0, 0.5, 2.0, 3.0)))
    match int(rng.integers(9)):
      case 0: new = a + b, ba + bb
      case 1: new = a - b, ba + bb
      case 2: new = (a * b, ba * bb) if da == db == 0 else (a * c, ba * abs(c))
      case 3: new = maximum(a, b), max(ba, bb)
      case 4: new = minimum(a, b), max(ba, bb)
      case 5: new = -a, ba
      case 6: new = where(a < b, a, b * c), max(ba, bb * abs(c))
      case 7: new = a * c + b, ba * abs(c) + bb
      case _: new = a + c, ba + abs(c)
    if new[1] < 2**20: vals.append((*new, 1 + max(da, db)))
  made = vals[len(leaves):]
  return [made[int(i)][0] for i in rng.choice(len(made), size=min(outputs, len(made)), replace=False)]


def _dag_kernel(g, a, b, *, seed, ops, outputs):
  outs = _random_dag(np.random.default_rng(seed), [a.read(), b.read()], ops, outputs, lambda x, y: x.maximum(y), lambda x, y: x.minimum(y),
                     lambda c, x, y: c.where(x, y))
  results = []
  for x in outs:
    out = g.dram(a)
    out[...] = x
    results.append(out)
  return tuple(results)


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


def _maybe_bias(g, x, bias):
  v = x.read() if bias is None else x.read() + bias.read()
  out = g.dram(x)
  out[...] = v
  return out


def _persist(g, x):
  buf = g.l1(x)
  for i in g.loop(x.shape[0]): buf[i] = x[i].read() * (bh.splat(g.core.id, x.shape[1:]).cast(dtypes.f32) + 1.)
  return buf


def _bump(g, x):
  for i in g.loop(x.shape[0]): x[i] = x[i].read() + 1.


def _offset(g, x):
  n = g.param("n", 0, 16)
  out = g.dram(x)
  out[...] = x.read() + bh.splat(n, x.shape).cast(dtypes.f32)
  return out


def _pick(g, x, ids, *, shift=0):
  p, q, r, free = g.param("p"), g.param("q", 2, 100), g.param("r"), g.param("free")
  out = g.dram(x[:4])
  out[0] = x[p + shift].read()
  out[1] = x[q].read()
  out[2] = x[ids.read().scalar(0)].read() + bh.splat(free, x.shape[1:]).cast(dtypes.f32)
  for i in g.loop(2): out[3] = x[2 * (i + 2) - r].read()
  return out


def _intrinsics(g, x):
  v = bh.sfpu.setexp(x, 127) + (bh.lane() & 1).cast(dtypes.f32)
  return bh.stack((bh.lane() < 4).where(v, 0.), bh.sfpu.exman(x).cast(dtypes.f32)).pack()


def _elwadd(g, a, b):
  return a.elwadd(b.T).pack()


def _elementwise(g, a, b, c=None, *, op, fidelity=None, T=None, trips=None):  # noqa: N803
  """One FPU elementwise op on two DRAM inputs: a - b, a * b or a + b, optionally transposing one side or accumulating onto c * 2."""
  x, y = a.read(), b.read()
  if T == "left": x = x.T
  if T == "right": y = y.T
  def value():
    v = getattr(x, op)(y, **({"fidelity": fidelity} if op == "elwmul" else {}))
    return v if c is None else c.read() * 2.0 + v
  if trips is None:
    out = g.dram(a.shape, dtypes.f32)
    out[...] = value().pack()
    return out
  out = g.dram((trips, *a.shape), dtypes.f32)
  for i in g.loop(trips): out[i] = value().pack()
  return out


def _moves(g, x, local):
  c = g.core
  base = c.y // 2 * 2
  shared = x[c.y // 2].mcast(to=g.rect(0, base, 1, 2, root=(0, base + 1), noc=1), depth=2)
  peer = local.send(to=(0, c.y ^ 1))
  up = local.send(to=(0, c.y + 1), source=(0, c.y - 1), when=c.y < 3, recv_when=c.y > 0)
  everyone = local.gather(root=(0, 0), at=c.id, count=4)
  rest = up.gather(root=(0, 0), at=c.id - 1, count=3, when=c.id > 0, root_when=c.id == 0)
  v = (shared + peer.exchange()).eval() * up
  a = v.pack(dtypes.bf16, round=False, relu=True)
  b = v.exp(fast=True).stoch_round(dtypes.bf16).pack(layout=bh.ROW_MAJOR)
  bits = (v.bitcast(dtypes.i32) & 0x7fffffff).bitcast(dtypes.f32) + v.cast(dtypes.i32).cast(dtypes.f32)
  return a, b, bits.pack(depth=2), everyone, rest


def _slice_args(B=bh.Buffer):
  hq, hkv, chunks = 4, 2, 2
  kv = [B((4, hkv, chunks, 4, 16, 16), dtypes.bf16)] * 2 + [B((hq + hkv, chunks, 4, 1, 16), dtypes.bf16),
                                                    B(((2 * hq + 2 * hkv) * chunks, 4, 1, 16), dtypes.f32), B((16, 16, 16), dtypes.f32)]
  return {
    "embed_token": ([B((64, 8, 4, 1, 16), dtypes.bf16)] * 2 + [B((8, 4, 1, 16), dtypes.f32)], bh.kernel(authored.embed_token, cores=4),
                    qwen.make_embed_token(64, 8, 4)),
    "kv_cache_append": (kv, bh.kernel(authored.kv_cache_append, cores=hkv, h_q=hq), qwen.make_kv_cache_append(hq, hkv, 4 * chunks)),
    "inkling_embed": ([B((64, 36, 4, 1, 16), dtypes.bf16), B((8, 1, 16), dtypes.i32), B((36, 4, 1, 16), dtypes.f32), B((9, 36, 4, 1, 16), dtypes.f32)],
                      bh.kernel(authored.inkling_embed, cores=1), inkling.embed),
  }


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
    a = g.input(bh.l1((16, 64, 16), dtypes.f16))
    b = g.input(bh.l1((16, 16, 64), dtypes.f16))
    total = g.l1((64, 64))
    for i in g.loop(513):
      k = g.range(16)
      (a[k] @ b[k]).sum(k).pack(to=total, add=i > 0)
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
    tile = bh.l1((4, 16, 16), dtypes.bf16)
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
    for dtype in (dtypes.f32, dtypes.bf16, dtypes.f16):
      with self.subTest(dtype=dtype):
        g = bh.Graph("fused", cores=1)
        a, b = (g.input(bh.l1((2, 16, 16), dtype)) for _ in range(2))
        kernel = g.build((a[0].silu() * b[1]).pack())
        self.roundtrip(kernel)
        p = kernel.lower(to="select")
        # F16 is rescaled after widening. One scale stays a two-way interleaved pass of its own: 6 cycles cheaper than fusing it.
        self.assertEqual(sum(o.kind == "SFPU" for o in p.ops), 2 if dtype is dtypes.f16 else 1)
        self.assertEqual(sum(o.kind == "FPU" and o.arg.kind == "widen" for o in p.ops), 0 if dtype is dtypes.f32 else 2)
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
    x = g.input(bh.l1((16, 16), dtypes.i32))
    worker = bh.splat(g.core.id, shape=x.shape)
    mask = ((x & 1) ^ worker) == bh.lane_col()
    score = mask.where(1., 0.)
    self.assertIs(score.dtype, dtypes.f32)
    self.roundtrip(g.build((score + (x >> 1).cast(dtypes.f32)).pack()))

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
    x, out = g.input((15, 16, 16)), g.dram((3, 5, 16, 16), dtypes.bf16)
    for b, h in g.shard(3, 5):
      with g.when(True):
        a = x.view(3, -1, 16, 16)[b, h].read()
        out[b, h] = a.view(1, 16, 16)[0] * 2
      with g.otherwise(): out[b, h] = a * 3
    kernel = g.build(out)
    self.roundtrip(kernel)
    self.assertEqual([o.kind for o in kernel.trace.ops], ["RANGE", "COPY", "UNPACK", "SFPU", "SFPU", "PACK", "COPY", "END"])
    self.assertIs(next(o for o in kernel.trace.ops if o.kind == "PACK").dst[0].dtype, dtypes.bf16)

  def test_carried_movement(self):
    g = bh.Graph("recurrence", cores=2)
    src = g.input((4, 3, 16, 16))
    out = g.dram((4, 16, 16))
    for qt in g.shard(4):
      self.assertIsInstance(qt, Val)
      for i, carry in g.loop(qt + 1, carry=dict(m=bh.zeros((16, 16)), l=bh.zeros((16, 16)))):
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

  def twin(self, kernel, hand):
    """The authored kernel lowers to exactly the hand-written trace, apart from its name."""
    def body(text): return text.split("\n", 1)[1]
    self.assertEqual(body(self.roundtrip(kernel)), body(bh.print_uir(fuse(hand.lower(to="trace")), origins=False)))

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
        self.assertEqual(self.oracle(kernel, hand), bh.print_uir(fuse(hand), origins=False))
        # The dynamic config push belongs between the slab and row labels.
        code = kernel.lower().assembly[PACK]
        outer, row = [i for i, ins in enumerate(code) if ins.op == "label"][:2]
        self.assertEqual(sum(ins.op == "push_word" for ins in code[outer:row]), 1)
        result = bh.check(kernel, _ref_matmul_peak, narrow=True, fidelity=cfg.fidelity)
        self.assertEqual(result.verdict, bh.EQUAL)
        reduction, = [u for u in result.trace.math.outputs[0].toposort() if u.op is Ops.REDUCE]
        self.assertEqual([r.src[0].arg for r in reduction.src[1:]], [4096])

  def test_auto_split(self):
    @dsl.kernel(cores=1)
    def manual(x: bh.dram((16, 16), dtypes.f32)):
      return _pressure_expr(x.read().unpack_dst()).pack()
    self.assertGreater(sum(o.kind == "SFPU" for o in manual.lower(to="select").ops), 1)  # the pass search splits it
    # The backend's pass search splits what the LRegs cannot hold, so the trace carries no cuts and no notes.
    kernel = bh.build_kernel(_split, bh.Buffer((16, 16), dtypes.f32), cores=1)
    self.roundtrip(kernel)
    self.assertFalse(any(isinstance(o.arg, Lanes) and o.arg.pinned for o in kernel.trace.ops))
    passes = [o for o in kernel.lower(to="select").ops if o.kind == "SFPU"]
    self.assertEqual(len(passes), 2)
    self.assertGreater(len(passes[0].dst), 1)  # the first pass stores every value the second still needs
    g = bh.Graph("tables", cores=1)
    x = g.input(bh.l1((16, 16)))
    kernel = g.build(x.tanh(fast=True).sigmoid(fast=True).pack())
    self.roundtrip(kernel)
    self.assertEqual(sum(o.kind == "SFPU" for o in kernel.lower(to="select").ops), 2)  # one lut6 table a pass

  def test_pass_search(self):
    # y is read twice. One pass computes it once in LRegs and stores both results; no pass stores y itself.
    def shared(g, src):
      y = src.read() * 2.0 + 1.0
      a, b = g.dram(src), g.dram(src)
      a[...] = y * y
      b[...] = y + 3.0
      return a, b
    kernel = bh.build_kernel(shared, bh.Buffer((16, 16), dtypes.f32), cores=1)
    text = self.roundtrip(kernel)
    self.assertEqual(text.count(" pass=0"), 4)
    (one,) = [o for o in kernel.lower(to="select").ops if o.kind == "SFPU"]
    self.assertEqual(len(one.dst), 2)
    # The assignment is part of the trace. Editing it in UIR changes the passes selection compiles, and costs words here.
    edited = bh.parse_uir(text.replace(" pass=0", " pass=5", 1))
    passes = [o for o in edited.lower(to="select").ops if o.kind == "SFPU"]
    self.assertEqual([len(o.dst) for o in passes], [1, 2])
    self.assertGreater(sum(map(pass_cost, passes)), pass_cost(one))
    with self.assertRaisesRegex(SFPUError, "each need a result of another"):
      bh.parse_uir(text.replace(" pass=0", " pass=5", 2).replace(" pass=5", " pass=0", 1)).lower(to="select")

  def test_dead_math(self):
    # Math is pure: what no effect reaches emits nothing, and identical expressions are one node.
    def dead(g, src):
      x = src.read()
      _unused = (x * 3.0).exp() + x.sum(over=bh.cols).bcast(col=0)
      out = g.dram(src)
      out[...] = (x + 1.0) * (x + 1.0)
      return out
    kernel = bh.build_kernel(dead, bh.Buffer((16, 16), dtypes.f32), cores=1)
    self.roundtrip(kernel)
    # One add, shared by both factors, and one multiply. No exp, reduction or broadcast.
    self.assertEqual([o.kind for o in kernel.trace.ops], ["COPY", "UNPACK", "SFPU", "SFPU", "PACK", "COPY"])
    self.assertEqual(bh.check(kernel, lambda x: (x + 1) * (x + 1)).verdict, bh.EQUAL)

  def test_math_api(self):
    # Sources and constants need no builder: they join the graph of the first value or effect they meet.
    one, row, col = bh.full((16, 16), 1.0), bh.lane_row(), bh.lane_col()
    g = bh.Graph("api", cores=1)
    x = g.input(bh.l1((16, 16)))
    out = g.dram((2, 16, 16))
    for i in g.loop(2):
      out[i] = ((i % 2 == 0) & (row < col)).where(x * 2.0, one)  # a scalar predicate of any form, and a lane predicate
    kernel = g.build(out)
    self.roundtrip(kernel)
    def ref(x):
      upper = (Tensor.arange(16)[:, None] < Tensor.arange(16)[None, :]).where(x * 2.0, 1.0)
      return Tensor.stack(upper, upper * 0.0 + 1.0)
    self.assertEqual(bh.check(kernel, ref, probe=True).verdict, bh.PROBED_OK)
    # One spelling each. Movement, allocation and regions stay on g, math is methods.
    for name in ("where", "mma", "elwadd", "elwsub", "elwmul", "zeros", "full", "splat", "stack", "lane", "lane_row", "lane_col", "sfpu"):
      self.assertFalse(hasattr(g, name), name)
    with self.assertRaisesRegex(TypeError, "x.exp"): bh.exp(x)
    with self.assertRaisesRegex(TypeError, "pred.where"): bh.where(x > 0., x, 0.)
    with self.assertRaisesRegex(TypeError, "matmul multiplies L1"): (x + 1.0) @ x
    with self.assertRaisesRegex(TypeError, "in no graph"): one.pack()

  def test_constants(self):
    # A constant prints as the shortest text that reads back to the same FP32, and a named one by its name.
    def scaled(g, x):
      inv = bh.const(1 / 127, "inv_scale")
      return ((x * inv + 0.1) * inv * 0.3333333333333333 + 1.234567891234567).maximum(1e-8).pack()
    kernel = bh.build_kernel(scaled, bh.l1((16, 16)), cores=1)
    text = self.roundtrip(kernel)
    self.assertIn("consts (inv_scale = f32(1/127))", text)
    self.assertEqual(text.count("x0:f32 * inv_scale"), 2)
    for literal in ("f32(0.1)", "f32(1/3)", "f32(1.2345679)", "f32(1e-08)"): self.assertIn(literal, text)
    self.assertNotIn("0.0078", text)
    # The name changes nothing but the text.
    def plain(g, x): return ((x * (1 / 127) + 0.1) * (1 / 127) * 0.3333333333333333 + 1.234567891234567).maximum(1e-8).pack()
    self.assertEqual(replace(bh.build_kernel(plain, bh.l1((16, 16)), cores=1).lower().binary, name="scaled"), kernel.lower().binary)
    self.assertEqual(bh.check(kernel, lambda x: ((x * (1 / 127) + 0.1) * (1 / 127) * (1 / 3) + 1.234567891234567).maximum(1e-8)).verdict, bh.EQUAL)
    def clash(g, x): return (x * bh.const(2.0, "k") + bh.const(3.0, "k")).pack()
    with self.assertRaisesRegex(ValueError, "two constants are named k"): bh.print_uir(bh.build_kernel(clash, bh.l1((16, 16)), cores=1).lower(to="trace"))
    for name in ("x0", "t3", "f32", "where", "not a name"):
      with self.assertRaisesRegex(ValueError, "cannot name a constant"): bh.const(1.0, name)

  def test_fpu_elementwise(self):
    # The FPU adds, subtracts and multiplies L1 values elementwise. Only SrcA reads transposed: a difference reads its left operand
    # there, a sum or product either one. A product accumulates in fidelity phases as a matrix product does.
    tile = bh.dram((4, 16, 16), dtypes.bf16)
    cases = (
      ("elwsub", None, "unpack unpack sub", "AB", lambda a, b: a - b),
      ("elwsub", "left", "unpack transpose sub", "AB", lambda a, b: a.transpose(-1, -2) - b),
      ("elwadd", "left", "unpack transpose add", "BA", lambda a, b: b + a.transpose(-1, -2)),  # the transposed side reads through SrcA
      ("elwmul", None, "lanes unpack unpack mul", "BA", lambda a, b: a * b),
      ("elwmul", "right", "lanes unpack transpose mul", "BA", lambda a, b: a * b.transpose(-1, -2)),
    )
    for op, T, want, banks, ref in cases:  # noqa: N806
      with self.subTest(op=op, T=T):
        kernel = bh.build_kernel(_elementwise, tile, tile, cores=1, op=op, T=T)
        calls = [line.split(" = ", 1)[1].split("(")[0] for line in self.roundtrip(kernel).splitlines() if " = " in line]
        self.assertEqual(" ".join(c for c in calls if c != "read"), want + " pack")
        fpu = next(o for o in kernel.lower(to="trace").ops if o.kind == "FPU")
        self.assertEqual("".join(x.space for x in fpu.src[-2:]), banks)
        self.assertEqual(bh.check(kernel, ref).verdict, bh.EQUAL)
    # acc + a.elwmul(b) accumulates on the FPU: no zero, and no SFPU add.
    acc = bh.build_kernel(_elementwise, tile, tile, bh.dram((4, 16, 16)), cores=1, op="elwmul", T="right", fidelity=2)
    text = self.roundtrip(acc)
    self.assertIn("mul(%v", text)
    self.assertIn("fidelity=2", text)
    self.assertNotIn("zero", text)
    self.assertEqual(text.count("lanes("), 1)
    self.assertEqual(bh.check(acc, lambda a, b, c: c * 2.0 + a * b.transpose(-1, -2)).verdict, bh.EQUAL)
    # A loop of products is one MOP per trip's phases, and the precision report prices the phases as it does for MVMUL.
    report = bh.precision.analyze(bh.build_kernel(_elementwise, tile, tile, cores=1, op="elwmul", fidelity=1).lower(to="select"))
    fpu = next(o for o in report.ops if o.unit == "fpu")
    self.assertEqual(fpu.kind, "elwmul bf16xbf16 HiFi1")
    self.assertTrue(any(q.code == "elwmul_hifi1_partial_omit" for q in fpu.quirks))
    self.assertEqual(next(o for o in bh.precision.analyze(bh.build_kernel(_elementwise, tile, tile, cores=1, op="elwsub").lower(to="select")).ops
                          if o.unit == "fpu").kind, "elwsub")
    g = bh.Graph("errors", cores=1)
    a, b = g.l1((4, 16, 16), dtypes.bf16), g.l1((4, 16, 16), dtypes.bf16)
    with self.assertRaisesRegex(ValueError, "the left one"): a.elwsub(b.T)
    with self.assertRaisesRegex(ValueError, "one operand"): a.T.elwmul(b.T)
    with self.assertRaisesRegex(TypeError, "pack math operands first"): (a + 1.0).elwmul(b)
    with self.assertRaisesRegex(ValueError, "matching full faces"): a.elwmul(g.l1((2, 16, 16), dtypes.bf16))

  def test_l1_versions(self):
    # Math reads an L1 value when it runs. A pack into that buffer runs the pending reads of it first, and math written after
    # the pack is a different node even where the expression is the same.
    def versions(g, x):
      buf = g.l1(x)
      buf[...] = x * 2.0
      before = buf * 3.0
      buf[...] = x + 1.0
      out = g.dram(x)
      out[...] = before + buf * 3.0
      return out
    kernel = bh.build_kernel(versions, bh.l1((16, 16)), cores=1)
    self.roundtrip(kernel)
    self.assertEqual(bh.check(kernel, lambda x: x * 6 + (x + 1) * 3).verdict, bh.EQUAL)

  def test_random_dags(self):
    # Any lane DAG compiles: the pass search splits what the LRegs cannot hold and the frontend spills what Dst cannot.
    for seed in range(30):
      faces, ops, outputs = (1, 2, 3)[seed % 3], 6 + seed, 1 + seed % 4
      with self.subTest(seed=seed):
        args = [bh.Buffer((faces, 16, 16), dtypes.f32) for _ in range(2)]
        kernel = bh.build_kernel(_dag_kernel, *args, cores=1, seed=seed, ops=ops, outputs=outputs)
        self.assertTrue(kernel.lower().binary.image)

  def test_macro_precision(self):
    # Alone before a consumer, a fast exponential is cheapest as its load macro. That form is coarser and the report says so.
    # A macro overwrites its operand, so where the operand is read again the function is compiled into LRegs.
    for again in (False, True):
      g = bh.Graph("macro", cores=1)
      x = g.input(bh.l1((16, 16)))
      kernel = g.build((x.exp(fast=True) * (x if again else -0.25)).pack())
      sel = kernel.lower(to="select")
      self.assertEqual(any(o.arg.macro for o in sel.ops if o.kind == "SFPU"), not again)
      (op,) = [o for o in kernel.lower().precision().ops if o.kind == "exp_fast"]
      self.assertEqual([q.code for q in op.quirks], ["sfpu_exp_fast" if again else "sfpu_exp_macro"])
      self.assertAlmostEqual(op.rel_err, 7.539586e-5 if again else 3.13e-2)

  def test_auto_spill(self):
    for n in (8, 9, 17):
      kernel = bh.build_kernel(_spill, bh.Buffer((n, 16, 16), dtypes.f32), cores=1)
      self.roundtrip(kernel)
      notes = [s for s in kernel.trace.lowering_notes if "auto-spilled" in s]
      self.assertEqual(bool(notes), n > 8)
      with redirect_stdout(io.StringIO()) as report: kernel.explain()
      for note in notes: self.assertIn(note, report.getvalue())
      spills = [o.dst[0] for o in kernel.trace.ops if o.kind == "PACK"][:-1]
      self.assertEqual(len(notes), len(spills))
      for x in spills:
        self.assertEqual((x.dtype, x.depth), (dtypes.f32, 1))
        self.assertTrue(any(o.kind == "UNPACK" and o.src[0] is x for o in kernel.trace.ops))
      self.assertEqual(bh.check(kernel, lambda x: (x + 1).sum(axis=0), probe=True).verdict, bh.PROBED_OK)

  def test_spill_loop_invariants(self):
    g = bh.Graph("invariants", cores=1)
    src = g.input(bh.l1((9, 16, 16)))
    values = [(x + 1).eval() for x in src]
    for _, carry in g.loop(4, carry=dict(total=bh.zeros((16, 16)))):
      carry.next(total=carry.total + sum(values))
    kernel = g.build(carry.total.pack())
    self.roundtrip(kernel)
    self.assertTrue(any(o.kind == "UNPACK" and o.scope for o in kernel.trace.ops))
    self.assertEqual(bh.check(kernel, lambda x: (x + 1).sum(axis=0) * 4, probe=True).verdict, bh.PROBED_OK)

  def test_scalar_where(self):
    g = bh.Graph("arms", cores=2)
    x = g.input(bh.l1((16, 16)))
    kernel = g.build((g.core.id == 0).where(x.exp(), x.log2()).pack())
    self.roundtrip(kernel)
    self.assertEqual([o.kind for o in kernel.trace.ops], ["IF", "UNPACK", "SFPU", "ELSE", "UNPACK", "SFPU", "END", "PACK"])
    g = bh.Graph("diagonal", cores=1)
    x, out = g.input(bh.l1((16, 16))), g.dram((2, 16, 16))
    for i in g.loop(2):
      s = x + 1
      out[i] = (i == 0).where((bh.lane_row() < bh.lane_col()).where(-1e30, s), s)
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
    for _ in g.blocks(8, 2, first=2, last=2): buf[...] += bh.full((16, 16), 1.)
    self.assertEqual([o.arg[1].arg for o in g.build(buf).trace.ops if o.kind == "PACK"], [0, 1, 1])
    buf = g.l1((16, 16), dtypes.f16)
    with self.assertRaisesRegex(ValueError, "FP16 Pack_L1_Acc"): buf[...] += bh.zeros((16, 16))

  def test_attn_fwd(self):
    for bs, hq, hkv, hdt in ((1, 4, 2, 2), (2, 4, 2, 2), (1, 8, 2, 4), (1, 32, 8, 4)):
      with self.subTest(bs=bs, hq=hq, hdt=hdt):
        args = [bh.Buffer((bs, 4, h, hdt, 16, 16), dtypes.bf16) for h in (hq, hkv, hkv)]
        kernel = bh.build_kernel(authored.attn_fwd, *args, cores=hq)
        self.oracle(kernel, llama.make_attn_fwd(hq).lower(*args, to="trace"))
        # Each effect emits only the math it needs, so the scores and running sums fit Dst without spilling even at hdt=4.
        self.assertFalse([note for note in kernel.trace.lowering_notes if "auto-spilled" in note])
        if bs == 1 and hq <= 8:
          self.assertEqual(bh.check(kernel, _ref_attn, fidelity=3, narrow=True, probe=True).verdict, bh.PROBED_OK)

  def test_decode_slice(self):
    for name, (args, kernel, hand) in _slice_args().items():
      with self.subTest(name=name):
        built = kernel.build(*args)
        self.oracle(built, hand.lower(*args, to="trace"))
        self.assertTrue(built.trace.params)
        # The hand kernels clamp their indices, the authored ones narrow their params instead: compare on the authored bounds.
        # embed_token's hand kernel clamps outside its guard, so only probing matches it.
        bounds = {n: bh.Param(n, "i", bounds=(lo, hi)) for n, lo, hi in built.trace.params}
        probe = name == "embed_token"
        self.assertEqual(bh.compare(hand, kernel, *args, probe=probe, **bounds).verdict, bh.PROBED_OK if probe else bh.EQUAL)
        self.assertEqual(bh.audit_precision(kernel, *args), bh.audit_precision(built))
        self.assertEqual(bh.lift_kernel(kernel, *args).shapes, bh.lift_kernel(hand.lower(*args, to="trace")).shapes)
    args, kernel, _ = _slice_args()["inkling_embed"]
    trace = kernel.build(*args).trace
    refs = [r for o in trace.ops for x in o.src for r in load_refs(x.offset)]
    defined = {x.id: x for o in trace.ops for x in o.dst}
    self.assertTrue(refs)
    self.assertTrue(all(r.id in defined and r.owner is defined[r.id].owner for r in refs))

  def test_param_bounds(self):
    x, ids = bh.Buffer((8, 16, 16)), bh.Buffer((1, 16, 16), dtypes.i32)
    for shift in (0, 3, -2):
      with self.subTest(shift=shift):
        trace = bh.build_kernel(_pick, x, ids, cores=1, shift=shift).trace
        # Inferred from the axis, intersected with explicit bounds, or the full range for a param that indexes nothing.
        # 2 * (i + 2) - r is in [4, 6] - r, so r is in [-1, 4].
        self.assertEqual(trace.params, (("p", -shift, 7 - shift), ("q", 2, 7), ("r", -1, 4), ("free", -(1 << 31), (1 << 31) - 1)))
        # Only the loaded scalar is clamped in the kernel.
        clamps = {id(v): v for o in trace.ops for m in (*o.src, *o.dst) for v in authored_ir._walk(m.offset) if v.op == "clamp"}
        self.assertEqual([load_refs(v) != () for v in clamps.values()], [True])
    with self.assertRaisesRegex(IndexError, r"p needs \[0, 8\).*bh.kernel"):
      g = bh.Graph("direct", cores=1)
      x = g.input(bh.Buffer((8, 16, 16)))
      out = g.dram(x[0])
      out[...] = x[g.param("p")].read()
      g.build(out)
    with self.assertRaisesRegex(IndexError, "outside"):
      g = bh.Graph("modulo", cores=1)
      g.input(bh.Buffer((8, 16, 16)))[g.param("p", 0) % 16]

  def test_build_cache(self):
    tile = bh.l1((4, 16, 16), dtypes.bf16)
    a = bh.kernel(authored.two_products, cores=4, trips=17).build(tile, tile)
    self.assertIs(bh.kernel(authored.two_products, cores=4, trips=17).build(tile, tile), a)
    self.assertIs(bh.build_kernel(authored.two_products, tile, tile, cores=4, trips=17), a)
    for other in (bh.kernel(authored.two_products, cores=4, trips=18).build(tile, tile),
                  bh.kernel(authored.two_products, cores=2, trips=17).build(tile, tile),
                  bh.kernel(authored.two_products, cores=4, trips=17).build(tile, bh.l1((4, 16, 16), dtypes.f32))):
      self.assertIsNot(other, a)
    with self.assertRaisesRegex(TypeError, "not hashable"): bh.kernel(authored.two_products, trips=[17])
    k = bh.kernel(_offset, cores=1)
    x = bh.Buffer((16, 16))
    self.assertEqual(k.build(x).trace.params, (("n", 0, 15),))
    narrowed = k.build(x, n=bh.Param("n", "i", bounds=(2, 5)))
    self.assertEqual(narrowed.trace.params, (("n", 2, 5),))
    self.assertIs(k.build(x, n=3), k.build(x))
    self.assertIsNot(narrowed, k.build(x))

  def test_launch_scalars(self):
    k = bh.kernel(_offset, cores=1)
    x = bh.Buffer((16, 16))
    self.roundtrip(k.build(x))
    traced = bh.trace(lambda x: k(x, n=7), x)
    self.assertEqual(traced.kernels[0].program.params, (("n", 0, 15),))
    report = bh.precision.trace(lambda x: k(x, n=7), x)
    self.assertEqual(len(report.kernels), 1)
    with self.assertRaisesRegex(ValueError, "outside control flow"):
      g = bh.Graph("late", cores=1)
      for _ in g.loop(2): g.param("n", 0, 4)
    with self.assertRaisesRegex(ValueError, "empty param"): bh.Graph("empty", cores=1).param("n", 3, 3)

  def test_optional_input(self):
    k = bh.kernel(_maybe_bias, cores=1)
    x = bh.Buffer((16, 16))
    plain, biased = k.build(x, None), k.build(x, x)
    self.assertEqual((len(plain.trace.inputs), len(biased.trace.inputs)), (1, 2))
    self.assertEqual(plain.lower(x, None).binary, k.lower(x, None).binary)
    self.assertEqual(bh.check(plain, lambda x: x).verdict, bh.EQUAL)
    self.assertEqual(bh.check(k, lambda x, b: x + b, x, x).verdict, bh.EQUAL)
    with self.assertRaisesRegex(TypeError, "expected 1 input"): plain.lower(x, x)

  def test_persistent_and_in_place(self):
    x = bh.Buffer((2, 16, 16))
    persist = bh.build_kernel(_persist, x, cores=2)
    self.roundtrip(persist)
    self.assertEqual([o.space for o in persist.trace.outputs], ["L1"])
    bump = bh.build_kernel(_bump, x, cores=1)
    self.roundtrip(bump)
    self.assertEqual((bump.trace.updates, bump.trace.return_count), (((0, 0),), 0))
    self.assertEqual(bh.check(bump, lambda x: x + 1).verdict, bh.EQUAL)

  def test_intrinsics(self):
    @dsl.kernel(cores=1)
    def hand(x: bh.l1((16, 16))):
      a = x.unpack_dst()
      v = bh.sfpu.setexp(a, 127) + (bh.lane() & 1).cast(dtypes.f32)
      return bh.stack(bh.where(bh.lane() < 4, v, 0.), bh.sfpu.exman(a).cast(dtypes.f32)).pack()
    self.twin(bh.build_kernel(_intrinsics, bh.l1((16, 16)), cores=1), hand)

    @dsl.kernel(cores=1)
    def add(a: bh.l1((2, 16, 16), dtypes.bf16), b: bh.l1((2, 16, 16), dtypes.bf16)):
      return bh.elwadd(a.unpack_b(), b.unpack_a(T=True)).pack()
    tile = bh.l1((2, 16, 16), dtypes.bf16)
    kernel = bh.build_kernel(_elwadd, tile, tile, cores=1)
    self.twin(kernel, add)
    self.assertEqual(bh.compare(add, kernel).verdict, bh.EQUAL)

  def test_movement_and_pack_options(self):
    @dsl.kernel(cores=4)
    def hand(x: bh.dram((2, 16, 16), dtypes.bf16), local: bh.l1((16, 16))):
      c = bh.core
      base = c.y // 2 * 2
      shared = x[c.y // 2].multicast(to=bh.rect(0, base, 1, 2, root=(0, base + 1), noc=1), depth=2)
      peer = local.send(to=(0, c.y ^ 1))
      up = local.send(to=(0, c.y + 1), source=(0, c.y - 1), when=c.y < 3, recv_when=c.y > 0)
      everyone = local.gather(root=(0, 0), at=c.id, count=4)
      rest = up.gather(root=(0, 0), at=c.id - 1, count=3, when=c.id > 0, root_when=c.id == 0)
      swapped = peer.exchange()
      s, w, u = shared.unpack_dst(), swapped.unpack_dst(), up.unpack_dst()
      v = (s + w).eval() * u
      # The graph frontend computes all three packed values in one run of lane operations, then packs.
      rounded = v.exp(fast=True).stoch_round(dtypes.bf16)
      bits = (v.bitcast(dtypes.i32) & 0x7fffffff).bitcast(dtypes.f32) + v.cast(dtypes.i32).cast(dtypes.f32)
      a = v.pack(dtypes.bf16, round=False, relu=True)
      return a, rounded.pack(layout=bh.ROW_MAJOR), bits.pack(depth=2), everyone, rest
    self.twin(bh.build_kernel(_moves, bh.Buffer((2, 16, 16), dtypes.bf16), bh.l1((16, 16)), cores=4), hand)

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

  def test_fpu_elementwise(self):
    rng = np.random.default_rng(7)
    def run(data, **options):
      args = [self.upload(x, layout=bh.TILED) for x in data]
      kernel = bh.build_kernel(_elementwise, *args, cores=1, **options)
      out = kernel(*args)
      self.addCleanup(out.free)
      return out.numpy(), kernel
    for dt in (ml_dtypes.bfloat16, np.float32, np.float16):
      with self.subTest(dtype=np.dtype(dt).name):
        # Quarters are exact in every format and at every fidelity.
        a, b = ((rng.integers(-8, 9, (4, 16, 16)) / 4).astype(dt) for _ in range(2))
        c = rng.integers(-8, 9, (4, 16, 16)).astype(np.float32)
        x, y, yt = a.astype(np.float32), b.astype(np.float32), b.astype(np.float32).swapaxes(-1, -2)
        np.testing.assert_array_equal(run((a, b), op="elwsub")[0], x - y)
        np.testing.assert_array_equal(run((a, b), op="elwsub", T="left")[0], x.swapaxes(-1, -2) - y)
        np.testing.assert_array_equal(run((a, b), op="elwadd", T="left")[0], x.swapaxes(-1, -2) + y)
        np.testing.assert_array_equal(run((a, b), op="elwmul")[0], x * y)
        np.testing.assert_array_equal(run((a, b), op="elwmul", T="right", fidelity=1)[0], x * yt)
        np.testing.assert_array_equal(run((a, b, c), op="elwmul", T="right")[0], c * 2 + x * yt)
        np.testing.assert_array_equal(run((a, b), op="elwmul", trips=8)[0], np.broadcast_to(x * y, (8, 4, 16, 16)))
        # Full mantissas: each phase count stays inside what the precision report states for the product and its two unpacks.
        a, b = (rng.standard_normal((4, 16, 16)).astype(dt) for _ in range(2))
        want = a.astype(np.float64) * b.astype(np.float64)
        errors = []
        for fidelity in (1, 2, 3, 4):
          got, kernel = run((a, b), op="elwmul", fidelity=fidelity)
          report = bh.precision.analyze(kernel.lower(to="select"))
          bound = sum(o.rel_err for o in report.ops if o.unit in ("fpu", "unpack"))
          errors.append(np.max(np.abs(got - want) / np.abs(want)))
          self.assertLessEqual(errors[-1], bound * 1.01 + 2.0**-22, fidelity)
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[3], errors[1])

  def test_pass_search(self):
    # Random lane DAGs with shared values and several results: multi-output passes, splits and Dst reuse against NumPy.
    rng, multi = np.random.default_rng(5), 0
    for seed in range(24):
      faces, ops, outputs = (1, 2, 3)[seed % 3], 6 + seed, 1 + seed % 4
      with self.subTest(seed=seed):
        data = [(rng.integers(-16, 17, size=(faces, 16, 16)) / 2).astype(np.float32) for _ in range(2)]
        args = [self.upload(x, layout=bh.TILED) for x in data]
        kernel = bh.build_kernel(_dag_kernel, *args, cores=1, seed=seed, ops=ops, outputs=outputs)
        multi += sum(o.kind == "SFPU" and len(o.dst) > 1 for o in kernel.lower(to="select").ops)
        got = kernel(*args)
        got = got if isinstance(got, tuple) else (got,)
        for out in got: self.addCleanup(out.free)
        want = _random_dag(np.random.default_rng(seed), data, ops, outputs, np.maximum, np.minimum, np.where)
        self.assertEqual(len(got), len(want))
        for out, ref in zip(got, want): np.testing.assert_array_equal(out.numpy(), ref)
    self.assertGreater(multi, 0)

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

  def twin_run(self, name, data, launches):
    """Run the hand and authored kernels on identical inputs and require bitwise-equal buffers."""
    _, kernel, hand = _slice_args()[name]
    results = []
    for k in (hand, kernel):
      bufs = [self.upload(x, layout=bh.TILED) for x in data]
      outs = [k(*bufs, **scalars) for scalars in launches]
      fresh = [o for o in outs if isinstance(o, bh.Buffer) and all(o is not b for b in bufs)]
      for o in fresh: self.addCleanup(o.free)
      results.append([b.numpy() for b in bufs] + [o.numpy() for o in fresh])
    for a, b in zip(*results, strict=True): np.testing.assert_array_equal(a, b)
    return results[1]

  def test_decode_slice(self):
    rng = np.random.default_rng(7)
    bf = ml_dtypes.bfloat16
    lo, hi = (rng.standard_normal((64, 8, 4, 1, 16)).astype(bf) for _ in range(2))
    h = self.twin_run("embed_token", (lo, hi, np.zeros((8, 4, 1, 16), np.float32)), [dict(tok=5)])[2]
    np.testing.assert_array_equal(h, lo[5].astype(np.float32))
    h = self.twin_run("embed_token", (lo, hi, np.zeros((8, 4, 1, 16), np.float32)), [dict(tok=100)])[2]
    np.testing.assert_array_equal(h, hi[36].astype(np.float32))

    cache = [rng.standard_normal((4, 2, 2, 4, 16, 16)).astype(bf) for _ in range(2)]
    data = (*cache, rng.standard_normal((6, 2, 4, 1, 16)).astype(bf), rng.standard_normal((24, 4, 1, 16)).astype(np.float32),
            qwen.row_select_table())
    k_out, v_out = self.twin_run("kv_cache_append", data, [dict(pos=21), dict(pos=50)])[:2]
    for got, old in zip((k_out, v_out), cache):
      changed = np.argwhere((got.view(np.uint16) != old.view(np.uint16)).any(axis=(-1, -2)))
      self.assertTrue(set(map(tuple, changed[:, :1])) <= {(1,), (3,)})
    # pos takes its bounds from the cache, and the host rejects a position past it before anything runs.
    bufs = [self.upload(x, layout=bh.TILED) for x in data]
    with self.assertRaisesRegex(ValueError, r"pos=64 outside \[0, 63\]"): _slice_args()["kv_cache_append"][1](*bufs, pos=64)
    for got, old in zip((b.numpy() for b in bufs[:2]), cache): np.testing.assert_array_equal(got.view(np.uint16), old.view(np.uint16))

    table = rng.standard_normal((64, 36, 4, 1, 16)).astype(bf)
    tokens = rng.integers(0, 64, (8, 1, 16)).astype(np.int32)
    gamma = rng.uniform(0.5, 1.5, (36, 4, 1, 16)).astype(np.float32)
    streams = self.twin_run("inkling_embed", (table, tokens, gamma, np.zeros((9, 36, 4, 1, 16), np.float32)), [dict(pos=3)])[3]
    row = table[tokens[3, 0, 0]].astype(np.float32)
    ref = row / np.sqrt((row * row).mean() + 1e-6) * gamma
    np.testing.assert_allclose(streams[0], ref, rtol=1e-3, atol=1e-3)
    self.assertFalse(streams[1:].any())

  def test_launch_scalars(self):
    x = self.upload(np.arange(256, dtype=np.float32).reshape(16, 16), layout=bh.TILED)
    k = bh.kernel(_offset, cores=1)
    out = k(x, n=3)
    self.addCleanup(out.free)
    np.testing.assert_array_equal(out.numpy(), x.numpy() + 3)
    with self.assertRaisesRegex(ValueError, "outside"): k(x, n=16)
    with self.assertRaisesRegex(TypeError, "missing launch scalar"): k(x)

    @bh.jit(dynamic=("n",))
    def step(x, n): return k(x, n=n)
    for n in (2, 9):
      np.testing.assert_array_equal(step(x, n).numpy(), x.numpy() + n)

  def test_persistent_and_in_place(self):
    data = np.random.default_rng(3).standard_normal((2, 16, 16)).astype(np.float32)
    x = self.upload(data, layout=bh.TILED)
    out = bh.kernel(_persist, cores=2)(x)
    self.addCleanup(out.free)
    for w in range(2): np.testing.assert_array_equal(out.numpy(worker=w), data * (w + 1))
    workers = bh.device(0).all
    out = bh.kernel(_persist, cores=workers)(x)
    self.addCleanup(out.free)
    for w in (0, len(workers) - 1): np.testing.assert_array_equal(out.numpy(worker=w), data * (w + 1))
    self.assertIsNone(bh.kernel(_bump, cores=1)(x))
    np.testing.assert_array_equal(x.numpy(), data + 1)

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
