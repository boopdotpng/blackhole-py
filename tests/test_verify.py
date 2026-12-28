"""Offline checks of Stage 2 lifting, precision budgets, composition and counterexamples."""
from __future__ import annotations

import subprocess
import sys
import unittest

import tinybh as bh
from tinybh import dtypes
from examples import train_llama3 as llama
from examples.gdn import CORES, SPECS, gdn_step_sfpu
from examples.matmul_peak import KT, RM, RN, convert, matmul_peak
from examples.models import gdn as gdn_model
from tinybh.verify import EQUAL, Tensor, check, compare, grad_spec, trace, vjp_spec
from tinygrad import Ops


@bh.kernel(cores=1)
def _attention(g, query, keys_t, values, initial_max):
  q = query[0].read()
  for k, s in g.loop(keys_t.shape[0], carry=dict(m=initial_max[0].read(), l=bh.zeros((16, 16)), o=bh.zeros((16, 16)))):
    scores = q @ keys_t[k].read()
    peak = s.m.maximum(scores.max(over=bh.cols))
    scale, p = (s.m - peak).exp2(), (scores - peak).exp2()
    s.next(m=peak, l=s.l * scale + p.sum(over=bh.cols), o=s.o * scale + p.pack() @ values[k].read())
  result = g.dram((16, 16))
  result[...] = s.o / s.l
  return result


@bh.kernel(cores=1)
def _shuffle(g, data, *, op, args=()): return getattr(data.read(), op)(*args).pack()


@bh.kernel(cores=1)
def _rotary(g, data, cos, sin): return data.read().rope(cos.read(), sin.read()).pack()


@bh.kernel(cores=4)
def _pipeline(g, x, *, depth):
  out, middle = g.dram(x), g.core[1:3]
  feed = g.channel((16, 16), x.dtype, depth=depth, src=0, dst=middle)
  done = g.channel((16, 16), x.dtype, depth=depth, src=middle, dst=3)
  with g.role(0):
    for i in g.loop(x.shape[0]): feed.push(x[i].read(), to=1 + i % 2)
  with g.role(middle) as rank:
    for i in g.loop(x.shape[0] // 2): done.push((feed.pop() + bh.splat(rank, (16, 16)).cast(dtypes.f32)).pack())
  with g.role(3):
    for i in g.loop(x.shape[0]): out[i] = done.pop(from_=1 + i % 2)
  return out


def _ref_gdn(state, q, k, v, gates):
  state = state.permute(0, 1, 3, 2, 4).reshape(16, 64, 64)
  ns, out = gdn_model.step(state, q.reshape(16, 64), k.reshape(16, 64), v[..., 0].reshape(16, 64), gates[:, 0, :3])
  return ns.reshape(16, 4, 16, 4, 16).permute(0, 1, 3, 2, 4), out.reshape(16, 4, 16, 1).expand(v.shape)


_GDN_ASSUME = {3: lambda v: v[..., :1].expand(v.shape)}


def _ref_matmul_peak(a, b):
  cols, rows = bh.P150.shape
  left = a.permute(0, 1, 3, 2, 4).reshape(1, rows, RM, 1, 64, KT * 16)
  right = b.reshape(cols, 1, 1, RN, KT * 16, 64)
  return (left @ right).reshape(cols * rows, RM, RN, 64, 64)[:bh.P150.workers]


class TestExamplesVerify(unittest.TestCase):
  def test_attention(self):
    def ref(q, kt, v, init_max):
      m = init_max[0]
      l = o = m * 0.
      for k in range(4):
        scores = q[0] @ kt[k]
        peak = m.maximum(scores.max(-1, keepdim=True))
        scale, p = (m - peak).exp2(), (scores - peak).exp2()
        m, l, o = peak, l * scale + p.sum(-1, keepdim=True), o * scale + p @ v[k]
      return o / l
    q, m, kv = bh.Buffer((1, 16, 16), dtypes.bf16), bh.Buffer((1, 16, 16)), bh.Buffer((4, 16, 16), dtypes.bf16)
    self.assertEqual(check(_attention, ref, q, kv, kv, m, tf32=True).verdict, EQUAL)

  def test_llama3_attn_fwd(self):
    def ref(q, k, v):
      bs, st, hq, hdt, _, _ = q.shape
      seq, hd, group = st * 16, hdt * 16, hq // k.shape[2]
      def heads(x): return x.permute(0, 2, 1, 4, 3, 5).reshape(bs, x.shape[2], seq, hd)
      k, v = (heads(x).repeat_interleave(group, dim=1) for x in (k, v))
      scores = (heads(q) @ k.transpose(-1, -2)) * hd**-0.5
      pos = Tensor.arange(seq)
      scores = (pos[:, None] >= pos).where(scores, -float("inf"))
      out = (scores.softmax(-1) @ v).reshape(bs, hq, st, 16, hdt, 16).permute(0, 2, 1, 4, 3, 5)
      lse = scores.logsumexp(-1).reshape(bs, hq, st, 16, 1).transpose(1, 2).expand(bs, st, hq, 16, 16)
      return out, lse
    c = llama.LLAMA3_TINY
    hq, hkv = c.num_attention_heads, c.num_key_value_heads
    args = [bh.Buffer((1, 2, h, c.hdt, 16, 16), dtypes.bf16) for h in (hq, hkv, hkv)]
    self.assertEqual(check(bh.kernel(llama.attn_fwd, cores=hq), ref, *args, fidelity=3, narrow=True).verdict, EQUAL)

  def test_llama3_embed_bwd_sparse(self):
    c = llama.LLAMA3_TINY
    tr = trace(bh.kernel(llama.embed_bwd_sparse, cores=c.db), bh.Buffer((8, c.db, 4, 16, 1, 16)),
               bh.Buffer((8, 1, 16), dtypes.i32), bh.Buffer((c.db, c.vt, 4, 16, 1, 16)))
    self.assertEqual(tr.math.shapes, ((c.db, c.vt, 4, 16, 1, 16),))
    self.assertIn("cannot invert load_l1-dependent write offset", tr.opaque[0])

  def test_convert_uneven_shard(self):
    for n in (11, 293):
      res = check(bh.kernel(convert, dtype=dtypes.bf16), lambda x: x, bh.Buffer((n, 4, 16, 16)))
      self.assertEqual(res.verdict, EQUAL)
      pack_ops = [o for o in res.precision.kernels[0].ops if o.unit == "pack"]
      self.assertTrue(pack_ops and all(not o.intermediate for o in pack_ops))

  def test_gdn_against_model(self):
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(bh.kernel(gdn_step_sfpu, cores=CORES), _ref_gdn, *SPECS)
    res = check(bh.kernel(gdn_step_sfpu, cores=CORES), _ref_gdn, *SPECS, assume=_GDN_ASSUME)
    self.assertEqual((res.verdict, res.precision.bits_off), (EQUAL, 0.0))

  def test_corrupted_gdn_state_detected(self):
    def wrong(state, q, k, v, gates): return state, _ref_gdn(state, q, k, v, gates)[1]
    with self.assertRaisesRegex(ValueError, "UNKNOWN at output 0"):
      check(bh.kernel(gdn_step_sfpu, cores=CORES), wrong, *SPECS, assume=_GDN_ASSUME)

  def test_matmul_peak_138_cores_equal(self):
    cols, rows = bh.P150.shape
    for dtype, fidelity in ((dtypes.f16, 4), (dtypes.bfp4, 1)):
      args = bh.Buffer((rows, RM, KT, 64, 16), dtype), bh.Buffer((cols, RN, KT, 16, 64), dtype)
      impl = bh.kernel(matmul_peak, fidelity=fidelity)
      with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*narrow_pack"):
        check(impl, _ref_matmul_peak, *args)
      res = check(impl, _ref_matmul_peak, *args, narrow=True)
      self.assertEqual((res.verdict, res.trace.kernels[0].program.cores), (EQUAL, 138))
      self.assertFalse(any(q.code.endswith("_partial_omit") for q in res.precision.quirks))
      reductions = [u for u in res.trace.math.outputs[0].toposort() if u.op is Ops.REDUCE]
      self.assertEqual(len(reductions), 1)
      self.assertEqual([r.src[0].arg for r in reductions[0].src[1:]], [4096])


def _mm(g, x, w, fidelity=None):
  for k, s in g.loop(x.shape[0], carry=dict(acc=bh.zeros((16, 16)))):
    s.next(acc=s.acc + x[k].read().matmul(w[k].read(), fidelity=fidelity))
  return s.acc


def _ref_mm(x, w): return x.permute(1, 0, 2).reshape(16, -1) @ w.reshape(-1, 16)


class TestCompositionAndCompare(unittest.TestCase):
  def test_two_stage_jit_vs_fused(self):
    @bh.kernel(cores=1)
    def mm(g, x, w): return _mm(g, x, w).pack()
    @bh.kernel(cores=1)
    def relu(g, y): return y.pack(relu=True)
    @bh.kernel(cores=1)
    def fused(g, x, w): return _mm(g, x, w).pack(relu=True)
    @bh.jit
    def two_stage(x, w): return relu(mm(x, w))

    inputs = (bh.Buffer((64, 16, 16), dtypes.bf16), bh.Buffer((64, 16, 16), dtypes.bf16))
    res = check(two_stage, lambda x, w: _ref_mm(x, w).relu(), *inputs)
    self.assertEqual((res.verdict, len(res.trace.kernels)), (EQUAL, 2))
    cmp_res = compare(two_stage, fused, *inputs)
    self.assertEqual((cmp_res.verdict, cmp_res.static_delta["kernels"]), (EQUAL, (2, 1)))

  def test_fidelity_and_compare(self):
    @bh.kernel(cores=1)
    def hi(g, x, w): return _mm(g, x, w, 3).pack()
    @bh.kernel(cores=1)
    def lo(g, x, w): return _mm(g, x, w, 2).pack()

    pair = [bh.Buffer((2, 16, 16), dtypes.bf16)] * 2
    for budget in (None, 3):
      with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*fidelity"):
        check(lo, _ref_mm, *pair, fidelity=budget)
    self.assertEqual(check(lo, _ref_mm, *pair, fidelity=2).verdict, EQUAL)
    result = compare(hi, lo, *pair)
    only_a, only_b = result.precision_diff
    self.assertEqual((result.verdict, only_a, [o.kind for o in only_b]), (EQUAL, (), ["mma bf16xbf16 HiFi2"]))

  def test_grad_and_vjp(self):
    @bh.kernel(cores=1)
    def twice(g, x): return (x.read() * 2.).pack()
    @bh.kernel(cores=1)
    def mul(g, x, y): return (x.read() * y.read()).pack()
    @bh.kernel(cores=1)
    def backward(g, dy, x): return (dy.read() * x).pack()
    def train(dy, x): return mul(x, x), backward(dy, twice(x))

    x, dy = bh.Buffer((16, 16)), bh.Buffer((16, 16))
    self.assertEqual(check(twice, grad_spec(lambda x: (x*x).sum(), return_loss=False), x).verdict, EQUAL)
    res = check(train, vjp_spec(lambda x: x*x, return_out=True), dy, x)
    self.assertEqual((res.verdict, len(res.trace.kernels)), (EQUAL, 3))

  def test_hidden_update_propagates(self):
    @bh.kernel(cores=1)
    def update(g, x): x[1] = (x[1].read() * 2.).pack()
    @bh.kernel(cores=1)
    def get(g, x): return x[1].read()
    def pipeline(x):
      assert update(x) is None
      return get(x)
    self.assertEqual(check(pipeline, lambda x: x[1] * 2., bh.Buffer((3, 16, 16))).verdict, EQUAL)


class TestPrecisionAudit(unittest.TestCase):
  def test_approx_sfpu(self):
    @bh.kernel(cores=1)
    def fast(g, x): return x.read().silu(fast=True).pack()
    x = bh.Buffer((2, 16, 16))
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*approx"): check(fast, lambda x: x.silu(), x)
    self.assertEqual(check(fast, lambda x: x.silu(), x, approx=True).verdict, EQUAL)

  def test_tf32(self):
    @bh.kernel(cores=1)
    def mm(g, x, w): return _mm(g, x, w).pack()
    pair = [bh.Buffer((2, 16, 16))] * 2
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*tf32_trunc"): check(mm, _ref_mm, *pair)
    self.assertEqual(check(mm, _ref_mm, *pair, tf32=True).verdict, EQUAL)

  def test_narrow_intermediate_across_kernels(self):
    def pipeline(x): return bh.kernel(convert, dtype=dtypes.f32)(bh.kernel(convert, dtype=dtypes.bf16)(x))
    x = bh.Buffer((3, 16, 16))
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*narrow_pack"): check(pipeline, lambda x: x, x)
    self.assertEqual(check(pipeline, lambda x: x, x, narrow=True).verdict, EQUAL)


class TestSoundness(unittest.TestCase):
  def test_wrong_index_and_shape(self):
    @bh.kernel(cores=4)
    def buggy(g, x, bias):
      out, b = g.dram(x), bias.read()
      for i in g.shard(x.shape[0]): out[i] = (x[0].read() + b).silu().pack(dtypes.bf16)
      return out
    args = bh.Buffer((11, 16, 16), dtypes.bf16), bh.Buffer((16, 16))
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): check(buggy, lambda x, b: (x + b).silu(), *args)
    with self.assertRaisesRegex(ValueError, "DIFFERENT: expected output shapes"): check(buggy, lambda x, b: (x + b).silu()[:5], *args)

  def test_bad_l1_acc_predicate(self):
    @bh.kernel(cores=1)
    def bad(g, x):
      buf = g.l1((16, 16))
      for k in g.loop(4): x[k].read().pack(to=buf, add=k > 1)
      return buf
    x = bh.Buffer((4, 16, 16))
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): check(bad, lambda x: x.sum(0), x)
    self.assertEqual(check(bad, lambda x: x[1:].sum(0), x).verdict, EQUAL)

  def test_guarded_writes_and_branch_joins(self):
    @bh.kernel(cores=4)
    def guarded(g, x):
      out, v = g.dram(x), x[g.core.id].read()
      with g.when(g.core.id < 2): out[g.core.id] = v.pack()
      with g.otherwise(): out[g.core.id] = (v * 2.).pack()
      return out
    @bh.kernel(cores=4)
    def joined(g, x):
      out, v = g.dram(x), x[g.core.id].read()
      out[g.core.id] = (g.core.id < 2).where(v, v * 2.)
      return out
    x = bh.Buffer((4, 16, 16))
    for impl in (guarded, joined):
      with self.assertRaisesRegex(ValueError, "UNKNOWN"): check(impl, lambda x: x, x)
      self.assertEqual(check(impl, lambda x: Tensor.cat(x[:2], x[2:] * 2., dim=0), x).verdict, EQUAL)

  def test_folds_and_overwrite(self):
    @bh.kernel(cores=1)
    def swap(g, x):
      for k, s in g.loop(4, carry=dict(a=bh.zeros((16, 16)), b=bh.zeros((16, 16)))):
        v = x[k].read()
        s.next(a=s.b + v, b=s.a + v * 2.)
      return s.a.pack()
    @bh.kernel(cores=1)
    def cross(g, x):
      v = x.read()
      for _, s in g.loop(2, carry=dict(acc=v)): s.next(acc=s.acc.bcast(row=0) + v)
      return s.acc.pack()
    @bh.kernel(cores=1)
    def last(g, x):
      for k, s in g.loop(4, carry=dict(acc=bh.zeros((16, 16)))): s.next(acc=x[k].read())
      return s.acc.pack()
    x4, x1 = bh.Buffer((4, 16, 16)), bh.Buffer((16, 16))
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): check(swap, lambda x: x.sum(0), x4)
    self.assertEqual(check(swap, lambda x: x[0]*2 + x[1] + x[2]*2 + x[3], x4).verdict, EQUAL)
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): check(cross, lambda x: x * 3, x1)
    self.assertEqual(check(cross, lambda x: x[:1] * 2 + x, x1).verdict, EQUAL)
    self.assertEqual(check(last, lambda x: x[-1], x4).verdict, EQUAL)

  def test_lanes_masks_and_padded_sum(self):
    @bh.kernel(cores=1)
    def add_lane(g, x): return (x.read() + bh.lane().cast(dtypes.f32)).pack()
    @bh.kernel(cores=1)
    def triangle(g, x): return (bh.lane_row() >= bh.lane_col()).where(x.read(), -1e30).pack()
    @bh.kernel(cores=1)
    def mask(g, x): return (bh.lane_col() < bh.splat(g.param("rem", 0, 17))).where(x.read(), 0.).pack()
    @bh.kernel(cores=1)
    def from_l1(g, x, counts): return (bh.lane_col() < bh.splat(counts.read().scalar(3))).where(x.read(), 0.).pack()
    @bh.kernel(cores=1)
    def total(g, x): return x.read().exp().sum().pack()

    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(add_lane, lambda x: x + Tensor.arange(16).float(), bh.Buffer((4, 16)))
    self.assertEqual(check(add_lane, lambda x: x + Tensor.arange(64).float().reshape(4, 16), bh.Buffer((4, 16))).verdict, EQUAL)
    def tri_spec(x): return (Tensor.arange(x.shape[-2])[:, None] >= Tensor.arange(16)).where(x, -1e30)
    for rows in (1, 2, 4, 8, 16):
      with self.subTest(rows=rows): self.assertEqual(check(triangle, tri_spec, bh.Buffer((2, rows, 16))).verdict, EQUAL)
    def col_spec(x, rem): return (Tensor.arange(16) < rem).where(x, 0.)
    self.assertEqual(check(mask, lambda x: col_spec(x, bh.UOp.variable("rem", 0, 16)), bh.Buffer((1, 16))).verdict, EQUAL)
    self.assertEqual(check(from_l1, lambda x, counts: col_spec(x, counts[0, 3]), bh.Buffer((1, 16)), bh.Buffer((1, 16), dtypes.i32)).verdict, EQUAL)
    buf = bh.Buffer((1, 4), dtypes.bf16, _face=1, valid=(1, 60))
    self.assertEqual(check(total, lambda x: x.exp().sum().reshape(1, 1).expand(1, 16), buf).verdict, EQUAL)

  def test_incomplete_exchange_and_threshold(self):
    @bh.kernel(cores=4)
    def partial(g, x):
      out = g.dram(x)
      with g.when(g.core.id < 2): out[g.core.id] = x[g.core.id].read()
      return out
    @bh.kernel(cores=1)
    def peer(g, x): return x.read().exchange()
    @bh.kernel(cores=1)
    def bad_softplus(g, x):
      v = x.read()
      return (v > 20.).where(-999., (1. + v.exp()).log()).pack()

    with self.assertRaisesRegex(ValueError, "UNKNOWN.*written"): check(partial, lambda x: x, bh.Buffer((4, 16, 16)))
    self.assertIn("exchange", trace(peer, bh.Buffer((16, 16))).summary())
    with self.assertRaisesRegex(ValueError, "UNKNOWN.*exchange"): compare(peer, peer, bh.Buffer((16, 16)))
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): check(bad_softplus, lambda x: x.softplus(), bh.Buffer((16, 16)))

  def test_i32_scalar_stats_and_transpose(self):
    @bh.kernel(cores=1)
    def add(g, x): return (x.read() + 7).pack()
    @bh.kernel(cores=1)
    def lookup(g, x, table): return table[x.read().pack(dtypes.i32).scalar(0).clamp(0, 7)].read()
    @bh.kernel(cores=1)
    def stats(g, x):
      v = x.read()
      return bh.stack(v.sum(over=bh.cols), v.max(over=bh.cols)).pack(), v.max(over=bh.rows).pack(), v.max().pack()
    @bh.kernel(cores=1)
    def transpose(g, x): return x.read().T.pack(layout=bh.ROW_MAJOR)

    self.assertEqual(check(add, lambda x: x + 7, bh.Buffer((1, 16), dtypes.i32)).verdict, EQUAL)
    self.assertEqual(check(lookup, lambda x, tab: tab[x[0, 0].int().clip(0, 7)], bh.Buffer((1, 16)), bh.Buffer((8, 1, 16))).verdict, EQUAL)
    def ref_stats(x):
      rows = Tensor.stack(x.sum(1, keepdim=True).expand(x.shape), x.max(1, keepdim=True).expand(x.shape))
      return rows, x.max(0, keepdim=True), x.max().reshape(1, 1).expand(1, 16)
    self.assertEqual(check(stats, ref_stats, bh.Buffer((16, 16))).verdict, EQUAL)
    self.assertEqual(check(transpose, lambda x: x.permute(2, 0, 1).reshape(16, 32), bh.Buffer((2, 16, 16), dtypes.bf16)).verdict, EQUAL)

  def test_runtime_isolation(self):
    code = ("import sys, tinybh.runtime, tinybh.compiler.authored; "
            "assert 'tinygrad' not in sys.modules and 'tinybh.verify' not in sys.modules")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    self.assertEqual(proc.returncode, 0, proc.stderr)


class TestCollectivesVerify(unittest.TestCase):
  def test_multicast_and_send(self):
    @bh.kernel(cores=16)
    def broadcast(g, x):
      out, v = g.dram(x), x[g.core.id].read()
      out[g.core.id] = (v + v.multicast(to=g.core.all, root=(0, 0))).pack()
      return out
    @bh.kernel(cores=20)
    def swap(g, x):
      out, v = g.dram(x), x[g.core.id].read()
      out[g.core.id] = (v - v.send(to=((g.core.x + 1) % 2, g.core.y))).pack()
      return out
    self.assertEqual(check(broadcast, lambda x: x + x[:1], bh.Buffer((16, 16, 16))).verdict, EQUAL)
    self.assertEqual(check(swap, lambda x: x - Tensor.cat(x[10:], x[:10], dim=0), bh.Buffer((20, 16, 16))).verdict, EQUAL)

  def test_gather_ksplit_and_wrong_slot(self):
    @bh.kernel(cores=80)
    def split(g, x, w):
      out = g.dram((10, 16, 16))
      parts = x[g.core.x].read().matmul(w[g.core.x, g.core.y].read()).pack().gather(root=(0, g.core.y), at=g.core.x, count=8)
      with g.when(g.core.x == 0):
        k = g.range(8)
        out[g.core.y] = parts[k].sum(k).pack()
      return out
    def ref(x, w): return x.permute(1, 0, 2).reshape(16, 128) @ w.permute(1, 0, 2, 3).reshape(10, 128, 16)
    self.assertEqual(check(split, ref, bh.Buffer((8, 16, 16), dtypes.bf16), bh.Buffer((8, 10, 16, 16), dtypes.bf16)).verdict, EQUAL)

    @bh.kernel(cores=10)
    def bad(g, x):
      out = g.dram((16, 16))
      parts = x[g.core.id].read().gather(root=(0, 0), at=9 - g.core.id, count=10)
      with g.when(g.core.id == 0): out[...] = parts[0]
      return out
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): check(bad, lambda x: x[0], bh.Buffer((10, 16, 16)))

  def test_looped_send_gather_multicast(self):
    @bh.kernel(cores=10)
    def looped(g, x):
      out = g.dram(x)
      for t in g.loop(4):
        p = x[t, g.core.id].read().send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))
        parts = p.gather(root=(0, 0), at=g.core.y, count=10)
        k = g.range(10)
        b = parts[k].sum(k).pack().multicast(to=g.core.all, root=(0, 0))
        out[t, g.core.id] = (p + b).pack()
      return out
    def ref(x):
      p = Tensor.cat(x[:, 9:10], x[:, :9], dim=1)
      return p + p.sum(1, keepdim=True)
    self.assertEqual(check(looped, ref, bh.Buffer((4, 10, 16, 16))).verdict, EQUAL)


class TestPrimitivesVerify(unittest.TestCase):
  def test_shuffles_rope_and_sort_step(self):
    x3 = bh.Buffer((3, 16, 16))
    self.assertEqual(check(
      _shuffle.specialize(op="swap_adjacent"),
      lambda x: Tensor.stack(x.reshape(3, 16, 8, 2)[..., 1], x.reshape(3, 16, 8, 2)[..., 0], dim=-1).reshape(3, 16, 16),
      x3,
    ).verdict, EQUAL)
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): check(_shuffle.specialize(op="swap_adjacent"), lambda x: x, x3)

    self.assertEqual(check(_shuffle.specialize(op="shift_cols", args=(3,)), lambda x: x[:, :, :-3].pad(((0, 0), (0, 0), (3, 0))), x3).verdict, EQUAL)
    self.assertEqual(check(_shuffle.specialize(op="shift_cols", args=(-5,)), lambda x: x[:, :, 5:].pad(((0, 0), (0, 0), (0, 5))), x3).verdict, EQUAL)
    self.assertEqual(check(_shuffle.specialize(op="shift_rows", args=(2,)), lambda x: x[:, :-2, :].pad(((0, 0), (2, 0), (0, 0))), x3).verdict, EQUAL)
    self.assertEqual(check(_shuffle.specialize(op="shift_rows", args=(-3,)), lambda x: x[:, 3:, :].pad(((0, 0), (0, 3), (0, 0))), x3).verdict, EQUAL)

    def ref_rope(x, c, s):
      xp = x.reshape(3, 16, 8, 2)
      return x * c + Tensor.stack(-xp[..., 1], xp[..., 0], dim=-1).reshape(3, 16, 16) * s
    self.assertEqual(check(_rotary, ref_rope, x3, x3, x3).verdict, EQUAL)

    def ref_sort1(x):
      xp = x.reshape(3, 16, 8, 2)
      return Tensor.stack(xp[..., 0].minimum(xp[..., 1]), xp[..., 0].maximum(xp[..., 1]), dim=-1).reshape(3, 16, 16)
    self.assertEqual(check(_shuffle.specialize(op="sort_step", args=(1, 16)), ref_sort1, x3).verdict, EQUAL)
    @bh.kernel(cores=1)
    def sort1_desc(g, data): return data.read().sort_step(1, 16, descending=True).pack()
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): check(sort1_desc, ref_sort1, x3)

  def test_barrier_remote_read_and_l1_copy(self):
    @bh.kernel(cores=13)
    def pull_dram(g, x):
      w = g.l1((16, 16), x.dtype, shared=True)
      w[...] = x[g.core.id].read()
      g.barrier(g.core.col)
      out = g.dram(x)
      out[g.core.id] = w.from_core(g.core.x, 0).read().l1_copy()
      return out
    x = bh.Buffer((13, 16, 16))
    self.assertEqual(check(pull_dram, lambda x: x[(Tensor.arange(13) // 10) * 10], x).verdict, EQUAL)
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): check(pull_dram, lambda x: x, x)

  def test_store_l1_straight_and_loop(self):
    @bh.kernel(cores=1)
    def indexed_store(g, x):
      k, data = g.l1((1, 16), dtypes.i32), x.read()
      k.store_l1(0, 1)
      a = data[k.scalar()] + 1
      k.store_l1(0, 0)
      return bh.stack(a, data[k.scalar()] + 1).pack()
    self.assertEqual(check(indexed_store, lambda x: Tensor.stack(x[1] + 1, x[0] + 1), bh.Buffer((2, 16, 16))).verdict, EQUAL)

    @bh.kernel(cores=1)
    def loop_store(g):
      out = g.l1((1, 16), dtypes.i32)
      for i in g.loop(16): out.store_l1(i, i * 3 + 1)
      return out
    self.assertEqual(check(loop_store, lambda: (Tensor.arange(16, dtype=dtypes.i32) * 3 + 1).reshape(1, 16)).verdict, EQUAL)
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(loop_store, lambda: (Tensor.arange(16, dtype=dtypes.i32) * 3).reshape(1, 16))

  def test_static_channel_pipeline(self):
    def ref(x): return x + ((Tensor.arange(x.shape[0]) % 2) == 0).where(0.0, 1.0).reshape(-1, 1, 1)
    self.assertEqual(check(_pipeline.specialize(depth=3), ref, bh.Buffer((50, 16, 16))).verdict, EQUAL)
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): check(_pipeline.specialize(depth=3), lambda x: x, bh.Buffer((50, 16, 16)))


if __name__ == "__main__":
  unittest.main()
