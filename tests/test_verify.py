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
from tests.kernels import PRODUCTS, activate, activation_args, attention, attention_args, two_products
from tinybh.verify import EQUAL, Tensor, check, compare, grad_spec, trace, vjp_spec
from tinygrad import Ops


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
  def test_activate_uneven_shard(self):
    self.assertEqual(check(activate, lambda x, b: (x+b).silu(), *activation_args(11)).verdict, EQUAL)

  def test_two_products(self):
    def ref(x, w):
      return Tensor.stack(*[x.reshape(1, 128) @ wi.permute(0, 2, 1, 3).reshape(128, 64) for wi in (w[0], w[1])])
    self.assertEqual(check(two_products, ref, *PRODUCTS).verdict, EQUAL)

  def test_attention(self):
    def ref(q, kt, v, init_max):
      m = init_max[0]
      l = o = m * 0.
      for k in range(4):
        scores = q[0] @ kt[k]
        peak = m.maximum(scores.max(-1, keepdim=True))
        scale, p = (m - peak).exp2(), (scores - peak).exp2()
        m = peak
        l = l * scale + p.sum(-1, keepdim=True)
        o = o * scale + p @ v[k]
      return o / l
    self.assertEqual(check(attention, ref, *attention_args(4), tf32=True).verdict, EQUAL)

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
    res = check(bh.kernel(llama.attn_fwd, cores=hq), ref, *args, fidelity=3, narrow=True)
    self.assertEqual(res.verdict, EQUAL)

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
    # Without assuming v is pre-broadcast across columns, gdn_step_sfpu genuinely differs from _ref_gdn.
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(bh.kernel(gdn_step_sfpu, cores=CORES), _ref_gdn, *SPECS)
    res = check(bh.kernel(gdn_step_sfpu, cores=CORES), _ref_gdn, *SPECS, assume=_GDN_ASSUME)
    self.assertEqual(res.verdict, EQUAL)
    self.assertEqual(res.precision.bits_off, 0.0)

  def test_corrupted_gdn_state_detected(self):
    def wrong(state, q, k, v, gates):
      _, out = _ref_gdn(state, q, k, v, gates)
      return state, out
    with self.assertRaisesRegex(ValueError, "UNKNOWN at output 0"):
      check(bh.kernel(gdn_step_sfpu, cores=CORES), wrong, *SPECS, assume=_GDN_ASSUME)

  def test_matmul_peak_138_cores_equal(self):
    cols, rows = bh.P150.shape
    for dtype, fidelity in ((dtypes.f16, 4), (dtypes.bfp4, 1)):
      args = bh.Buffer((rows, RM, KT, 64, 16), dtype), bh.Buffer((cols, RN, KT, 16, 64), dtype)
      impl = bh.kernel(matmul_peak, fidelity=fidelity)
      with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*narrow_pack"):
        check(impl, _ref_matmul_peak, *args)
      res = check(bh.kernel(matmul_peak, fidelity=fidelity), _ref_matmul_peak, *args, narrow=True)
      self.assertEqual(res.verdict, EQUAL)
      self.assertEqual(res.trace.kernels[0].program.cores, 138)
      self.assertFalse(any(q.code.endswith("_partial_omit") for q in res.precision.quirks))
      reductions = [u for u in res.trace.math.outputs[0].toposort() if u.op is Ops.REDUCE]
      self.assertEqual(len(reductions), 1)
      self.assertEqual([r.src[0].arg for r in reductions[0].src[1:]], [4096])
      self.assertEqual(check(impl, _ref_matmul_peak, *args, narrow=True).verdict, EQUAL)


def _mm(g, x, w, fidelity=None):
  for k, s in g.loop(x.shape[0], carry=dict(acc=bh.zeros((16, 16)))):
    s.next(acc=s.acc + x[k].read().matmul(w[k].read(), fidelity=fidelity))
  return s.acc


def _ref_mm(x, w):
  return x.permute(1, 0, 2).reshape(16, -1) @ w.reshape(-1, 16)


class TestCompositionAndCompare(unittest.TestCase):
  def test_two_stage_jit_vs_fused(self):
    @bh.kernel(cores=1)
    def mm(g, x, w):
      return _mm(g, x, w).pack()

    @bh.kernel(cores=1)
    def relu(g, y):
      return y.pack(relu=True)

    @bh.kernel(cores=1)
    def fused(g, x, w):
      return _mm(g, x, w).pack(relu=True)

    @bh.jit
    def two_stage(x, w):
      return relu(mm(x, w))

    inputs = (bh.Buffer((64, 16, 16), dtypes.bf16), bh.Buffer((64, 16, 16), dtypes.bf16))
    res = check(two_stage, lambda x, w: _ref_mm(x, w).relu(), *inputs)
    self.assertEqual(res.verdict, EQUAL)
    self.assertEqual(len(res.trace.kernels), 2)
    cmp_res = compare(two_stage, fused, *inputs)
    self.assertEqual(cmp_res.verdict, EQUAL)
    self.assertEqual(cmp_res.static_delta["kernels"], (2, 1))

  def test_fidelity_and_compare(self):
    @bh.kernel(cores=1)
    def hi(g, x, w):
      return _mm(g, x, w, 3).pack()

    @bh.kernel(cores=1)
    def lo(g, x, w):
      return _mm(g, x, w, 2).pack()

    for budget in (None, 3):
      with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*fidelity"):
        check(lo, _ref_mm, bh.Buffer((2, 16, 16), dtypes.bf16), bh.Buffer((2, 16, 16), dtypes.bf16), fidelity=budget)
    self.assertEqual(check(lo, _ref_mm, bh.Buffer((2, 16, 16), dtypes.bf16), bh.Buffer((2, 16, 16), dtypes.bf16), fidelity=2).verdict, EQUAL)
    result = compare(hi, lo, *[bh.Buffer((2, 16, 16), dtypes.bf16)] * 2)
    self.assertEqual(result.verdict, EQUAL)
    only_a, only_b = result.precision_diff
    self.assertEqual(only_a, ())
    self.assertEqual([o.kind for o in only_b], ["mma bf16xbf16 HiFi2"])

  def test_grad_and_vjp(self):
    @bh.kernel(cores=1)
    def twice(g, x):
      return (x.read() * 2.).pack()

    @bh.kernel(cores=1)
    def mul(g, x, y):
      return (x.read() * y.read()).pack()

    @bh.kernel(cores=1)
    def backward(g, dy, x):
      return (dy.read() * x).pack()

    def train(dy, x):
      return mul(x, x), backward(dy, twice(x))

    x, dy = bh.Buffer((16, 16)), bh.Buffer((16, 16))
    self.assertEqual(check(twice, grad_spec(lambda x: (x*x).sum(), return_loss=False), x).verdict, EQUAL)
    res = check(train, vjp_spec(lambda x: x*x, return_out=True), dy, x)
    self.assertEqual(res.verdict, EQUAL)
    self.assertEqual(len(res.trace.kernels), 3)

  def test_hidden_update_propagates(self):
    @bh.kernel(cores=1)
    def update(g, x):
      x[1] = (x[1].read() * 2.).pack()

    @bh.kernel(cores=1)
    def get(g, x):
      return x[1].read()

    def pipeline(x):
      assert update(x) is None
      return get(x)
    self.assertEqual(check(pipeline, lambda x: x[1] * 2., bh.Buffer((3, 16, 16))).verdict, EQUAL)


class TestPrecisionAudit(unittest.TestCase):
  def test_approx_sfpu(self):
    @bh.kernel(cores=1)
    def fast(g, x):
      return x.read().silu(fast=True).pack()
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*approx"):
      check(fast, lambda x: x.silu(), bh.Buffer((2, 16, 16)))
    self.assertEqual(check(fast, lambda x: x.silu(), bh.Buffer((2, 16, 16)), approx=True).verdict, EQUAL)

  def test_tf32(self):
    @bh.kernel(cores=1)
    def mm(g, x, w):
      return _mm(g, x, w).pack()
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*tf32_trunc"):
      check(mm, _ref_mm, bh.Buffer((2, 16, 16)), bh.Buffer((2, 16, 16)))
    self.assertEqual(check(mm, _ref_mm, bh.Buffer((2, 16, 16)), bh.Buffer((2, 16, 16)), tf32=True).verdict, EQUAL)

  def test_narrow_intermediate_across_kernels(self):
    def pipeline(x):
      return bh.kernel(convert, dtype=dtypes.f32)(bh.kernel(convert, dtype=dtypes.bf16)(x))
    x = bh.Buffer((3, 16, 16))
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*narrow_pack"):
      check(pipeline, lambda x: x, x)
    self.assertEqual(check(pipeline, lambda x: x, x, narrow=True).verdict, EQUAL)


class TestSoundness(unittest.TestCase):
  def test_wrong_index_and_shape(self):
    @bh.kernel(cores=4)
    def buggy(g, x, bias):
      out = g.dram(x)
      b = bias.read()
      for i in g.shard(x.shape[0]):
        out[i] = (x[0].read() + b).silu().pack(dtypes.bf16)
      return out
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(buggy, lambda x, b: (x + b).silu(), bh.Buffer((11, 16, 16), dtypes.bf16), bh.Buffer((16, 16)))
    with self.assertRaisesRegex(ValueError, "DIFFERENT: expected output shapes"):
      check(buggy, lambda x, b: (x + b).silu()[:5], bh.Buffer((11, 16, 16), dtypes.bf16), bh.Buffer((16, 16)))

  def test_bad_l1_acc_predicate(self):
    @bh.kernel(cores=1)
    def bad(g, x):
      buf = g.l1((16, 16))
      for k in g.loop(4):
        x[k].read().pack(to=buf, add=k > 1)
      return buf
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(bad, lambda x: x.sum(0), bh.Buffer((4, 16, 16)))
    self.assertEqual(check(bad, lambda x: x[1:].sum(0), bh.Buffer((4, 16, 16))).verdict, EQUAL)

  def test_guarded_writes_and_branch_joins(self):
    @bh.kernel(cores=4)
    def guarded(g, x):
      out = g.dram(x)
      v = x[g.core.id].read()
      with g.when(g.core.id < 2): out[g.core.id] = v.pack()
      with g.otherwise(): out[g.core.id] = (v * 2.).pack()
      return out

    @bh.kernel(cores=4)
    def joined(g, x):
      out = g.dram(x)
      v = x[g.core.id].read()
      out[g.core.id] = (g.core.id < 2).where(v, v * 2.)
      return out
    for impl in (guarded, joined):
      with self.assertRaisesRegex(ValueError, "UNKNOWN"):
        check(impl, lambda x: x, bh.Buffer((4, 16, 16)))
      self.assertEqual(check(impl, lambda x: Tensor.cat(x[:2], x[2:] * 2., dim=0), bh.Buffer((4, 16, 16))).verdict, EQUAL)

  def test_coupled_fold(self):
    @bh.kernel(cores=1)
    def swap(g, x):
      for k, s in g.loop(4, carry=dict(a=bh.zeros((16, 16)), b=bh.zeros((16, 16)))):
        v = x[k].read()
        s.next(a=s.b + v, b=s.a + v * 2.)
      return s.a.pack()
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(swap, lambda x: x.sum(0), bh.Buffer((4, 16, 16)))
    self.assertEqual(check(swap, lambda x: x[0]*2 + x[1] + x[2]*2 + x[3], bh.Buffer((4, 16, 16))).verdict, EQUAL)

  def test_cross_row_fold_is_not_pointwise(self):
    @bh.kernel(cores=1)
    def cross(g, x):
      v = x.read()
      for _, s in g.loop(2, carry=dict(acc=v)): s.next(acc=s.acc.bcast(row=0) + v)
      return s.acc.pack()
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(cross, lambda x: x * 3, bh.Buffer((16, 16)))
    self.assertEqual(check(cross, lambda x: x[:1] * 2 + x, bh.Buffer((16, 16))).verdict, EQUAL)

  def test_overwrite_fold(self):
    @bh.kernel(cores=1)
    def last(g, x):
      for k, s in g.loop(4, carry=dict(acc=bh.zeros((16, 16)))): s.next(acc=x[k].read())
      return s.acc.pack()
    self.assertEqual(check(last, lambda x: x[-1], bh.Buffer((4, 16, 16))).verdict, EQUAL)

  def test_lane_rows4(self):
    @bh.kernel(cores=1)
    def add_lane(g, x):
      return (x.read() + bh.lane().cast(dtypes.f32)).pack()
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(add_lane, lambda x: x + Tensor.arange(16).float(), bh.Buffer((4, 16)))
    self.assertEqual(check(add_lane, lambda x: x + Tensor.arange(64).float().reshape(4, 16), bh.Buffer((4, 16))).verdict, EQUAL)

  def test_face_triangle(self):
    @bh.kernel(cores=1)
    def triangle(g, x):
      return (bh.lane_row() >= bh.lane_col()).where(x.read(), -1e30).pack()
    def spec(x):
      return (Tensor.arange(x.shape[-2])[:, None] >= Tensor.arange(16)).where(x, -1e30)
    for rows in (1, 2, 4, 8, 16):
      with self.subTest(rows=rows): self.assertEqual(check(triangle, spec, bh.Buffer((2, rows, 16))).verdict, EQUAL)

  def test_dynamic_column_mask(self):
    @bh.kernel(cores=1)
    def mask(g, x):
      rem = g.param("rem", 0, 17)
      return (bh.lane_col() < bh.splat(rem)).where(x.read(), 0.).pack()

    @bh.kernel(cores=1)
    def from_l1(g, x, counts):
      return (bh.lane_col() < bh.splat(counts.read().scalar(3))).where(x.read(), 0.).pack()
    def spec(x, rem): return (Tensor.arange(16) < rem).where(x, 0.)
    self.assertEqual(check(mask, lambda x: spec(x, bh.UOp.variable("rem", 0, 16)), bh.Buffer((1, 16))).verdict, EQUAL)
    self.assertEqual(check(from_l1, lambda x, counts: spec(x, counts[0, 3]), bh.Buffer((1, 16)), bh.Buffer((1, 16), dtypes.i32)).verdict, EQUAL)

  def test_padded_sum(self):
    @bh.kernel(cores=1)
    def total(g, x):
      return x.read().exp().sum().pack()
    buf = bh.Buffer((1, 4), dtypes.bf16, _face=1, valid=(1, 60))
    self.assertEqual(check(total, lambda x: x.exp().sum().reshape(1, 1).expand(1, 16), buf).verdict, EQUAL)

  def test_incomplete_output_is_unknown(self):
    @bh.kernel(cores=4)
    def partial(g, x):
      out = g.dram(x)
      with g.when(g.core.id < 2): out[g.core.id] = x[g.core.id].read()
      return out
    with self.assertRaisesRegex(ValueError, "UNKNOWN.*written"):
      check(partial, lambda x: x, bh.Buffer((4, 16, 16)))

  def test_exchange_requires_peer_inputs(self):
    @bh.kernel(cores=1)
    def peer(g, x):
      return x.read().exchange()
    self.assertIn("exchange", trace(peer, bh.Buffer((16, 16))).summary())
    with self.assertRaisesRegex(ValueError, "UNKNOWN.*exchange"):
      compare(peer, peer, bh.Buffer((16, 16)))

  def test_i32_and_scalar_lookup(self):
    @bh.kernel(cores=1)
    def add(g, x):
      return (x.read() + 7).pack()

    @bh.kernel(cores=1)
    def lookup(g, x, table):
      idx = x.read().pack(dtypes.i32).scalar(0).clamp(0, 7)
      return table[idx].read()
    self.assertEqual(check(add, lambda x: x + 7, bh.Buffer((1, 16), dtypes.i32)).verdict, EQUAL)
    self.assertEqual(check(lookup, lambda x, tab: tab[x[0, 0].int().clip(0, 7)],
                           bh.Buffer((1, 16)), bh.Buffer((8, 1, 16))).verdict, EQUAL)

  def test_fixed_sfpu_plans(self):
    @bh.kernel(cores=1)
    def stats(g, x):
      v = x.read()
      return bh.stack(v.sum(over=bh.cols), v.max(over=bh.cols)).pack(), v.max(over=bh.rows).pack(), v.max().pack()
    def ref(x):
      rows = Tensor.stack(x.sum(1, keepdim=True).expand(x.shape), x.max(1, keepdim=True).expand(x.shape))
      return rows, x.max(0, keepdim=True), x.max().reshape(1, 1).expand(1, 16)
    self.assertEqual(check(stats, ref, bh.Buffer((16, 16))).verdict, EQUAL)

  def test_transpose_widen_and_row_major(self):
    @bh.kernel(cores=1)
    def transpose(g, x):
      return x.read().T.pack(layout=bh.ROW_MAJOR)
    self.assertEqual(check(transpose, lambda x: x.permute(2, 0, 1).reshape(16, 32), bh.Buffer((2, 16, 16), dtypes.bf16)).verdict, EQUAL)

  def test_threshold_bug_detected(self):
    @bh.kernel(cores=1)
    def bad_softplus(g, x):
      v = x.read()
      return (v > 20.).where(-999., (1. + v.exp()).log()).pack()
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(bad_softplus, lambda x: x.softplus(), bh.Buffer((16, 16)))

  def test_runtime_isolation(self):
    code = ("import sys, tinybh.runtime, tinybh.compiler.authored; "
            "assert 'tinygrad' not in sys.modules and 'tinybh.verify' not in sys.modules")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    self.assertEqual(proc.returncode, 0, proc.stderr)


class TestCollectivesVerify(unittest.TestCase):
  def test_multicast(self):
    @bh.kernel(cores=16)
    def broadcast(g, x):
      out = g.dram(x)
      v = x[g.core.id].read()
      b = v.multicast(to=g.core.all, root=(0, 0))
      out[g.core.id] = (v + b).pack()
      return out
    self.assertEqual(check(broadcast, lambda x: x + x[:1], bh.Buffer((16, 16, 16))).verdict, EQUAL)

  def test_send_partner_swap(self):
    @bh.kernel(cores=20)
    def swap(g, x):
      out = g.dram(x)
      v = x[g.core.id].read()
      p = v.send(to=((g.core.x + 1) % 2, g.core.y))
      out[g.core.id] = (v - p).pack()
      return out
    self.assertEqual(check(swap, lambda x: x - Tensor.cat(x[10:], x[:10], dim=0), bh.Buffer((20, 16, 16))).verdict, EQUAL)

  def test_gather_ksplit(self):
    @bh.kernel(cores=80)
    def split(g, x, w):
      out = g.dram((10, 16, 16))
      a, b = x[g.core.x].read(), w[g.core.x, g.core.y].read()
      part = a.matmul(b).pack()
      parts = part.gather(root=(0, g.core.y), at=g.core.x, count=8)
      with g.when(g.core.x == 0):
        k = g.range(8)
        tot = parts[k].sum(k)
        out[g.core.y] = tot.pack()
      return out
    def ref(x, w):
      return x.permute(1, 0, 2).reshape(16, 128) @ w.permute(1, 0, 2, 3).reshape(10, 128, 16)
    self.assertEqual(check(split, ref, bh.Buffer((8, 16, 16), dtypes.bf16), bh.Buffer((8, 10, 16, 16), dtypes.bf16)).verdict, EQUAL)

  def test_looped_send_gather_multicast(self):
    @bh.kernel(cores=10)
    def looped(g, x):
      out = g.dram(x)
      for t in g.loop(4):
        v = x[t, g.core.id].read()
        p = v.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))
        parts = p.gather(root=(0, 0), at=g.core.y, count=10)
        k = g.range(10)
        total = parts[k].sum(k)
        b = total.pack().multicast(to=g.core.all, root=(0, 0))
        out[t, g.core.id] = (p + b).pack()
      return out
    def ref(x):
      p = Tensor.cat(x[:, 9:10], x[:, :9], dim=1)
      return p + p.sum(1, keepdim=True)
    self.assertEqual(check(looped, ref, bh.Buffer((4, 10, 16, 16))).verdict, EQUAL)

  def test_gather_wrong_slot(self):
    @bh.kernel(cores=10)
    def bad(g, x):
      out = g.dram((16, 16))
      parts = x[g.core.id].read().gather(root=(0, 0), at=9 - g.core.id, count=10)
      with g.when(g.core.id == 0): out[...] = parts[0]
      return out
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(bad, lambda x: x[0], bh.Buffer((10, 16, 16)))


class TestPrimitivesVerify(unittest.TestCase):
  def test_shuffles_rope_and_sort_step(self):
    from tests.test_primitives import rotary, shuffle
    x3 = bh.Buffer((3, 16, 16))

    # swap_adjacent
    self.assertEqual(check(
      shuffle.specialize(op="swap_adjacent"),
      lambda x: Tensor.stack(x.reshape(3, 16, 8, 2)[..., 1], x.reshape(3, 16, 8, 2)[..., 0], dim=-1).reshape(3, 16, 16),
      x3,
    ).verdict, EQUAL)
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(shuffle.specialize(op="swap_adjacent"), lambda x: x, x3)

    # shift_cols & shift_rows (positive and negative)
    self.assertEqual(check(shuffle.specialize(op="shift_cols", args=(3,)), lambda x: x[:, :, :-3].pad(((0, 0), (0, 0), (3, 0))), x3).verdict, EQUAL)
    self.assertEqual(check(shuffle.specialize(op="shift_cols", args=(-5,)), lambda x: x[:, :, 5:].pad(((0, 0), (0, 0), (0, 5))), x3).verdict, EQUAL)
    self.assertEqual(check(shuffle.specialize(op="shift_rows", args=(2,)), lambda x: x[:, :-2, :].pad(((0, 0), (2, 0), (0, 0))), x3).verdict, EQUAL)
    self.assertEqual(check(shuffle.specialize(op="shift_rows", args=(-3,)), lambda x: x[:, 3:, :].pad(((0, 0), (0, 3), (0, 0))), x3).verdict, EQUAL)

    # rope (rotate_pairs)
    def ref_rope(x, c, s):
      xp = x.reshape(3, 16, 8, 2)
      rot = Tensor.stack(-xp[..., 1], xp[..., 0], dim=-1).reshape(3, 16, 16)
      return x * c + rot * s
    self.assertEqual(check(rotary, ref_rope, x3, x3, x3).verdict, EQUAL)

    # sort_step (distance=1, ascending & descending)
    def ref_sort1(x):
      xp = x.reshape(3, 16, 8, 2)
      return Tensor.stack(xp[..., 0].minimum(xp[..., 1]), xp[..., 0].maximum(xp[..., 1]), dim=-1).reshape(3, 16, 16)
    self.assertEqual(check(shuffle.specialize(op="sort_step", args=(1, 16)), ref_sort1, x3).verdict, EQUAL)
    @bh.kernel(cores=1)
    def sort1_desc(g, data): return data.read().sort_step(1, 16, descending=True).pack()
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(sort1_desc, ref_sort1, x3)

  def test_barrier_remote_read_and_l1_copy(self):
    @bh.kernel(cores=13)
    def pull_dram(g, x):
      w = g.l1((16, 16), x.dtype, shared=True)
      w[...] = x[g.core.id].read()
      g.barrier(g.core.col)
      out = g.dram(x)
      out[g.core.id] = w.from_core(g.core.x, 0).read().l1_copy()
      return out

    self.assertEqual(check(pull_dram, lambda x: x[(Tensor.arange(13) // 10) * 10], bh.Buffer((13, 16, 16))).verdict, EQUAL)
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(pull_dram, lambda x: x, bh.Buffer((13, 16, 16)))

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
    from tests.test_primitives import pipeline
    ref = lambda x: x + ((Tensor.arange(x.shape[0]) % 2) == 0).where(0.0, 1.0).reshape(-1, 1, 1)
    self.assertEqual(check(pipeline.specialize(depth=3), ref, bh.Buffer((50, 16, 16))).verdict, EQUAL)
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(pipeline.specialize(depth=3), lambda x: x, bh.Buffer((50, 16, 16)))


if __name__ == "__main__":
  unittest.main()
