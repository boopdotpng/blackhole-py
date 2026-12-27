"""Offline checks of Stage 2 lifting, precision budgets, composition and counterexamples."""
from __future__ import annotations

import subprocess
import sys
import unittest

import numpy as np

import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import dsl
from examples import train_llama3 as llama
from examples.gdn import gdn_step_sfpu
from examples.matmul_peak import KT, RM, RN, convert, matmul_peak
from examples.models import gdn as gdn_model
from tests.kernels import activate, attention, two_products
from tinybh.verify import EQUAL, PROBED_OK, Tensor, check, compare, grad_spec, trace, vjp_spec
from tinygrad import Ops


def _ref_gdn(state, q, k, v, gates):
  state = state.permute(0, 1, 3, 2, 4).reshape(16, 64, 64)
  ns, out = gdn_model.step(state, q.reshape(16, 64), k.reshape(16, 64), v[..., 0].reshape(16, 64), gates[:, 0, :3])
  return ns.reshape(16, 4, 16, 4, 16).permute(0, 1, 3, 2, 4), out.reshape(16, 4, 16, 1).expand(v.shape)


def _gdn_probe_data():
  rng = np.random.default_rng(19)
  def normal(*shape): return rng.standard_normal(shape).astype(np.float32)
  return (normal(16, 4, 4, 16, 16) / 8, normal(16, 4, 1, 16), normal(16, 4, 1, 16),
          np.repeat(normal(16, 4, 16, 1), 16, axis=3), normal(16, 1, 16))


def _ref_matmul_peak(a, b):
  cols, rows = bh.P150.shape
  left = a.permute(0, 1, 3, 2, 4).reshape(1, rows, RM, 1, 64, KT * 16)
  right = b.reshape(cols, 1, 1, RN, KT * 16, 64)
  return (left @ right).reshape(cols * rows, RM, RN, 64, 64)[:bh.P150.workers]


class TestExamplesVerify(unittest.TestCase):
  def test_activate_uneven_shard(self):
    self.assertEqual(check(activate, lambda x, b: (x+b).silu(), n=11).verdict, EQUAL)

  def test_two_products(self):
    def ref(x, w):
      return Tensor.stack(*[x.reshape(1, 128) @ wi.permute(0, 2, 1, 3).reshape(128, 64) for wi in (w[0], w[1])])
    self.assertEqual(check(two_products, ref).verdict, EQUAL)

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
    self.assertEqual(check(attention, ref, n=4, tf32=True, probe=True).verdict, PROBED_OK)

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
    res = check(llama.make_attn_fwd(c.num_attention_heads, phases=3), ref, bs=1, st=2, hq=c.num_attention_heads,
                hkv=c.num_key_value_heads, hdt=c.hdt, fidelity=3, narrow=True, probe=True)
    self.assertEqual(res.verdict, PROBED_OK)

  def test_llama3_embed_bwd_sparse(self):
    c = llama.LLAMA3_TINY
    tr = trace(llama.make_embed_bwd_sparse(c.db), mt=8, db=c.db, vt=c.vt)
    self.assertEqual(tr.math.shapes, ((c.db, c.vt, 4, 16, 1, 16),))
    self.assertIn("cannot invert load_l1-dependent write offset", tr.opaque[0])

  def test_convert_uneven_shard(self):
    for n in (11, 293):
      res = check(convert, lambda x: x, bh.Buffer((n, 4, 16, 16)), dtype=dtypes.bf16)
      self.assertEqual(res.verdict, EQUAL)
      self.assertEqual([(n.kind, n.severity) for n in res.precision], [("narrow_pack", "info")])

  def test_gdn_against_model(self):
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(gdn_step_sfpu, _ref_gdn)
    res = check(gdn_step_sfpu, _ref_gdn, probe=True, data=_gdn_probe_data())
    self.assertEqual(res.verdict, PROBED_OK)
    self.assertEqual(res.precision, ())

  def test_corrupted_gdn_state_detected(self):
    def wrong(state, q, k, v, gates):
      _, out = _ref_gdn(state, q, k, v, gates)
      return state, out
    with self.assertRaisesRegex(ValueError, "DIFFERENT at output 0.*COUNTEREXAMPLE"):
      check(gdn_step_sfpu, wrong, probe=True, data=_gdn_probe_data())

  def test_matmul_peak_138_cores_equal(self):
    cols, rows = bh.P150.shape
    for dtype, fidelity in ((dtypes.f16, 4), (dtypes.bfp4, 1)):
      args = bh.Buffer((rows, RM, KT, 64, 16), dtype), bh.Buffer((cols, RN, KT, 16, 64), dtype)
      def impl(a, b): return matmul_peak(a, b, fidelity=fidelity)
      with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*narrow_pack"):
        check(impl, _ref_matmul_peak, *args)
      res = check(matmul_peak, _ref_matmul_peak, *args, narrow=True)
      self.assertEqual(res.verdict, EQUAL)
      self.assertEqual(res.trace.kernels[0].program.cores, 138)
      self.assertFalse(any(n.kind == "fidelity" for n in res.precision))
      reductions = [u for u in res.trace.math.outputs[0].toposort() if u.op is Ops.REDUCE]
      self.assertEqual(len(reductions), 1)
      self.assertEqual([r.src[0].arg for r in reductions[0].src[1:]], [4096])
      self.assertEqual(check(impl, _ref_matmul_peak, *args, narrow=True).verdict, EQUAL)


def _mm(x, w, fidelity=None):
  acc = bh.zeros((16, 16))
  for k in bh.loop(x.shape[0]):
    acc.mvmul(x[k].read().unpack_b(), w[k].read().unpack_a(), fidelity=fidelity)
  return acc


def _ref_mm(x, w):
  return x.permute(1, 0, 2).reshape(16, -1) @ w.reshape(-1, 16)


class TestCompositionAndCompare(unittest.TestCase):
  def test_two_stage_jit_vs_fused(self):
    @dsl.kernel(cores=1)
    def mm(x, w):
      return _mm(x, w).pack()

    @dsl.kernel(cores=1)
    def relu(y):
      return y.unpack_dst().pack(relu=True)

    @dsl.kernel(cores=1)
    def fused(x, w):
      return _mm(x, w).pack(relu=True)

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
    @dsl.kernel(cores=1)
    def hi(x: bh.dram((2, 16, 16), dtypes.bf16), w: bh.dram((2, 16, 16), dtypes.bf16)):
      return _mm(x, w, 3).pack()

    @dsl.kernel(cores=1)
    def lo(x: bh.dram((2, 16, 16), dtypes.bf16), w: bh.dram((2, 16, 16), dtypes.bf16)):
      return _mm(x, w, 2).pack()

    for budget in (None, 3):
      with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*fidelity"):
        check(lo, _ref_mm, fidelity=budget)
    self.assertEqual(check(lo, _ref_mm, fidelity=2).verdict, EQUAL)
    result = compare(hi, lo)
    self.assertEqual(result.verdict, EQUAL)
    only_a, only_b = result.precision_diff
    self.assertEqual(only_a, ())
    self.assertEqual([(n.kind, n.fidelity, n.best_fidelity) for n in only_b], [("fidelity", 2, 3)])

  def test_grad_and_vjp(self):
    @dsl.kernel(cores=1)
    def twice(x):
      return (x.read().unpack_dst() * 2.).pack()

    @dsl.kernel(cores=1)
    def mul(x, y):
      return (x.read().unpack_dst() * y.read().unpack_dst()).pack()

    @dsl.kernel(cores=1)
    def backward(dy, x):
      return (dy.read().unpack_dst() * x.unpack_dst()).pack()

    def train(dy, x):
      return mul(x, x), backward(dy, twice(x))

    x, dy = bh.Buffer((16, 16)), bh.Buffer((16, 16))
    self.assertEqual(check(twice, grad_spec(lambda x: (x*x).sum(), return_loss=False), x, probe=True).verdict, EQUAL)
    res = check(train, vjp_spec(lambda x: x*x, return_out=True), dy, x, probe=True)
    self.assertIn(res.verdict, (EQUAL, PROBED_OK))
    self.assertEqual(len(res.trace.kernels), 3)

  def test_hidden_update_propagates(self):
    @dsl.kernel(cores=1)
    def update(x):
      x[1] = (x[1].read().unpack_dst() * 2.).pack()

    @dsl.kernel(cores=1)
    def get(x):
      return x[1].read()

    def pipeline(x):
      assert update(x) is None
      return get(x)
    self.assertEqual(check(pipeline, lambda x: x[1] * 2., bh.Buffer((3, 16, 16))).verdict, EQUAL)


class TestPrecisionAudit(unittest.TestCase):
  def test_approx_sfpu(self):
    @dsl.kernel(cores=1)
    def fast(x: bh.dram((2, 16, 16))):
      return x.read().unpack_dst().silu(fast=True).pack()
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*approx"):
      check(fast, lambda x: x.silu())
    self.assertEqual(check(fast, lambda x: x.silu(), approx=True).verdict, EQUAL)

  def test_tf32(self):
    @dsl.kernel(cores=1)
    def mm(x: bh.dram((2, 16, 16)), w: bh.dram((2, 16, 16))):
      return _mm(x, w).pack()
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*tf32_trunc"):
      check(mm, _ref_mm)
    self.assertEqual(check(mm, _ref_mm, tf32=True).verdict, EQUAL)

  def test_narrow_intermediate_across_kernels(self):
    def pipeline(x):
      return convert(convert(x, dtype=dtypes.bf16), dtype=dtypes.f32)
    x = bh.Buffer((3, 16, 16))
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*narrow_pack"):
      check(pipeline, lambda x: x, x)
    self.assertEqual(check(pipeline, lambda x: x, x, narrow=True).verdict, EQUAL)


class TestSoundness(unittest.TestCase):
  def test_wrong_index_and_shape(self):
    @dsl.kernel(cores=4)
    def buggy(x: bh.dram(("n", 16, 16), dtypes.bf16), bias: bh.dram((16, 16))):
      out = bh.dram.empty(x)
      b = bias.read().unpack_dst()
      for i in bh.shard(x.shape[0]):
        out[i] = (x[0].read().unpack_dst() + b).silu().pack(dtypes.bf16)
      return out
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(buggy, lambda x, b: (x + b).silu(), n=11)
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(buggy, lambda x, b: (x + b).silu(), n=11, probe=True)
    with self.assertRaisesRegex(ValueError, "DIFFERENT: expected output shapes"):
      check(buggy, lambda x, b: (x + b).silu()[:5], n=11)

  def test_bad_l1_acc_predicate(self):
    @dsl.kernel(cores=1)
    def bad(x: bh.dram((4, 16, 16))):
      buf = bh.l1.empty((16, 16))
      for k in bh.loop(4):
        x[k].read().unpack_dst().pack(to=buf, add=k > 1)
      return buf
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(bad, lambda x: x.sum(0), probe=True)
    self.assertEqual(check(bad, lambda x: x[1:].sum(0), probe=True).verdict, PROBED_OK)

  def test_guarded_writes_and_branch_joins(self):
    @dsl.kernel(cores=4)
    def guarded(x: bh.dram((4, 16, 16))):
      out = bh.dram.empty(x)
      v = x[bh.core.id].read().unpack_dst()
      with bh.when(bh.core.id < 2): out[bh.core.id] = v.pack()
      with bh.otherwise(): out[bh.core.id] = (v * 2.).pack()
      return out

    @dsl.kernel(cores=4)
    def joined(x: bh.dram((4, 16, 16))):
      out = bh.dram.empty(x)
      v = x[bh.core.id].read().unpack_dst()
      a = bh.var()
      with bh.when(bh.core.id < 2): a.set(v)
      with bh.otherwise(): a.set(v * 2.)
      out[bh.core.id] = a.pack()
      return out
    for impl in (guarded, joined):
      with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
        check(impl, lambda x: x, probe=True)
      check(impl, lambda x: Tensor.cat(x[:2], x[2:] * 2., dim=0), probe=True)

  def test_coupled_fold(self):
    @dsl.kernel(cores=1)
    def swap(x: bh.dram((4, 16, 16))):
      a, b = bh.zeros((16, 16)), bh.zeros((16, 16))
      for k in bh.loop(4):
        v, old = x[k].read().unpack_dst(), a.value
        a.set(b + v)
        b.set(old + v * 2.)
      return a.pack()
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(swap, lambda x: x.sum(0), probe=True)
    self.assertEqual(check(swap, lambda x: x[0]*2 + x[1] + x[2]*2 + x[3]).verdict, EQUAL)

  def test_cross_row_fold_is_not_pointwise(self):
    @dsl.kernel(cores=1)
    def cross(x: bh.dram((16, 16))):
      v = x.read().unpack_dst()
      acc = bh.var(v)
      for _ in bh.loop(2): acc.set(acc.bcast(row=0) + v)
      return acc.pack()
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(cross, lambda x: x * 3, probe=True)
    check(cross, lambda x: x[:1] * 2 + x, probe=True)

  def test_overwrite_fold(self):
    @dsl.kernel(cores=1)
    def last(x: bh.dram((4, 16, 16))):
      acc = bh.zeros((16, 16))
      for k in bh.loop(4): acc.set(x[k].read().unpack_dst())
      return acc.pack()
    self.assertEqual(check(last, lambda x: x[-1]).verdict, EQUAL)

  def test_lane_rows4(self):
    @dsl.kernel(cores=1)
    def add_lane(x: bh.dram((4, 16))):
      return (x.read().unpack_dst() + bh.lane().cast(dtypes.f32)).pack()
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(add_lane, lambda x: x + Tensor.arange(16).float(), probe=True)
    self.assertEqual(check(add_lane, lambda x: x + Tensor.arange(64).float().reshape(4, 16)).verdict, EQUAL)

  def test_face_triangle(self):
    @dsl.kernel(cores=1)
    def triangle(x):
      return bh.where(bh.lane_row() >= bh.lane_col(), x.read().unpack_dst(), -1e30).pack()
    def spec(x):
      return (Tensor.arange(x.shape[-2])[:, None] >= Tensor.arange(16)).where(x, -1e30)
    for rows in (1, 2, 4, 8, 16):
      with self.subTest(rows=rows): self.assertEqual(check(triangle, spec, bh.dram((2, rows, 16))).verdict, EQUAL)

  def test_dynamic_column_mask(self):
    @dsl.kernel(cores=1)
    def mask(x: bh.dram((1, 16)), rem: dtypes.i32[0:17]):
      return bh.where(bh.lane_col() < bh.splat(rem), x.read().unpack_dst(), 0.).pack()

    @dsl.kernel(cores=1)
    def from_l1(x: bh.dram((1, 16)), counts: bh.dram((1, 16), dtypes.i32)):
      return bh.where(bh.lane_col() < bh.splat(counts.read().scalar(3)), x.read().unpack_dst(), 0.).pack()
    def spec(x, rem): return (Tensor.arange(16) < rem).where(x, 0.)
    self.assertEqual(check(mask, lambda x: spec(x, bh.UOp.variable("rem", 0, 16))).verdict, EQUAL)
    self.assertEqual(check(from_l1, lambda x, counts: spec(x, counts[0, 3])).verdict, EQUAL)

  def test_padded_sum(self):
    @dsl.kernel(cores=1)
    def total(x):
      return x.read().unpack_dst().exp().sum().pack()
    buf = bh.Buffer((1, 4), dtypes.bf16, _face=1, valid=(1, 60))
    self.assertEqual(check(total, lambda x: x.exp().sum().reshape(1, 1).expand(1, 16), buf).verdict, EQUAL)

  def test_incomplete_output_is_unknown(self):
    @dsl.kernel(cores=4)
    def partial(x: bh.dram((4, 16, 16))):
      out = bh.dram.empty(x)
      with bh.when(bh.core.id < 2): out[bh.core.id] = x[bh.core.id].read()
      return out
    with self.assertRaisesRegex(ValueError, "UNKNOWN.*written"):
      check(partial, lambda x: x, probe=True)

  def test_exchange_requires_peer_inputs(self):
    @dsl.kernel(cores=1)
    def peer(x: bh.dram((16, 16))):
      return x.read().exchange()
    self.assertIn("exchange", trace(peer).summary())
    with self.assertRaisesRegex(ValueError, "UNKNOWN.*exchange"):
      compare(peer, peer, probe=True)

  def test_i32_and_scalar_lookup(self):
    @dsl.kernel(cores=1)
    def add(x: bh.dram((1, 16), dtypes.i32)):
      return (x.read().unpack_dst() + 7).pack()

    @dsl.kernel(cores=1)
    def lookup(x: bh.dram((1, 16)), table: bh.dram((8, 1, 16))):
      idx = x.read().unpack_dst().pack(dtypes.i32).scalar(0, clamp=(0, 7))
      return table[idx].read()
    self.assertEqual(check(add, lambda x: x + 7).verdict, EQUAL)
    self.assertEqual(check(lookup, lambda x, tab: tab[x[0, 0].int().clip(0, 7)], probe=True).verdict, PROBED_OK)

  def test_fixed_sfpu_plans(self):
    @dsl.kernel(cores=1)
    def stats(x: bh.dram((16, 16))):
      v = x.read().unpack_dst()
      return bh.stack(v.sum(over=bh.cols), v.max(over=bh.cols)).pack(), v.max(over=bh.rows).pack(), v.max().pack()
    def ref(x):
      rows = Tensor.stack(x.sum(1, keepdim=True).expand(x.shape), x.max(1, keepdim=True).expand(x.shape))
      return rows, x.max(0, keepdim=True), x.max().reshape(1, 1).expand(1, 16)
    self.assertEqual(check(stats, ref).verdict, EQUAL)

  def test_transpose_widen_and_row_major(self):
    @dsl.kernel(cores=1)
    def transpose(x: bh.dram((2, 16, 16), dtypes.bf16)):
      return x.read().unpack_dst(T=True).pack(layout=bh.ROW_MAJOR)
    self.assertEqual(check(transpose, lambda x: x.permute(2, 0, 1).reshape(16, 32)).verdict, EQUAL)

  def test_threshold_bug_detected(self):
    @dsl.kernel(cores=1)
    def bad_softplus(x: bh.dram((16, 16))):
      v = x.read().unpack_dst()
      return bh.where(v > 20., -999., (1. + v.exp()).log()).pack()
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(bad_softplus, lambda x: x.softplus(), probe=True)

  def test_runtime_isolation(self):
    code = ("import sys, tinybh.runtime, tinybh.compiler.dsl; "
            "assert 'tinygrad' not in sys.modules and 'tinybh.verify' not in sys.modules")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    self.assertEqual(proc.returncode, 0, proc.stderr)


class TestCollectivesVerify(unittest.TestCase):
  def test_multicast(self):
    @dsl.kernel(cores=16)
    def broadcast(x: bh.dram((16, 16, 16))):
      out = bh.dram.empty(x)
      v = x[bh.core.id].read()
      b = v.multicast(to=bh.core.all, root=(0, 0))
      out[bh.core.id] = (v.unpack_dst() + b.unpack_dst()).pack()
      return out
    self.assertEqual(check(broadcast, lambda x: x + x[:1]).verdict, EQUAL)

  def test_send_partner_swap(self):
    @dsl.kernel(cores=20)
    def swap(x: bh.dram((20, 16, 16))):
      out = bh.dram.empty(x)
      v = x[bh.core.id].read()
      p = v.send(to=((bh.core.x + 1) % 2, bh.core.y))
      out[bh.core.id] = (v.unpack_dst() - p.unpack_dst()).pack()
      return out
    check(swap, lambda x: x - Tensor.cat(x[10:], x[:10], dim=0), probe=True)

  def test_gather_ksplit(self):
    @dsl.kernel(cores=80)
    def split(x: bh.dram((8, 16, 16), dtypes.bf16), w: bh.dram((8, 10, 16, 16), dtypes.bf16)):
      out = bh.dram.empty((10, 16, 16))
      a, b = x[bh.core.x].read(), w[bh.core.x, bh.core.y].read()
      part = bh.zeros((16, 16)).mvmul(a.unpack_b(), b.unpack_a()).pack()
      g = part.gather(root=(0, bh.core.y), at=bh.core.x, count=8)
      with bh.when(bh.core.x == 0):
        tot = bh.zeros((16, 16))
        for k in bh.loop(8): tot += g[k].unpack_dst()
        out[bh.core.y] = tot.pack()
      return out
    def ref(x, w):
      return x.permute(1, 0, 2).reshape(16, 128) @ w.permute(1, 0, 2, 3).reshape(10, 128, 16)
    self.assertEqual(check(split, ref).verdict, EQUAL)

  def test_looped_send_gather_multicast(self):
    @dsl.kernel(cores=10)
    def looped(x: bh.dram((4, 10, 16, 16))):
      out = bh.dram.empty(x)
      for t in bh.loop(4):
        v = x[t, bh.core.id].read()
        p = v.send(to=(0, (bh.core.y + 1) % 10), source=(0, (bh.core.y + 9) % 10))
        g = p.gather(root=(0, 0), at=bh.core.y, count=10)
        total = bh.zeros((16, 16))
        for k in bh.loop(10): total += g[k].unpack_dst()
        b = total.pack().multicast(to=bh.core.all, root=(0, 0))
        out[t, bh.core.id] = (p.unpack_dst() + b.unpack_dst()).pack()
      return out
    def ref(x):
      p = Tensor.cat(x[:, 9:10], x[:, :9], dim=1)
      return p + p.sum(1, keepdim=True)
    self.assertEqual(check(looped, ref, probe=True).verdict, PROBED_OK)

  def test_gather_wrong_slot(self):
    @dsl.kernel(cores=10)
    def bad(x: bh.dram((10, 16, 16))):
      out = bh.dram.empty((16, 16))
      g = x[bh.core.id].read().gather(root=(0, 0), at=9 - bh.core.id, count=10)
      with bh.when(bh.core.id == 0): out[...] = g[0]
      return out
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(bad, lambda x: x[0], probe=True)


if __name__ == "__main__":
  unittest.main()
