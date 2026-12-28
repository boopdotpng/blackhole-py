"""Offline checks of Stage 2 lifting, precision budgets, composition and counterexamples."""
from __future__ import annotations

import subprocess
import sys

import pytest

import tinybh as bh
from examples import train_llama3 as llama
from examples.gdn import CORES, SPECS, gdn_step_sfpu
from examples.matmul_peak import KT, RM, RN, convert, matmul_peak
from examples.models import gdn as gdn_model
from tinybh import dtypes
from tinybh.runtime import P150
from tinybh.verify import Tensor, check
from tinybh.verify.lift import trace
from tinygrad import Ops, UOp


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
  cols, rows = P150.shape
  left = a.permute(0, 1, 3, 2, 4).reshape(1, rows, RM, 1, 64, KT * 16)
  right = b.reshape(cols, 1, 1, RN, KT * 16, 64)
  return (left @ right).reshape(cols * rows, RM, RN, 64, 64)[:P150.workers]


class TestExamplesVerify:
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
    assert check(_attention, ref, q, kv, kv, m)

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
    assert check(bh.kernel(llama.attn_fwd, cores=hq), ref, *args)

  def test_llama3_embed_bwd_sparse(self):
    c = llama.LLAMA3_TINY
    tr = trace(bh.kernel(llama.embed_bwd_sparse, cores=c.db), bh.Buffer((8, c.db, 4, 16, 1, 16)),
               bh.Buffer((8, 1, 16), dtypes.i32), bh.Buffer((c.db, c.vt, 4, 16, 1, 16)))
    assert tr.math.shapes == ((c.db, c.vt, 4, 16, 1, 16),)
    assert "cannot invert load_l1-dependent write offset" in tr.opaque[0]

  @pytest.mark.parametrize("n", [11, 293])
  def test_convert_uneven_shard(self, n):
    k = bh.kernel(convert, dtype=dtypes.bf16)
    buf = bh.Buffer((n, 4, 16, 16))
    assert check(k, lambda x: x, buf)
    pack_ops = [o for o in k.precision(buf).ops if o.unit == "pack"]
    assert pack_ops and all(not o.intermediate for o in pack_ops)

  def test_gdn_against_model(self):
    with pytest.raises(ValueError, match="UNKNOWN"):
      check(bh.kernel(gdn_step_sfpu, cores=CORES), _ref_gdn, *SPECS)
    k = bh.kernel(gdn_step_sfpu, cores=CORES)
    assert check(k, _ref_gdn, *SPECS, assume=_GDN_ASSUME)
    assert k.precision(*SPECS).bits_off == 0.0

  def test_corrupted_gdn_state_detected(self):
    def wrong(state, q, k, v, gates): return state, _ref_gdn(state, q, k, v, gates)[1]
    with pytest.raises(ValueError, match="UNKNOWN at output 0"):
      check(bh.kernel(gdn_step_sfpu, cores=CORES), wrong, *SPECS, assume=_GDN_ASSUME)

  @pytest.mark.parametrize("dtype,fidelity", [(dtypes.f16, 4), (dtypes.bfp4, 1)], ids=["f16-hi4", "bfp4-lo1"])
  def test_matmul_peak_138_cores_equal(self, dtype, fidelity):
    cols, rows = P150.shape
    args = bh.Buffer((rows, RM, KT, 64, 16), dtype), bh.Buffer((cols, RN, KT, 16, 64), dtype)
    impl = bh.kernel(matmul_peak, fidelity=fidelity)
    assert check(impl, _ref_matmul_peak, *args)
    tr = trace(impl, *args)
    assert tr.kernels[0].program.cores == P150.workers
    assert not any(q.code.endswith("_partial_omit") for q in impl.precision(*args).quirks)
    reductions = [u for u in tr.math.outputs[0].toposort() if u.op is Ops.REDUCE]
    assert len(reductions) == 1
    assert [r.src[0].arg for r in reductions[0].src[1:]] == [4096]


def _mm(g, x, w, fidelity=None):
  for k, s in g.loop(x.shape[0], carry=dict(acc=bh.zeros((16, 16)))):
    s.next(acc=s.acc + x[k].read().matmul(w[k].read(), fidelity=fidelity))
  return s.acc


def _ref_mm(x, w): return x.permute(1, 0, 2).reshape(16, -1) @ w.reshape(-1, 16)


class TestCompositionAndCompare:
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
    ref = lambda x, w: _ref_mm(x, w).relu()
    assert check(two_stage, ref, *inputs)
    assert check(fused, ref, *inputs)

  def test_fidelity_and_precision_delta(self):
    @bh.kernel(cores=1)
    def hi(g, x, w): return _mm(g, x, w, 3).pack()
    @bh.kernel(cores=1)
    def lo(g, x, w): return _mm(g, x, w, 2).pack()

    pair = [bh.Buffer((2, 16, 16), dtypes.bf16)] * 2
    assert check(lo, _ref_mm, *pair)
    assert check(hi, _ref_mm, *pair)
    assert lo.precision(*pair).bits_off > hi.precision(*pair).bits_off

  def test_grad_and_vjp(self):
    @bh.kernel(cores=1)
    def twice(g, x): return (x.read() * 2.).pack()
    @bh.kernel(cores=1)
    def mul(g, x, y): return (x.read() * y.read()).pack()
    @bh.kernel(cores=1)
    def backward(g, dy, x): return (dy.read() * x).pack()
    def train(dy, x): return mul(x, x), backward(dy, twice(x))

    x, dy = bh.Buffer((16, 16)), bh.Buffer((16, 16))
    assert check(twice, lambda x: (x * x).sum().gradient(x)[0], x)
    assert check(train, lambda dy, x: ((y := x * x), y.gradient(x, gradient=dy)[0]), dy, x)

  def test_hidden_update_propagates(self):
    @bh.kernel(cores=1)
    def update(g, x): x[1] = (x[1].read() * 2.).pack()
    @bh.kernel(cores=1)
    def get(g, x): return x[1].read()
    def pipeline(x):
      assert update(x) is None
      return get(x)
    assert check(pipeline, lambda x: x[1] * 2., bh.Buffer((3, 16, 16)))


class TestSoundness:
  def test_wrong_index_and_shape(self):
    @bh.kernel(cores=4)
    def buggy(g, x, bias):
      out, b = g.dram(x), bias.read()
      for i in g.shard(x.shape[0]): out[i] = (x[0].read() + b).silu().pack(dtypes.bf16)
      return out
    args = bh.Buffer((11, 16, 16), dtypes.bf16), bh.Buffer((16, 16))
    with pytest.raises(ValueError, match="UNKNOWN"): check(buggy, lambda x, b: (x + b).silu(), *args)
    with pytest.raises(ValueError, match="DIFFERENT: expected output shapes"): check(buggy, lambda x, b: (x + b).silu()[:5], *args)

  def test_bad_l1_acc_predicate(self):
    @bh.kernel(cores=1)
    def bad(g, x):
      buf = g.l1((16, 16))
      for k in g.loop(4): x[k].read().pack(to=buf, add=k > 1)
      return buf
    x = bh.Buffer((4, 16, 16))
    with pytest.raises(ValueError, match="UNKNOWN"): check(bad, lambda x: x.sum(0), x)
    assert check(bad, lambda x: x[1:].sum(0), x)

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
      with pytest.raises(ValueError, match="UNKNOWN"): check(impl, lambda x: x, x)
      assert check(impl, lambda x: Tensor.cat(x[:2], x[2:] * 2., dim=0), x)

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
    with pytest.raises(ValueError, match="UNKNOWN"): check(swap, lambda x: x.sum(0), x4)
    assert check(swap, lambda x: x[0] * 2 + x[1] + x[2] * 2 + x[3], x4)
    with pytest.raises(ValueError, match="UNKNOWN"): check(cross, lambda x: x * 3, x1)
    assert check(cross, lambda x: x[:1] * 2 + x, x1)
    assert check(last, lambda x: x[-1], x4)

  @pytest.mark.parametrize("rows", [1, 2, 4, 8, 16])
  def test_triangle_mask_rows(self, rows):
    @bh.kernel(cores=1)
    def triangle(g, x): return (bh.lane_row() >= bh.lane_col()).where(x.read(), -1e30).pack()
    assert check(triangle, lambda x: (Tensor.arange(x.shape[-2])[:, None] >= Tensor.arange(16)).where(x, -1e30), bh.Buffer((2, rows, 16)))

  def test_lanes_masks_and_padded_sum(self):
    @bh.kernel(cores=1)
    def add_lane(g, x): return (x.read() + (bh.lane_row() * 16 + bh.lane_col()).cast(dtypes.f32)).pack()
    @bh.kernel(cores=1)
    def mask(g, x): return (bh.lane_col() < bh.splat(g.param("rem", 0, 17))).where(x.read(), 0.).pack()
    @bh.kernel(cores=1)
    def from_l1(g, x, counts): return (bh.lane_col() < bh.splat(counts.read().scalar(3))).where(x.read(), 0.).pack()
    @bh.kernel(cores=1)
    def total(g, x): return x.read().exp().sum().pack()

    with pytest.raises(ValueError, match="UNKNOWN"):
      check(add_lane, lambda x: x + Tensor.arange(16).float(), bh.Buffer((4, 16)))
    assert check(add_lane, lambda x: x + Tensor.arange(64).float().reshape(4, 16), bh.Buffer((4, 16)))
    def col_spec(x, rem): return (Tensor.arange(16) < rem).where(x, 0.)
    assert check(mask, lambda x: col_spec(x, UOp.variable("rem", 0, 16)), bh.Buffer((1, 16)))
    assert check(from_l1, lambda x, counts: col_spec(x, counts[0, 3]), bh.Buffer((1, 16)), bh.Buffer((1, 16), dtypes.i32))
    buf = bh.Buffer((1, 4), dtypes.bf16, _face=1, valid=(1, 60))
    assert check(total, lambda x: x.exp().sum().reshape(1, 1).expand(1, 16), buf)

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

    with pytest.raises(ValueError, match="UNKNOWN.*written"): check(partial, lambda x: x, bh.Buffer((4, 16, 16)))
    assert "exchange" in trace(peer, bh.Buffer((16, 16))).opaque[0]
    with pytest.raises(ValueError, match="UNKNOWN.*exchange"): check(peer, lambda x: x, bh.Buffer((16, 16)))
    with pytest.raises(ValueError, match="UNKNOWN"): check(bad_softplus, lambda x: x.softplus(), bh.Buffer((16, 16)))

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

    assert check(add, lambda x: x + 7, bh.Buffer((1, 16), dtypes.i32))
    assert check(lookup, lambda x, tab: tab[x[0, 0].int().clip(0, 7)], bh.Buffer((1, 16)), bh.Buffer((8, 1, 16)))
    def ref_stats(x):
      rows = Tensor.stack(x.sum(1, keepdim=True).expand(x.shape), x.max(1, keepdim=True).expand(x.shape))
      return rows, x.max(0, keepdim=True), x.max().reshape(1, 1).expand(1, 16)
    assert check(stats, ref_stats, bh.Buffer((16, 16)))
    assert check(transpose, lambda x: x.permute(2, 0, 1).reshape(16, 32), bh.Buffer((2, 16, 16), dtypes.bf16))

    @bh.kernel(cores=1)
    def edge_mask(g, x):
      o = g.dram((32, 32), dtypes.f32)
      o[...] = (x.read() + 0.0).pack(dtypes.f32, mask=(19, 23), fill=float("-inf"))
      return o
    def ref_mask(x):
      r, c = Tensor.arange(32).reshape(32, 1), Tensor.arange(32).reshape(1, 32)
      return ((r < 19) & (c < 23)).where(x, float("-inf"))
    assert check(edge_mask, ref_mask, bh.Buffer((32, 32), dtypes.f32))

    @bh.kernel(cores=1)
    def relu6(g, x):
      o = g.dram((32, 32), dtypes.f32)
      o[...] = (x.read() + 0.0).pack(dtypes.f32, relu=6.0)
      return o
    assert check(relu6, lambda x: x.clip(0.0, 6.0), bh.Buffer((32, 32), dtypes.f32))

    @bh.kernel(cores=1)
    def rm_add(g, x):
      o = g.dram(x)
      o[...] = (x.read() + 1.0).pack(dtypes.f32, layout=bh.ROW_MAJOR)
      return o
    assert check(rm_add, lambda x: x + 1.0, bh.Buffer((32, 64), dtypes.f32, layout=bh.ROW_MAJOR))

  def test_runtime_isolation(self):
    code = ("import sys, tinybh.runtime, tinybh.compiler.authored; "
            "assert 'tinygrad' not in sys.modules and 'tinybh.verify' not in sys.modules")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


class TestCollectivesVerify:
  def test_multicast_and_send(self):
    @bh.kernel(cores=16)
    def broadcast(g, x):
      out, v = g.dram(x), x[g.core.id].read()
      out[g.core.id] = (v + v.mcast(to=g.core.all, root=(0, 0))).pack()
      return out
    @bh.kernel(cores=20)
    def swap(g, x):
      out, v = g.dram(x), x[g.core.id].read()
      out[g.core.id] = (v - v.send(to=((g.core.x + 1) % 2, g.core.y))).pack()
      return out
    assert check(broadcast, lambda x: x + x[:1], bh.Buffer((16, 16, 16)))
    assert check(swap, lambda x: x - Tensor.cat(x[10:], x[:10], dim=0), bh.Buffer((20, 16, 16)))

  def test_gather_ksplit_and_wrong_slot(self):
    @bh.kernel(cores=80)
    def split(g, x, w):
      out = g.dram((10, 16, 16))
      parts = x[g.core.x].read().matmul(w[g.core.x, g.core.y].read()).pack().gather(root=(0, g.core.y), at=g.core.x, count=8)
      with g.when(g.core.x == 0):
        for k, s in g.loop(8, carry=dict(acc=bh.zeros((16, 16)))): s.next(acc=s.acc + parts[k])
        out[g.core.y] = s.acc.pack()
      return out
    def ref(x, w): return x.permute(1, 0, 2).reshape(16, 128) @ w.permute(1, 0, 2, 3).reshape(10, 128, 16)
    assert check(split, ref, bh.Buffer((8, 16, 16), dtypes.bf16), bh.Buffer((8, 10, 16, 16), dtypes.bf16))

    @bh.kernel(cores=10)
    def bad(g, x):
      out = g.dram((16, 16))
      parts = x[g.core.id].read().gather(root=(0, 0), at=9 - g.core.id, count=10)
      with g.when(g.core.id == 0): out[...] = parts[0]
      return out
    with pytest.raises(ValueError, match="UNKNOWN"): check(bad, lambda x: x[0], bh.Buffer((10, 16, 16)))

  def test_looped_send_gather_multicast(self):
    @bh.kernel(cores=10)
    def looped(g, x):
      out = g.dram(x)
      for t in g.loop(4):
        p = x[t, g.core.id].read().send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))
        parts = p.gather(root=(0, 0), at=g.core.y, count=10)
        for k, s in g.loop(10, carry=dict(acc=bh.zeros((16, 16)))): s.next(acc=s.acc + parts[k])
        b = s.acc.pack().mcast(to=g.core.all, root=(0, 0))
        out[t, g.core.id] = (p + b).pack()
      return out
    def ref(x):
      p = Tensor.cat(x[:, 9:10], x[:, :9], dim=1)
      return p + p.sum(1, keepdim=True)
    assert check(looped, ref, bh.Buffer((4, 10, 16, 16)))


class TestPrimitivesVerify:
  def test_shuffles_rope_and_sort_step(self):
    x3 = bh.Buffer((3, 16, 16))
    assert check(
      _shuffle.specialize(op="swap_adjacent"),
      lambda x: Tensor.stack(x.reshape(3, 16, 8, 2)[..., 1], x.reshape(3, 16, 8, 2)[..., 0], dim=-1).reshape(3, 16, 16),
      x3,
    )
    with pytest.raises(ValueError, match="UNKNOWN"): check(_shuffle.specialize(op="swap_adjacent"), lambda x: x, x3)

    assert check(_shuffle.specialize(op="shift_cols", args=(3,)), lambda x: x[:, :, :-3].pad(((0, 0), (0, 0), (3, 0))), x3)
    assert check(_shuffle.specialize(op="shift_cols", args=(-5,)), lambda x: x[:, :, 5:].pad(((0, 0), (0, 0), (0, 5))), x3)
    assert check(_shuffle.specialize(op="shift_rows", args=(2,)), lambda x: x[:, :-2, :].pad(((0, 0), (2, 0), (0, 0))), x3)
    assert check(_shuffle.specialize(op="shift_rows", args=(-3,)), lambda x: x[:, 3:, :].pad(((0, 0), (0, 3), (0, 0))), x3)

    def ref_rope(x, c, s):
      xp = x.reshape(3, 16, 8, 2)
      return x * c + Tensor.stack(-xp[..., 1], xp[..., 0], dim=-1).reshape(3, 16, 16) * s
    assert check(_rotary, ref_rope, x3, x3, x3)

    def ref_sort1(x):
      xp = x.reshape(3, 16, 8, 2)
      return Tensor.stack(xp[..., 0].minimum(xp[..., 1]), xp[..., 0].maximum(xp[..., 1]), dim=-1).reshape(3, 16, 16)
    assert check(_shuffle.specialize(op="sort_step", args=(1, 16)), ref_sort1, x3)
    @bh.kernel(cores=1)
    def sort1_desc(g, data): return data.read().sort_step(1, 16, descending=True).pack()
    with pytest.raises(ValueError, match="UNKNOWN"): check(sort1_desc, ref_sort1, x3)

  def test_barrier_remote_read_and_l1_copy(self):
    @bh.kernel(cores=13)
    def pull_dram(g, x):
      w = g.l1((16, 16), x.dtype, shared=True)
      w[...] = x[g.core.id].read()
      g.barrier(g.core.col)
      out = g.dram(x)
      out[g.core.id] = w.remote_read((g.core.x, 0)).l1_copy()
      return out
    x = bh.Buffer((13, 16, 16))
    assert check(pull_dram, lambda x: x[(Tensor.arange(13) // 10) * 10], x)
    with pytest.raises(ValueError, match="UNKNOWN"): check(pull_dram, lambda x: x, x)

  def test_store_l1_straight_and_loop(self):
    @bh.kernel(cores=1)
    def indexed_store(g, x):
      k, data = g.l1((1, 16), dtypes.i32), x.read()
      k.store_l1(0, 1)
      a = data[k.scalar()] + 1
      k.store_l1(0, 0)
      return bh.stack(a, data[k.scalar()] + 1).pack()
    assert check(indexed_store, lambda x: Tensor.stack(x[1] + 1, x[0] + 1), bh.Buffer((2, 16, 16)))

    @bh.kernel(cores=1)
    def loop_store(g):
      out = g.l1((1, 16), dtypes.i32)
      for i in g.loop(16): out.store_l1(i, i * 3 + 1)
      return out
    assert check(loop_store, lambda: (Tensor.arange(16, dtype=dtypes.i32) * 3 + 1).reshape(1, 16))
    with pytest.raises(ValueError, match="UNKNOWN"):
      check(loop_store, lambda: (Tensor.arange(16, dtype=dtypes.i32) * 3).reshape(1, 16))

  def test_static_channel_pipeline(self):
    def ref(x): return x + ((Tensor.arange(x.shape[0]) % 2) == 0).where(0.0, 1.0).reshape(-1, 1, 1)
    assert check(_pipeline.specialize(depth=3), ref, bh.Buffer((50, 16, 16)))
    with pytest.raises(ValueError, match="UNKNOWN"): check(_pipeline.specialize(depth=3), lambda x: x, bh.Buffer((50, 16, 16)))

  def test_queue_capture_and_jit_model(self):
    @bh.kernel(cores=1)
    def add_bias(g, x, b): return (x.read() + b.read()).pack()
    @bh.kernel(cores=1)
    def act(g, x): return x.silu().pack()

    class MiniModel:
      def __init__(self, b): self.b = b
      @bh.jit
      def step(self, x): return act(add_bias(x, self.b))

    x, b = bh.Buffer((16, 16)), bh.Buffer((16, 16))
    m = MiniModel(b)
    q = m.step.capture(x)
    assert check(q, lambda x, b: (x + b).silu())
    assert q.precision().total_launches == 2
    assert q.cycles() > 0.0

    # Same Model runs identically under NULL=1 without capture() or hardware!
    with bh.Context(NULL=1):
      x_null, b_null = bh.Buffer.empty((16, 16)), bh.Buffer.empty((16, 16))
      m_null = MiniModel(b_null)
      m_null.step(x_null)
      assert check(m_null.step, lambda x, b: (x + b).silu())
      assert m_null.step.precision().total_launches == 2
      assert m_null.step.cycles() > 0.0

  def test_new_fpu_primitives_verify(self):
    t4 = bh.Buffer((4, 16, 16), dtypes.bf16)
    t1 = bh.Buffer((1, 16, 16), dtypes.bf16)
    t1r = bh.Buffer((1, 1, 16), dtypes.bf16)

    # 1. MOVB2D broadcasts (row, col, scalar, 1-row expand)
    @bh.kernel(cores=1)
    def bcast_k(g, x, r):
      return (x.read().bcast(row=3).pack(), x.read().bcast(col=0).pack(),
              x.read().bcast(row=2, col=0).pack(), r.read().bcast(row=0).pack())
    assert check(bcast_k, lambda x, r: (
      x[:, 3:4, :].expand(4, 16, 16), x[:, :, :1].expand(4, 16, 16),
      x[:, 2:3, :1].expand(4, 16, 16), r.expand(1, 16, 16),
    ), t4, t1r)

    # 2. FPU ELWADD / ELWSUB / ELWMUL SrcB broadcasts (1f -> 4f and 4f -> 4f, plus .T)
    @bh.kernel(cores=1)
    def elw_bc(g, a, b1, b4):
      a_l, b1_l, b4_l = a.read(), b1.read(), b4.read()
      return (a_l.elwadd(b1_l.bcast(row=0)).pack(),
              a_l.T.elwsub(b4_l.bcast(col=0)).pack(),
              a_l.elwmul(b1_l.bcast(row=0, col=0), fidelity=3).pack())
    assert check(elw_bc, lambda a, b1, b4: (
      a + b1[:, :1, :], a.transpose(-1, -2) - b4[:, :, :1], a * b1[:, :1, :1],
    ), t4, t1, t4)

    # 3. GMPOOL max(over=bh.rows) & full max(), MVMUL-ones sum(over=bh.rows) & full sum()
    @bh.kernel(cores=1)
    def fpu_red(g, x):
      xl = x.read()
      return xl.max(over=bh.rows).pack(), xl.sum(over=bh.rows).pack(), xl.max().pack(), xl.sum().pack()
    assert check(fpu_red, lambda x: (
      x.max(axis=1, keepdim=True), x.sum(axis=1, keepdim=True),
      x.max().reshape(1, 1).expand(1, 16), x.sum().reshape(1, 1).expand(1, 16),
    ), t4)

    # 4. MOVD2A / MOVD2B (.to_src()) matmul & elementwise
    t0 = bh.Buffer((16, 16), dtypes.bf16)
    @bh.kernel(cores=1)
    def movd2src_k(g, q, k, v):
      ql, kl, vl = q.read(), k.read(), v.read()
      p = (ql @ kl).exp2()
      o1 = p.to_src() @ vl
      o2 = ql @ (kl + 1.0).to_src()
      o3 = (ql + 1.0).to_src().elwmul(vl)
      return o1.pack(), o2.pack(), o3.pack()
    assert check(movd2src_k, lambda q, k, v: (
      (q @ k).exp2() @ v, q @ (k + 1.0), (q + 1.0) * v,
    ), t0, t0, t0)
