from __future__ import annotations
import collections, math, unittest
import tinybh as bh
from tinybh import SpecGraph, Tensor, bind_params, check, EQUAL, function, dtypes, lower_inline, lower_model, lower_spec, nn, param
from tinygrad import Ops
from infserver.models.qwen3_8_27b import kernels as qwen_kernels, spec as qwen_spec
from infserver.models.inkling import kernels as inkling_kernels, spec as inkling_spec
from examples.models import gdn as gdn_spec, llama3 as llama3_spec

_FORBIDDEN_MOPS = {"RESHAPE", "PERMUTE", "EXPAND", "PAD", "SHRINK", "STACK", "DETACH"}

def _all_ops(sg:SpecGraph) -> collections.Counter:
  c: collections.Counter = collections.Counter()
  for u in sg.outputs:
    for n in u.toposort(gate=lambda x: x.op is not Ops.CALL): c[n.op.name] += 1
  for sub in sg.calls.values(): c.update(_all_ops(sub))
  return c

class TestPreSplitSpecLowering(unittest.TestCase):
  def test_symbolic_equivalence_rewrites(self):
    Mp, Kp, Np = 19, 37, 25
    xp, wp = param(0, (Mp, Kp)), param(1, (Kp, Np))
    xt = xp.pad(((0, 32 - Mp), (0, 48 - Kp))).reshape(2, 16, 3, 16).permute(0, 2, 1, 3)
    wt = wp.pad(((0, 48 - Kp), (0, 32 - Np))).reshape(3, 16, 2, 16).permute(0, 2, 1, 3)
    yt = (xt.reshape(2, 3, 1, 16, 16, 1) * wt.reshape(1, 3, 2, 1, 16, 16)).sum((1, 4))
    self.assertIs(lower_inline(xp @ wp), lower_inline(yt.permute(0, 2, 1, 3).reshape(32, 32)[:Mp, :Np]))

    M, K, N = 32, 64, 48
    b_in, w1, w2 = param(0, (M, K)), param(1, (K, N)), param(2, (N, K))
    grad = ((b_in @ w1).silu() @ w2).sum().gradient(w1)[0]
    self.assertIs(lower_inline(grad), lower_spec(grad).inline_output(0))

  def test_class_model_nn_whole_graph_verification(self):
    class Block:
      def __init__(self, d:int, f:int):
        self.norm = nn.RMSNorm(d)
        self.w1 = nn.Linear(d, f, bias=False)
        self.w2 = nn.Linear(f, d, bias=False)

      @function
      def __call__(self, x:Tensor) -> Tensor:
        return x + self.w2(self.w1(self.norm(x)).silu())

    class TiledBlock(Block):
      @function
      def __call__(self, x:Tensor) -> Tensor:
        h = self.norm(x)
        t, d = h.shape
        f = self.w1.weight.shape[0]
        # Split-K tiled matmul inside the @function layer body
        y1 = (h.reshape(t, 1, 4, d // 4) * self.w1.weight.reshape(1, f, 4, d // 4)).sum((2, 3)).silu()
        y2 = (y1.reshape(t, 1, 4, f // 4) * self.w2.weight.reshape(1, d, 4, f // 4)).sum((2, 3))
        return x + y2

    class Model:
      def __init__(self, block_cls=Block, layers:int=8, d:int=64, f:int=128, vocab:int=256):
        self.embed = nn.Embedding(vocab, d)
        self.layers = [block_cls(d, f) for _ in range(layers)]
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

      def __call__(self, tokens:Tensor) -> Tensor:
        x = self.embed(tokens)
        for layer in self.layers:
          x = layer(x)
        return self.head(self.norm(x))

    tok = param(0, (16,), dtypes.i32)
    ref = lower_model(Model(Block), tok)
    # 8 layers deduplicate to 1 Ops.CALL body
    self.assertEqual(len(ref.calls), 1)
    self.assertEqual(sum(n.op is Ops.CALL for n in ref.outputs[0].toposort()), 8)
    # Whole-model verification passes even when the layer body uses split-K tiled contractions!
    ref.check(lower_model(Model(TiledBlock), tok))

    # Bind in canonical order before swapping execution order
    m_bad = Model(Block)
    bind_params(m_bad, start=1)
    x = m_bad.embed(tok)
    for i in [0, 1, 3, 2, 4, 5, 6, 7]:
      x = m_bad.layers[i](x)
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      ref.check(m_bad.head(m_bad.norm(x)))

    # Whole-model autograd works directly with nn.state.get_parameters(model) and deduplicates fwd + bwd CALL bodies
    m_train = Model(Block, layers=4, d=32, f=64, vocab=64)
    tgt = param(1, (16,), dtypes.i32)
    l = m_train(tok).sparse_categorical_crossentropy(tgt)
    grads = l.gradient(*nn.state.get_parameters(m_train))
    sg_train = lower_spec((l, *grads), params=m_train)
    self.assertEqual(len(sg_train.outputs), 1 + len(grads))
    self.assertEqual(len(sg_train.calls), 2)  # 1 fwd layer body + 1 bwd layer body across all 4 layers
    for body in sg_train.calls.values():
      self.assertFalse(_FORBIDDEN_MOPS & _all_ops(body).keys())
    m_train2 = Model(Block, layers=4, d=32, f=64, vocab=64)
    l2 = m_train2(tok).sparse_categorical_crossentropy(tgt)
    sg_train.check((l2, *l2.gradient(*nn.state.get_parameters(m_train2))), params=m_train2)

  def test_tinygrad_cache_dir_points_to_tinybh(self):
    import os
    from tinygrad.helpers import CACHEDB, cache_dir
    self.assertEqual(os.path.basename(cache_dir), "tinybh")
    self.assertTrue(CACHEDB.endswith(os.path.join("tinybh", "cache.db")))


class TestProductionKernelVerification(unittest.TestCase):
  """Pure-symbolic verification of real Qwen 3.8 27B and Inkling 2 Mini kernels against their colocated specs."""

  def test_qwen_centered_rmsnorm(self):
    res = check(
      qwen_kernels.make_centered_rmsnorm(),
      lambda x, w: (x.reshape(-1).rmsnorm(eps=qwen_spec.EPS) * (w.reshape(-1) + 1.0)).reshape(x.shape),
      bh.Buffer((qwen_kernels.D_BLK, 4, 1, 16)),
      bh.Buffer((qwen_kernels.D_BLK, 4, 1, 16)),
    )
    self.assertEqual(res.verdict, EQUAL)

  def test_qwen_gemv_and_swiglu(self):
    res_gemv = check(
      qwen_kernels.make_gemv(cores=8, slab=4, fidelity=2),
      lambda x, w: (x.reshape(1, 128) @ w.permute(1, 3, 0, 2, 4).reshape(128, -1)).reshape(8, 4, 1, 16),
      bh.Buffer((2, 4, 1, 16), dtypes.bf16),
      bh.Buffer((8, 8, 4, 16, 16), dtypes.bf16),
      fidelity=2,
    )
    self.assertEqual(res_gemv.verdict, EQUAL)

    def ref_swiglu(x, w):
      xv = x.reshape(1, 128)
      wg = w[:, 0].permute(1, 3, 0, 2, 4).reshape(128, -1)
      wu = w[:, 1].permute(1, 3, 0, 2, 4).reshape(128, -1)
      return ((xv @ wg).silu() * (xv @ wu)).reshape(8, 4, 1, 16)

    res_swiglu = check(
      qwen_kernels.make_swiglu_gu(cores=8, slab=4),
      ref_swiglu,
      bh.Buffer((2, 4, 1, 16), dtypes.bf16),
      bh.Buffer((8, 2, 8, 4, 16, 16), dtypes.bf16),
      fidelity=1,
    )
    self.assertEqual(res_swiglu.verdict, EQUAL)

  def test_qwen_gdn_conv4_and_gated_rms(self):
    def ref_conv4(qkvz, state, weights):
      x, st = qkvz.reshape(1, -1), state.reshape(3, -1)
      w = weights.permute(1, 0, 2, 3, 4).reshape(4, -1)
      y, ns = qwen_spec.conv4_silu(x, w, st)
      return y.reshape(qkvz.shape), ns.reshape(state.shape)

    self.assertEqual(check(
      qwen_kernels.make_gdn_conv4_decode(cores=8),
      ref_conv4,
      bh.Buffer((8, 4, 1, 16)),
      bh.Buffer((3, 8, 4, 1, 16)),
      bh.Buffer((8, 4, 4, 1, 16)),
    ).verdict, EQUAL)

    def ref_gated_rms(o_raw, qkvz, gdn_norm):
      o, z, w = o_raw.reshape(4, 64), qkvz.reshape(4, 64), gdn_norm.reshape(64)
      return (o.rmsnorm(eps=qwen_spec.EPS) * w * z.silu()).reshape(4, 4, 1, 16)

    self.assertEqual(check(
      qwen_kernels.make_gdn_gated_rms(vh=4, vd_t=4, z_off_blk=0),
      ref_gated_rms,
      bh.Buffer((4, 4, 1, 16)),
      bh.Buffer((4, 4, 1, 16)),
      bh.Buffer((4, 1, 16)),
    ).verdict, EQUAL)

  def test_qwen_qk_centered_partial_rope_full_28_heads(self):
    def ref_qk_rope(qkvg, q_norm, k_norm, cos_tab, sin_tab):
      pos = bh.UOp.variable("pos", 0, 7)
      h_q, h_kv, chunks, hd = qwen_spec.H_Q, qwen_spec.H_KV, qwen_spec.HD // 64, qwen_spec.HD
      q = qkvg[:h_q * chunks].reshape(h_q, hd)
      k = qkvg[2 * h_q * chunks : (2 * h_q + h_kv) * chunks].reshape(h_kv, hd)
      qn = q.rmsnorm(eps=qwen_spec.EPS) * (q_norm.reshape(hd) + 1.0)
      kn = k.rmsnorm(eps=qwen_spec.EPS) * (k_norm.reshape(hd) + 1.0)
      cs, sn = cos_tab[pos].reshape(32), sin_tab[pos].reshape(32)
      qr = qwen_spec.partial_rope(qn, cs, sn, rope_dim=64)
      kr = qwen_spec.partial_rope(kn, cs, sn, rope_dim=64)
      return qr.cat(kr, dim=0).reshape(h_q + h_kv, chunks, 4, 1, 16)

    res = check(
      qwen_kernels.make_qk_centered_partial_rope(),
      ref_qk_rope,
      bh.Buffer(((2 * qwen_spec.H_Q + qwen_spec.H_KV) * 4, 4, 1, 16)),
      bh.Buffer((16, 1, 16)),
      bh.Buffer((16, 1, 16)),
      bh.Buffer((8, 2, 1, 16)),
      bh.Buffer((8, 2, 1, 16)),
    )
    self.assertEqual(res.verdict, EQUAL)

  def test_inkling_embed_and_mix_messages(self):
    def ref_embed(table, tokens, gamma, streams):
      pos = bh.UOp.variable("pos", 0, 7)
      tok = tokens[pos, 0, 0].int().clip(0, table.shape[0] - 1)
      row = table[tok].reshape(inkling_kernels.WIDTH).rmsnorm(eps=1e-6) * gamma.reshape(inkling_kernels.WIDTH)
      return row.reshape(1, 9, 16, 16).cat(streams[1:], dim=0)

    self.assertEqual(check(
      inkling_kernels.embed,
      ref_embed,
      bh.Buffer((16, 9, 16, 16), dtypes.bf16),
      bh.Buffer((8, 1, 16), dtypes.i32),
      bh.Buffer((9, 16, 16)),
      bh.Buffer((4, 9, 16, 16)),
    ).verdict, EQUAL)

    def ref_mix_messages(streams, queries, messages):
      rows = streams[1:3].reshape(2, inkling_kernels.WIDTH)
      q = queries.reshape(48, inkling_kernels.WIDTH)
      values = rows.rmsnorm(eps=1e-6)
      return (((q @ values.transpose(-1, -2)) / math.sqrt(inkling_kernels.WIDTH)).softmax(-1) @ values).reshape(48, 9, 16, 16)

    self.assertEqual(check(
      bh.kernel(inkling_kernels.mix_messages.fn, cores=48, row=1),
      ref_mix_messages,
      bh.Buffer((4, 9, 16, 16)),
      bh.Buffer((48, 9, 16, 16)),
      bh.Buffer((48, 9, 16, 16)),
    ).verdict, EQUAL)


class TestModelReferences(unittest.TestCase):
  def test_output_axes_and_standalone_contraction(self):
    from tinygrad.uop.ops import AxisType
    x = param(0, (4, 4))
    self.assertIsNot(lower_inline(x), lower_inline(x.T))
    self.assertIsNot(lower_inline(x[0, :].expand(4, 4)), lower_inline(x[:, 0].expand(4, 4)))
    for axis in (0, 1):
      u = lower_inline(x.sum(axis))
      self.assertEqual(len(u.ranges), 1)
      self.assertNotIn(u.src[1], u.ranges)

    a, w = bh.Buffer((32, 64)).to_tensor(0), bh.Buffer((48, 64)).to_tensor(1)
    ref = lower_spec(a @ w.T)
    m, n = bh.UOp.range(32, 0, AxisType.LOOP), bh.UOp.range(48, 1, AxisType.LOOP)
    k = bh.UOp.range(64, 10, AxisType.WEAK)
    def contraction(offset):
      dot = (a.uop.base.index(m * 64 + k) * w.uop.base.index(offset)).reduce(k, arg=Ops.ADD)
      return SpecGraph((dot,), (), {}, ((32, 48),))
    ref.check(contraction(n * 64 + k))
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): ref.check(contraction(k * 48 + n))
    ref.check((a[:, None, :] * w[None, :, :]).sum(-1))
    ref.check((a.reshape(32, 1, 4, 16) * w.reshape(1, 48, 4, 16)).sum((2, 3)))
    with self.assertRaisesRegex(ValueError, "UNKNOWN at output 0"): ref.check(a @ w.reshape(64, 48))
    with self.assertRaisesRegex(TypeError, "packed program"): ref.check(bh.Program(bytes(64)))

  def test_calls_and_state_outputs(self):
    @function
    def block(x, b): return x.silu() + b
    x, a, b = param(0, (4, 4)), param(1, (4,)), param(2, (4,))
    def model(a, b): return block(block(x.sum(0), a), b)
    ref = lower_spec(model(a, b))
    self.assertEqual(len(ref.calls), 1)
    self.assertFalse(next(iter(ref.calls.values())).calls)
    self.assertTrue(any(s.src[0].op is Ops.REDUCE for s in ref.stages))
    ref.check(model(a, b))
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): ref.check(model(b, a))
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): ref.check(block(x.sum(0), a))

    state, out = gdn_spec.reference()
    ref_gdn = lower_spec((state, out))
    self.assertEqual(ref_gdn.shapes, ((16, 64, 64), (16, 64)))
    ref_gdn.check(gdn_spec.reference())
    with self.assertRaisesRegex(ValueError, "output shapes"): ref_gdn.check(out)
    with self.assertRaisesRegex(ValueError, "UNKNOWN at output 0"): ref_gdn.check((param(0, state.shape), out))

  def test_whole_model_specs(self):
    ref = lower_spec(inkling_spec.reference())
    self.assertEqual(ref.shapes, ((200058,),))
    self.assertEqual(sum(u.op is Ops.CALL for u in ref.outputs[0].toposort()), 242)
    self.assertLess(len(ref.calls), 24)
    for body in ref.calls.values():
      self.assertFalse(body.calls)
      self.assertFalse(_FORBIDDEN_MOPS & {n.op.name for n in body.outputs[0].toposort()})
    ref.check(inkling_spec.reference())

    for mod, expected_calls, expected_bodies in ((llama3_spec, 16, 1), (qwen_spec, 64, 2)):
      ref_m = lower_spec(mod.reference())
      self.assertEqual(len(ref_m.calls), expected_bodies)
      self.assertEqual(sum(u.op is Ops.CALL for u in ref_m.outputs[0].toposort()), expected_calls)
      ref_m.check(mod.reference())


if __name__ == "__main__":
  unittest.main()
