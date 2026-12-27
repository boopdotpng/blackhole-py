from __future__ import annotations
import collections, unittest
from tinybh import SpecGraph, Tensor, bind_params, function, dtypes, lower_inline, lower_model, lower_spec, nn, param
from tinygrad import Ops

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

if __name__ == "__main__":
  unittest.main()
