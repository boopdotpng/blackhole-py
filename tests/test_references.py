import unittest
from tinybh import Buffer, Program, SpecGraph, UOp, function, lower_inline, lower_spec, param
from tinygrad.uop.ops import AxisType, Ops
from examples.models import gdn, inkling, llama3, qwen

class TestReferences(unittest.TestCase):
  def test_output_axes_are_not_bound_reduction_axes(self):
    x = param(0, (4, 4))
    self.assertIsNot(lower_inline(x), lower_inline(x.T))
    self.assertIsNot(lower_inline(x[0, :].expand(4, 4)), lower_inline(x[:, 0].expand(4, 4)))
    for axis in (0, 1):
      u = lower_inline(x.sum(axis))
      self.assertEqual(len(u.ranges), 1)
      self.assertNotIn(u.src[1], u.ranges)

  def test_standalone_contraction(self):
    x, w = Buffer((32, 64)).to_tensor(0), Buffer((48, 64)).to_tensor(1)
    ref = lower_spec(x @ w.T)
    # The compiler can hand off the indexed expression directly, without a Tensor trace or a JIT.
    m, n = UOp.range(32, 0, AxisType.LOOP), UOp.range(48, 1, AxisType.LOOP)
    k = UOp.range(64, 10, AxisType.WEAK)
    def contraction(offset):
      dot = (x.uop.base.index(m*64+k) * w.uop.base.index(offset)).reduce(k, arg=Ops.ADD)
      return SpecGraph((dot,), (), {}, ((32,48),))
    ref.check(contraction(n*64+k))
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): ref.check(contraction(k*48+n))
    ref.check((x[:, None, :] * w[None, :, :]).sum(-1))
    ref.check((x.reshape(32,1,4,16) * w.reshape(1,48,4,16)).sum((2,3)))
    with self.assertRaisesRegex(ValueError, "UNKNOWN at output 0"):
      ref.check(x @ w.reshape(64,48))
    with self.assertRaisesRegex(TypeError, "packed program"):
      ref.check(Program(bytes(64)))

  def test_calls(self):
    @function
    def block(x, b): return x.silu() + b
    x, a, b = param(0, (4,4)), param(1, (4,)), param(2, (4,))
    def model(a, b): return block(block(x.sum(0), a), b)
    ref = lower_spec(model(a, b))
    self.assertEqual(len(ref.calls), 1)
    self.assertFalse(next(iter(ref.calls.values())).calls)
    self.assertTrue(any(s.src[0].op is Ops.REDUCE for s in ref.stages))
    ref.check(model(a, b))
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): ref.check(model(b, a))
    with self.assertRaisesRegex(ValueError, "UNKNOWN"): ref.check(block(x.sum(0), a))

  def test_state_is_an_output(self):
    state, out = gdn.reference()
    ref = lower_spec((state, out))
    self.assertEqual(ref.shapes, ((16,64,64), (16,64)))
    ref.check(gdn.reference())
    with self.assertRaisesRegex(ValueError, "output shapes"): ref.check(out)
    with self.assertRaisesRegex(ValueError, "UNKNOWN at output 0"): ref.check((param(0, state.shape), out))

  def test_inkling_prefill(self):
    ref = lower_spec(inkling.reference())
    self.assertEqual(ref.shapes, ((200058,),))
    nodes = ref.outputs[0].toposort()
    # 48 visits with attention + MoE, 47 attention mixes, 48 MLP mixes,
    # 2 cross-pass mixes, 48 controllers and the final readout mix.
    self.assertEqual(sum(u.op is Ops.CALL for u in nodes), 242)
    self.assertLess(len(ref.calls), 24)
    for body in ref.calls.values():
      self.assertFalse(body.calls)
      self.assertFalse({Ops.RESHAPE, Ops.PERMUTE, Ops.EXPAND, Ops.PAD, Ops.SHRINK} & {n.op for n in body.outputs[0].toposort()})
    ref.check(inkling.reference())

  def test_llama3_and_qwen_whole_model_checks(self):
    for mod, expected_calls, expected_bodies in ((llama3, 16, 1), (qwen, 64, 2)):
      ref = lower_spec(mod.reference())
      self.assertEqual(len(ref.calls), expected_bodies)
      self.assertEqual(sum(u.op is Ops.CALL for u in ref.outputs[0].toposort()), expected_calls)
      ref.check(mod.reference())
