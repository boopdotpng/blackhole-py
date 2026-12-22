"""Real Layer 1 graphs, including compilable mutations with unchanged kernel names."""
import unittest
from examples.gemv import gemv
from examples.verify_gemv import candidate, request
from tinybh import dtypes
from tinybh.compiler import kernel_5risc
from tinybh.compiler.lower import compile_kernel
from tinybh.ir.ops import Ops, UOp
from tinybh.verify.export_lean import find_lake
from tinybh.verify.gemv import GemvMismatch, GemvSpec, UnsupportedGemv, export_gemv, verify_gemv

def build(**kwargs):
  return gemv(2, 2, 8, chunk=4, **kwargs)(UOp.param(0, dtypes.float32, 256), UOp.param(1, dtypes.uint16, 256*128),
                                         UOp.param(2, dtypes.uint16, 128))

class TestGemvAdapter(unittest.TestCase):
  def test_unknown_programs_do_not_get_certificates(self):
    for sink in (build(act="sfpu"), build(reps=2), kernel_5risc("empty", lambda: {}, cores=1)()):
      with self.assertRaises(UnsupportedGemv): export_gemv(request, sink)

class TestLeanGemv(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    try: find_lake()
    except FileNotFoundError: raise unittest.SkipTest("requires Lean 4 and lake")

  def test_different_schedules(self):
    for args in ((2, 2, 4), (4, 1, 2), (1, 4, 8), (2, 2, 1)):
      verify_gemv(request, candidate(*args))

  def test_spec_independent_of_candidate(self):
    sink = build(phases=4)
    with self.assertRaisesRegex(GemvMismatch, "requested.rows"): verify_gemv(GemvSpec(128, 128), sink)
    with self.assertRaisesRegex(GemvMismatch, "requested.width"): verify_gemv(GemvSpec(256, 64), sink)
    with self.assertRaisesRegex(GemvMismatch, "candidate.relu"): verify_gemv(request, build(phases=4, act=None))
    with self.assertRaisesRegex(GemvMismatch, "candidate.cols"): verify_gemv(request, build(phases=4, cols=15))

  def test_precision_is_separate(self):
    sink = build(phases=3)
    verify_gemv(GemvSpec(256, 128, full_product=False), sink)
    with self.assertRaisesRegex(GemvMismatch, "candidate.phases"): verify_gemv(request, sink)

  def test_wrong_tile_indices(self):
    sink = build(phases=4)
    # Force a single index to zero in the existing graph. Each bad kernel
    # compiles, but reuses the wrong tile or overwrites another output.
    for shape, axis, name in (((1, 16), -1, "localX"), ((4, 16, 16), -1, "localW"),
                              ((4, 4, 16, 16), 1, "weights"), ((4, 1, 16), -1, "output")):
      with self.subTest(name=name):
        idx, = (u for u in sink.toposort() if u.op is Ops.INDEX and u.shape == shape)
        src = list(idx.src)
        src[axis] = src[axis].const_like(0)
        bad = sink.substitute({idx:idx.replace(src=tuple(src))})
        compile_kernel(bad)
        with self.assertRaisesRegex(GemvMismatch, f"candidate.{name}"): verify_gemv(request, bad)

  def test_multicast_membership(self):
    from dataclasses import replace
    from tinybh.compiler import mcast
    group = mcast(0, 0, 1, 2, 0, 0, 1)
    verify_gemv(request, build(phases=4, x_group=group))
    # The group size is correct but both workers claim rank zero.
    with self.assertRaisesRegex(GemvMismatch, "candidate.delivery"):
      verify_gemv(request, build(phases=4, x_group=replace(group, me=group.lead)))

  def test_same_graph_contract_across_launch_boundaries(self):
    from examples.verify_gemv import model
    from tinybh import Tensor
    from tinybh.verify.workload import verify_graph
    w, x = Tensor.empty(256*128, dtype=dtypes.uint16), Tensor.empty(128, dtype=dtypes.uint16)
    for fused in (True, False):
      output = model(w, x, fused).uop
      for call in output.toposort():
        if call.op is Ops.CALL: compile_kernel(call.body)
      verify_graph(request, output, weights=w.uop, x=x.uop)
    # The intermediate has no activation yet. A different input buffer
    # of the right size must not be mistaken for a producer edge either.
    mid = output.src[1].src_without_body[1]
    with self.assertRaises(GemvMismatch): verify_graph(request, mid, weights=w.uop, x=x.uop)
    with self.assertRaisesRegex(UnsupportedGemv, "missing producer"):
      verify_graph(request, output.substitute({mid:mid.src[0]}), weights=w.uop, x=x.uop)
    with self.assertRaisesRegex(UnsupportedGemv, "different model inputs"):
      verify_graph(request, output, weights=w.uop, x=Tensor.empty(128, dtype=dtypes.uint16).uop)
