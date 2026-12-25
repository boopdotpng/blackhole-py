"""Production-quality DSL grammar, metamorphic, adversarial, and minimizer test suite."""
import os
import sys
import unittest
from pathlib import Path
import numpy as np

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
  sys.path.insert(0, _TESTS_DIR)

from fuzz_dsl import (SFPUCase, SNode, adversarial_cases, build_choreo_kernel, build_metamorphic_family,
                      build_sfpu_kernel, gen_choreo_case, gen_sfpu_case, run_adversarial_suite, run_choreo_fuzz,
                      run_sfpu_fuzz, shrink_sfpu_case)
from interp import interpret
from tinybh.kernel import emit_program, lower_kernel


class TestDSLFuzz(unittest.TestCase):
  def setUp(self):
    os.environ["TT_QUIET"] = "1"

  def test_adversarial_verifier_rejects_all_illegal_kernels(self):
    failures = run_adversarial_suite()
    self.assertEqual(failures, [], f"Adversarial verifier failures: {failures}")

  def test_sfpu_grammar_fuzz_compile_and_interp(self):
    # Deterministic 80-seed grammar sweep through compile + emit + post-codegen hazard audit + Choreography IR oracle
    failures = run_sfpu_fuzz(80, start_seed=0, audit=True, interp=True, minimize=True)
    self.assertEqual(failures, [], f"SFPU fuzz failures: {failures[:5]}")

  def test_choreography_sync_fuzz_compile(self):
    # Deterministic 100-seed sweep across all 11 multi-core / sync / BFP / SFPLOADMACRO / RowMajor patterns + audit
    failures = run_choreo_fuzz(100, start_seed=1000, audit=True)
    self.assertEqual(failures, [], f"Choreography fuzz failures: {failures[:5]}")

  def test_metamorphic_schedule_equivalence_oracle(self):
    for fam in ("vector_chain", "gemm_schedules", "rowmajor_vs_tiled"):
      with self.subTest(family=fam):
        _, variants, np_inputs = build_metamorphic_family(fam, seed=42)
        ref = None
        ref_name = ""
        for vname, fn, specs in variants:
          ir = fn.trace(*specs)
          sp = lower_kernel(ir)
          emit_program(sp)
          out = interpret(ir, *np_inputs)
          cmp_val = out[0] if fam == "gemm_schedules" else out
          if fam == "gemm_schedules":
            for c_i in range(out.shape[0]):
              np.testing.assert_allclose(out[c_i], out[0], rtol=1e-4, atol=1e-4,
                                         err_msg=f"{fam}/{vname} core {c_i} mismatch")
          if ref is None:
            ref, ref_name = cmp_val, vname
          else:
            np.testing.assert_allclose(cmp_val, ref, rtol=1e-3, atol=1e-3,
                                       err_msg=f"{fam}: schedule {vname} != {ref_name}")

  def test_delta_minimizer_shrinks_complex_sfpu_case(self):
    # Inject a synthetic bug predicate ("contains an exp node") on a deep random AST and verify minimizer shrinks it.
    def has_exp(node: SNode) -> bool:
      if node.op == "exp": return True
      return any(isinstance(a, SNode) and has_exp(a) for a in node.args)

    big = SFPUCase(
      seed=7, dtype_name="f32", faces=4, rows=8, n_inputs=3,
      expr=SNode("add", (SNode("mul", (SNode("in", (0,)), SNode("exp", (SNode("sub", (SNode("in", (1,)), SNode("const", (0.5,)))),)))),
                         SNode("tanh", (SNode("in", (2,)),)))),
      extra_stmts=(("snapshot", SNode("in", (0,))),),
      thread=2, use_scalar=True, use_loop=3, pack_relu=True,
    )
    shrunk = shrink_sfpu_case(big, lambda c: has_exp(c.expr))
    self.assertEqual(shrunk.use_loop, 1)
    self.assertEqual(shrunk.extra_stmts, ())
    self.assertEqual(shrunk.faces, 1)
    self.assertEqual(shrunk.rows, 1)
    self.assertFalse(shrunk.pack_relu)
    self.assertEqual(shrunk.expr.op, "exp")
    self.assertEqual(len(shrunk.expr.args), 1)
    self.assertEqual(shrunk.expr.args[0].op, "in")


if __name__ == "__main__":
  unittest.main()
