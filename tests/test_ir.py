"""Unit tests for the Blackhole Kernel IR: direct UPat compiler, UIR round-tripping, and SPEC=3."""
from __future__ import annotations
import unittest
from tinybh import dtypes
from tinybh.compiler.lregs import SF, arecip
from tinybh.compiler.rv32 import A0, A1, InlineWords, RVOps, RV32Renderer
from tinybh.dtype import AddrSpace, Invalid
from tinybh.helpers import Context
from tinybh.ir.match import PatternMatcher, UPat, _compile_upat, graph_rewrite
from tinybh.ir.ops import AxisType, Ops, UOp
from tinybh.ir.uir import parse_uir, render_uir

class TestDirectUPatCompiler(unittest.TestCase):
  def _check_equiv(self, patterns, nodes):
    pm_c = PatternMatcher(patterns, compiled=True)
    pm_i = PatternMatcher(patterns, compiled=False)
    for u in nodes:
      self.assertEqual(pm_c.rewrite(u), pm_i.rewrite(u), f"mismatch on {u}")

  def test_duplicate_binds_and_commutative_forks(self):
    a, b = UOp.param(0, dtypes.int32, name="a", addrspace=AddrSpace.ALU), UOp.param(1, dtypes.int32, name="b", addrspace=AddrSpace.ALU)
    pats = [
      (UPat.var("x") + UPat.var("x"), lambda x: x * 2),
      (UPat(Ops.ADD, src=[UPat.var("x"), UPat.const(0)]), lambda x: x),
      (UPat(Ops.ADD, src=(UPat.any(UPat(Ops.CAST, src=(UPat.var("y"),)), UPat(Ops.BITCAST, src=(UPat.var("y"),))), UPat.var("z"))), lambda y, z: y + z),
    ]
    self._check_equiv(pats, [
      a + a, a + b, a + UOp.const(0, dtypes.int32), UOp.const(0, dtypes.int32) + a,
      a.cast(dtypes.int32) + b, a.bitcast(dtypes.int32) + b,
    ])

  def test_repeat_with_hoisted_binds_and_nested_any(self):
    buf = UOp.param(0, dtypes.float32, (4,))
    s_same = UOp(Ops.STACK, (buf.index(0), buf.index(1), buf.index(2)))
    buf2 = UOp.param(1, dtypes.float32, (4,))
    s_diff = UOp(Ops.STACK, (buf.index(0), buf2.index(1)))
    p_hoist = UPat(Ops.STACK, src=UPat(Ops.INDEX, src=(UPat.var("src"), UPat(Ops.CONST))))
    self._check_equiv([(p_hoist, lambda src: src)], [s_same, s_diff])

    c0 = UOp.const(1, dtypes.int32)
    c1 = UOp.const(Invalid)
    s_any = UOp(Ops.STACK, (c0, c1))
    s_bad = UOp(Ops.STACK, (c0, UOp.param(2, dtypes.int32, addrspace=AddrSpace.ALU)))
    p_nested = UPat(Ops.STACK, src=UPat.any(UPat(Ops.CAST, src=(UPat(Ops.CONST),)), UPat(Ops.CONST, arg=Invalid)))
    self._check_equiv([(p_nested, lambda: UOp.const(42))], [s_any, s_bad])

  def test_closures_supported(self):
    scale = 7
    a = UOp.param(0, dtypes.int32, name="a", addrspace=AddrSpace.ALU)
    pm = PatternMatcher([(UPat(Ops.NEG, src=(UPat.var("x"),)), lambda x: x * scale)], compiled=True)
    self.assertIs(graph_rewrite(UOp(Ops.NEG, (a,)), pm), a * 7)

class TestUIRRoundTrip(unittest.TestCase):
  def test_high_level_kernel_and_rv32_sfpu_uir_roundtrip(self):
    p0 = UOp.param(0, dtypes.bfloat16, (64,))
    r = UOp.range(64, 0, AxisType.LOOP)
    st = p0.index(r).store(p0.index(r).load() + UOp.const(1.0, dtypes.bfloat16)).end(r)
    sink = UOp.sink(st, UOp.special(1, "cores"))
    txt = render_uir(sink, color=False)
    self.assertIs(parse_uir(txt), sink)

    # Lowered RV32 + InlineWords + SFPU native instructions also round-trip identically
    addi = UOp.ins(RVOps.ADDI, (A0, UOp.const(16, dtypes.int32)), dtypes.uint32, A1)
    inl = UOp.ins(InlineWords((0x00000013, 0x00008067)), (), dtypes.void)
    sf = arecip(UOp.param(0, dtypes.float32, addrspace=AddrSpace.ALU))
    prog = UOp(Ops.LINEAR, (addi, inl, sf))
    self.assertIs(parse_uir(render_uir(prog, color=False)), prog)

  def test_spec3_core_graph(self):
    with Context(SPEC=3):
      p = UOp.param(0, dtypes.float32, (32,))
      r = UOp.range(32, 0)
      g = UOp.sink(p.index(r).store(p.index(r).load() * UOp.const(2.0, dtypes.float32)).end(r))
      self.assertEqual(g.op, Ops.SINK)

if __name__ == "__main__":
  unittest.main()
