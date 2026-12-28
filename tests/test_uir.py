"""Tests for UIR text printing (`print_uir`)."""
import struct
import unittest
from dataclasses import replace

import tinybh as bh
from tinybh import dtypes
from examples.gdn import CORES, SPECS, gdn_step_sfpu
from examples.matmul_peak import convert, matmul_peak
from tests import kernels
from tinybh.compiler import sfpu as sf
from tinybh.compiler.ir import Lanes
from tinybh.compiler.uir import print_uir
from tinybh.runtime.abi import L1_END
from tinybh.runtime.grid import Grid


class TestUIR(unittest.TestCase):
  def check(self, kernel, *args, **kwargs):
    p = kernel.lower(*args, to="trace", **kwargs)
    text = print_uir(p)
    self.assertTrue(text)
    return text

  def test_examples(self):
    self.check(kernels.activate, *kernels.activation_args(7), grid=bh.P100A)
    self.check(kernels.two_products, *kernels.PRODUCTS)
    self.check(kernels.attention, *kernels.attention_args(8))
    self.check(bh.kernel(gdn_step_sfpu, cores=CORES), *SPECS)
    self.check(bh.kernel(convert, dtype=dtypes.bf16), bh.Buffer((150, 16, 16)))
    text = self.check(bh.kernel(matmul_peak, slab=8, slab_last=8), bh.Buffer((10, 2, 24, 64, 16), dtypes.bf16),
                      bh.Buffer((14, 2, 24, 16, 64), dtypes.bf16), grid=bh.P150)
    for s in ("mcast(", "row_pitch=", "add=0 < i", "pitch=", "to=%buf", " carry (", "next ("): self.assertIn(s, text)

  def test_without_origins(self):
    p = kernels.activate.lower(*kernels.activation_args(7), to="trace")
    moved = replace(p, ops=tuple(replace(o, origin="/other/kernel.py:42" if o.id else "generated") for o in p.ops))
    self.assertNotEqual(print_uir(p), print_uir(moved))
    text = print_uir(p, origins=False)
    self.assertEqual(text, print_uir(moved, origins=False))
    self.assertNotIn("source ", text)
    self.assertNotIn("@", text)
    with self.assertRaisesRegex(ValueError, "trace"): print_uir(p.lower("select"))

  def test_matrix_layouts_and_predicates(self):
    @bh.kernel(cores=1)
    def pair(g, x): return x[0].elwadd(x[1].T).pack()
    p = pair.lower(bh.l1((2, 16, 16), dtypes.bf16), to="trace", grid=Grid())
    for s in ("transpose(", "add(", "fidelity=1"): self.assertIn(s, print_uir(replace(p, return_count=None)))

    @bh.kernel(cores=1)
    def layouts(g, x, padded):
      return x[:, 2].pack(layout=bh.ROW_MAJOR, relu=True, depth=2), padded.sum().pack()
    text = self.check(layouts, bh.l1((4, 3, 16, 16), dtypes.bf16), bh.l1(bh.Buffer((1, 8), _face=1, valid=(1, 117))))
    for s in ("row_major", "depth=2", "relu", "pitch=3", "valid=(1, 117)"): self.assertIn(s, text)

    @bh.kernel(cores=2)
    def mutate(g, x):
      n, i0 = g.param("n", 1, 8), g.param("i0", 0, 4)
      buf, v = g.l1((16, 16)), x[g.core.id].read()
      for i in g.loop(n): v.pack(to=buf, add=(i != 0) & ((((i << 2) | i0) ^ (n >> 1)) & 1 == 1))
      x[g.core.id] = buf
    p = mutate.lower(bh.Buffer((2, 16, 16)), grid=Grid(4, 5, 6, 1, 0x555, "custom"), to="trace")
    text = print_uir(replace(p, l1_limit=L1_END - 4096))
    for s in ("l1_limit=", "$n[1, 7]", "$i0[0, 3]", "add=", " << ", " >> ", " ^ ", " | ", " & "): self.assertIn(s, text)

  def test_lanes_and_splat(self):
    @bh.kernel(cores=1)
    def mask(g, x, counts):
      pos = g.param("pos", 0, 16)
      end = bh.splat(counts.scalar(pos).clamp(0, 16) + pos, x.shape)
      return (bh.lane_col() < end + bh.lane_row()).where(x, 0.).pack(), g.eval(bh.splat(-123456)).pack()
    text = self.check(mask, bh.l1((2, 8, 16)), bh.l1((1, 16), dtypes.i32))
    for s in ("splat(clamp(load_l1(%in1, $pos), 0, 16) + $pos)", "sf.lane_row.i32()", "sf.lane_col.i32()", "splat(-123456)"):
      self.assertIn(s, text)

    p = kernels.activate.lower(*kernels.activation_args(8), to="trace")
    op = next(o for o in p.ops if isinstance(o.arg, Lanes) and not isinstance(o.arg.fn, str))
    a, b = sf.LParam(0, name="left"), sf.LParam(1)
    for x in (a * b + a * b, sf.where(a != b, a, b), sf.LConst(struct.unpack(">f", (0x7F800000).to_bytes(4, "big"))[0])):
      self.assertTrue(print_uir(replace(p, ops=tuple(replace(op, arg=Lanes(x, True)) if o is op else o for o in p.ops))))
