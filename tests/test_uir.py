"""Offline trace round trips, from the DSL down to the complete worker image."""
import struct
import unittest
from dataclasses import fields, is_dataclass, replace

import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import dsl
from examples import train_llama3 as llama
from examples.gdn import gdn_step_sfpu
from examples.matmul_peak import convert, matmul_peak
from infserver.models.inkling import kernels as ink
from infserver.models.qwen3_8_27b import kernels as qwen
from tests import kernels
from tinybh.compiler import sfpu as sf
from tinybh.compiler.ir import Lanes, MemRef, Val
from tinybh.compiler.uir import parse_uir, print_uir
from tinybh.runtime.abi import L1_END
from tinybh.runtime.grid import Grid

def snapshot(p):
  """Val and LaneExpr overload ==. Compare fields and aliasing without building symbolic comparisons."""
  seen = {}
  def visit(x):
    if isinstance(x, (MemRef, Val, sf.LaneExpr)):
      if id(x) in seen: return ("use", seen[id(x)])
      seen[id(x)] = len(seen)
    if isinstance(x, tuple): return tuple(map(visit, x))
    if is_dataclass(x): return type(x), tuple(visit(getattr(x, f.name)) for f in fields(x) if f.name != "owner")
    if type(x) is float: return struct.pack(">d", x)
    return type(x), x
  return visit(p)

class TestUIR(unittest.TestCase):
  def roundtrip(self, p, *, emit=True):
    text = print_uir(p)
    q = parse_uir(text)
    self.assertEqual(print_uir(q), text)
    for key in ("name", "grid", "cores", "params", "updates", "return_count", "l1_limit"):
      self.assertEqual(getattr(q, key), getattr(p, key))
    self.assertEqual(snapshot(q.outputs), snapshot(p.outputs))
    self.assertEqual(snapshot(q), snapshot(p))
    if emit: self.assertEqual(q.lower().binary, p.lower().binary)
    return text

  def check(self, kernel, *args, **kwargs):
    with self.subTest(kernel=kernel.__name__):
      return self.roundtrip(kernel.lower(*args, to="trace", **kwargs))

  def test_examples(self):
    self.check(kernels.activate, n=7, grid=bh.P100A)
    self.check(kernels.two_products)
    self.check(kernels.attention, n=8)
    self.check(gdn_step_sfpu)
    self.check(convert, bh.Buffer((150, 16, 16), dtypes.f32), dtype=dtypes.bf16)
    text = self.check(matmul_peak, bh.Buffer((10, 2, 24, 64, 16), dtypes.bf16), bh.Buffer((14, 2, 24, 16, 64), dtypes.bf16),
                      slab=8, slab_last=8, grid=bh.P150)
    for s in ("mcast(", "row_pitch=", "add=0 < i", "pitch=", "to=%buf", " carry (", "next ("): self.assertIn(s, text)

  def test_without_origins(self):
    p = kernels.activate.lower(n=7, to="trace")
    moved = replace(p, ops=tuple(replace(o, origin="/other/kernel.py:42" if o.id else "generated") for o in p.ops))
    self.assertNotEqual(print_uir(p), print_uir(moved))
    text = print_uir(p, origins=False)
    self.assertEqual(text, print_uir(moved, origins=False))
    self.assertNotIn("source ", text)
    self.assertNotIn("@", text)
    restored = parse_uir(text)
    self.assertEqual(print_uir(restored), text)
    self.assertEqual(restored.lower().binary, p.lower().binary)

  def test_llama3_tiny(self):
    c = llama.LLAMA3_TINY
    gemm = llama.make_gemm_4x4(2, out_dtype=dtypes.bf16, has_residual=False, add_out=False, T_b=False, tilized_out=False, transposed_faces=False)
    self.check(gemm, bh.Buffer((2, 4, c.dt, 16, 16), dtypes.bf16), bh.Buffer((c.db, c.dt, 4, 16, 16), dtypes.bf16),
               mb=2, nb=c.db, kt=c.dt, rm=1, rn=1, slab=4, folded=0, gc=1, gr=2, phases=3)
    self.check(llama.make_rmsnorm_fwd(8, save_transpose=True), mt=8, groups=c.db, eps=c.rms_norm_eps)
    self.check(llama.make_attn_fwd(8), bs=2, st=4, hq=c.num_attention_heads, hkv=c.num_key_value_heads, hdt=c.hdt)
    self.check(llama.make_swiglu_bwd(8), mt=8, g=c.fb)
    self.check(llama.make_embed_bwd_sparse(c.db), mt=8, db=c.db, vt=c.vt)
    self.check(llama.make_ce_stats_part(8), bh.Buffer((4, c.vt, 16, 16), dtypes.bf16), v_splits=2, count=c.vt // 2)
    self.check(llama.make_adamw(4, is_matrix=True), count=4, sub=4, blk=4, b1=0.9, b2=0.95, eps=1e-8)

  def test_qwen(self):
    self.check(qwen.make_embed_token())
    self.check(qwen.make_centered_rmsnorm())
    weights = bh.Buffer((qwen.D_BLK, qwen.DT, 4, 16, 16), dtypes.bfp8)
    self.check(qwen.make_gemv(), W=weights, k_blk=qwen.D_BLK)
    self.assertIn("exchange(", self.check(qwen.make_gemv_res(tp=2), W=weights, k_blk=qwen.D_BLK))
    self.check(qwen.make_qk_centered_partial_rope(), max_ctx=1024)
    self.check(qwen.make_kv_cache_append(), max_blk=64)
    self.check(qwen.make_gqa_gated_attend(), max_blk=64)
    self.check(qwen.make_gdn_state_decode())

  def test_inkling(self):
    q = ink.qkv_layout()
    self.assertIn("load_l1(", self.check(ink.embed, ctx=128, vocab=2048))
    self.check(ink.qkv_project, W=bh.Buffer((q.blocks[1], ink.N_CHUNKS, 4, 2, 16, 16), dtypes.bfp8),
               n_s=3, s_rows=3, y_n=q.buf_blocks, x_map=q.inputs)
    self.check(ink.kv_append_kernel(q.hkv), hkv=q.hkv, blocks=64, t8=q.t8, full=True, k_t8=q.k_t8, dyn_row=q.dyn_row)
    self.check(ink.kv_attend_kernel(q.hq, 4), hq=q.hq, hkv=q.hkv, blocks=64, ctx=64, rel_blk=66, t8=q.t8, global_attn=True)
    for n in (1, 3):
      text = self.check(ink.controller(n), qn=n, jobs=36*n, first=0, n_s=3)
      for s in ("send(", "gather(", "yield (", "else\n", "next ("): self.assertIn(s, text)

  def test_matrix_add_and_transpose(self):
    @dsl.kernel(cores=1)
    def pair(x: bh.l1((2, 16, 16), dtypes.bf16)):
      return bh.elwadd(x[0].unpack_b(), x[1].unpack_a(T=True)).pack()
    p = pair.lower(to="trace", grid=Grid())
    text = self.roundtrip(replace(p, return_count=None, name='matrix "sum"'))
    for s in ("transpose(", "add(", "fidelity=1"): self.assertIn(s, text)

  def test_layouts(self):
    @dsl.kernel(cores=1)
    def layouts(x: bh.l1((4, 3, 16, 16), dtypes.bf16), padded):
      a = x[:, 2].unpack_dst().pack(layout=bh.ROW_MAJOR, relu=True, depth=2)
      b = padded.unpack_dst().sum().pack()
      return a, b
    text = self.check(layouts, padded=bh.l1(bh.Buffer((1, 8), _face=1, valid=(1, 117))))
    for s in ("row_major", "depth=2", "relu", "pitch=3", "valid=(1, 117)"): self.assertIn(s, text)

  def test_specialization_and_predicates(self):
    @dsl.kernel(cores=2)
    def mutate(x: bh.dram((2, 16, 16)), n: dtypes.i32[1:8], i0: dtypes.i32[0:4]):
      buf = bh.l1.empty((16, 16))
      v = x[bh.core.id].read().unpack_dst()
      for i in bh.loop(n):
        pred = (((i << 2) | i0) ^ (n >> 1)) & 1
        v.pack(to=buf, add=(i != 0) & (pred == 1))
      x[bh.core.id] = buf
    grid = Grid(4, 5, 6, 1, 0x555, 'custom "grid"')
    p = mutate.lower(grid=grid, to="trace")
    self.assertEqual((p.return_count, p.updates), (0, ((0, 0),)))
    text = self.roundtrip(replace(p, l1_limit=L1_END - 4096))
    for s in ("l1_limit=", "$n[1, 7]", "$i0[0, 3]", "add=", " << ", " >> ", " ^ ", " | ", " & "): self.assertIn(s, text)

  def test_pinned_lane_dag(self):
    @dsl.kernel(cores=1)
    def transform(x: bh.l1((16, 16))):
      v = x.unpack_dst()
      lut = bh.sfpu.lut6(v, (1.0,) * 6, (0.0,) * 6).eval()
      z = (lut * -0.0 + 1.234567891234567).eval()
      b = z.bitcast(dtypes.i32) ^ 0x1234
      return bh.where(bh.lane() < 8, b.bitcast(dtypes.f32), z.trunc()).pack()

    text = self.check(transform)
    for s in (" eval", "sf.lut", "sf.lane", "where.", "bitcast.", "-0.0", "1.234567891234567"): self.assertIn(s, text)

  def test_face_coordinates_and_splat(self):
    @dsl.kernel(cores=1)
    def mask(x: bh.l1((2, 8, 16)), counts: bh.l1((1, 16), dtypes.i32), pos: dtypes.i32[0:16]):
      end = bh.splat(counts.scalar(pos, clamp=(0, 16)) + pos, x.shape)
      return bh.where(bh.lane_col() < end + bh.lane_row(), x.unpack_dst(), 0.).pack(), bh.splat(-123456).pack()
    text = self.check(mask)
    for s in ("splat(clamp(load_l1(%in1, $pos), 0, 16) + $pos)", "sf.lane_row.i32()", "sf.lane_col.i32()", "splat(-123456)"):
      self.assertIn(s, text)

  def test_shared_views_and_lane_values(self):
    @dsl.kernel(cores=1)
    def shared(x: bh.l1((4, 16, 16))):
      v = x.unpack_dst()
      a = v[0]
      i = (bh.lane() & 7).cast(dtypes.f32)
      return ((a * i) + (a - i)).pack()
    self.assertIn(" as %s", self.check(shared))

  def test_lane_nodes(self):
    # Some legal trace expressions exceed the physical register budget or have no instruction selection.
    p = kernels.activate.lower(n=8, to="trace")
    op = next(o for o in p.ops if isinstance(o.arg, Lanes) and not isinstance(o.arg.fn, str))
    a, b = sf.LParam(0, name='left "arg"'), sf.LParam(1)
    i = sf.lane()
    product = a * b
    exprs = [product + product, sf.where(a != b, a, b), sf.maximum(a, b), sf.minimum(a, b), a.stoch_round(dtypes.bf16),
             -a, ~i, i << 2, i >> 3, (i & 3) | (i ^ 4), (i == 0) | (i < 3), i.cast(dtypes.f32), i.bitcast(dtypes.f32),
             a - (b - a), a / b, sf.exexp(a), sf.exman(a), sf.setexp(b, 4), sf.ror8(a), sf.lreg(7), abs(b),
             *sf.transpose4(a, b, a, b), sf.LConst(True, bh.dtypes.bool), sf.LConst(0xFFFFFFFF, dtypes.u32)]
    exprs.extend(sf.LUnary(op, a, dtypes.f32) for op in (*sf._UNARY_MATH, "round_bf16", "trunc"))
    exprs.extend(sf.LConst(struct.unpack(">f", bits.to_bytes(4, "big"))[0])
                 for bits in (0, 1, 0x80000000, 0x3F800001, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0xFFC01234))
    for x in exprs:
      with self.subTest(expr=x):
        updated = replace(op, arg=Lanes(x, True))
        self.roundtrip(replace(p, ops=tuple(updated if o is op else o for o in p.ops)), emit=False)

  def test_diagnostics(self):
    p = kernels.activate.lower(n=7, to="trace")
    with self.assertRaisesRegex(ValueError, "trace"): print_uir(p.lower("select"))
    text = print_uir(p)
    for s, bad, reason in (("grid=p150", "grid=oops", "SKU"), ("bf16", "fff", "dtype"), ("read(", "readx(", "operation"),
                           ("read(%in1)", "read(%lost)", "undefined"), ("  next", " next", "indentation"),
                           ("next ()", "next (", "reference"), ("carry ()", "carry )", "expected"), ("read(%in1)", "read()", "arity"),
                           ("core.id", "core.bad", "scalar"), ("  next () -> ()", "  next () -> (%in0)", "arity")):
      with self.subTest(bad=bad):
        self.assertIn(s, text)
        line = text[:text.index(s)].count("\n") + 1
        with self.assertRaisesRegex(ValueError, rf"line {line}, column \d+: .*{reason}"): parse_uir(text.replace(s, bad, 1))
    with self.assertRaisesRegex(ValueError, "line 1, column 1"): parse_uir("")
    with self.assertRaisesRegex(ValueError, "expected 'next'"): parse_uir(text[:text.index("  next")])
