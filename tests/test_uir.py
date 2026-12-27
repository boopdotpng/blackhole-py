"""Offline trace round trips, from graph builders down to the complete worker image."""
import struct
import unittest
from dataclasses import fields, is_dataclass, replace

import tinybh as bh
from tinybh import dtypes
from examples import train_llama3 as llama
from examples.gdn import CORES, SPECS, gdn_step_sfpu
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
    # Allocation diagnostics are intentionally absent from the portable IR.
    self.assertEqual(snapshot(q), snapshot(replace(p, lowering_notes=())))
    if emit: self.assertEqual(q.lower().binary, p.lower().binary)
    return text

  def check(self, kernel, *args, **kwargs):
    with self.subTest(kernel=kernel.__name__):
      return self.roundtrip(kernel.lower(*args, to="trace", **kwargs))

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
    restored = parse_uir(text)
    self.assertEqual(print_uir(restored), text)
    self.assertEqual(restored.lower().binary, p.lower().binary)

  def test_llama3_tiny(self):
    c = llama.LLAMA3_TINY
    def bf(*shape): return bh.Buffer((*shape, 16, 16), dtypes.bf16)
    gemm = bh.kernel(llama.gemm_4x4, cores=2, mb=2, nb=c.db, kt=c.dt, rm=1, rn=1, slab=4, folded=0, gc=1, gr=2, phases=3)
    self.check(gemm, bf(2, 4, c.dt), bf(c.db, c.dt, 4))
    self.check(bh.kernel(llama.rmsnorm_fwd, cores=8, save_transpose=True, eps=c.rms_norm_eps),
               bh.Buffer((8, c.db, 4, 16, 16)), bh.Buffer((c.db, 4, 1, 16)))
    hq, hkv = c.num_attention_heads, c.num_key_value_heads
    self.check(bh.kernel(llama.attn_fwd, cores=8), *(bf(2, 4, h, c.hdt) for h in (hq, hkv, hkv)))
    self.check(bh.kernel(llama.swiglu_bwd, cores=8), bh.Buffer((8, c.fb, 4, 16, 16)), bf(8, c.fb, 4), bf(8, c.fb, 4))
    self.check(bh.kernel(llama.embed_bwd_sparse, cores=c.db), bh.Buffer((8, c.db, 4, 16, 1, 16)), bh.Buffer((8, 1, 16), dtypes.i32),
               bh.Buffer((c.db, c.vt, 4, 16, 1, 16)))
    self.check(bh.kernel(llama.ce_stats_part, cores=8, v_splits=2), bf(4, c.vt), bh.Buffer((4, 16, 16), dtypes.i32))
    state = bh.Buffer((4, 4, 4, 16, 16))
    self.check(bh.kernel(llama.adamw, cores=4, b1=0.9, b2=0.95, eps=1e-8), *[state] * 4, bh.Buffer((1, 1, 16)), bf(4, 4, 4))

  def test_qwen(self):
    def rows(*dims, dtype=dtypes.f32): return bh.Buffer((*dims, 1, 16), dtype)
    embed = rows(qwen.HALF_VOCAB, qwen.D_BLK, 4, dtype=dtypes.bf16)
    h, x = rows(qwen.D_BLK, 4), rows(qwen.D_BLK, 4, dtype=dtypes.bf16)
    self.check(qwen.make_embed_token(), embed, embed, h)
    self.check(qwen.make_centered_rmsnorm(), h, h)
    weights = bh.Buffer((qwen.D_BLK, qwen.DT, 4, 16, 16), dtypes.bfp8)
    self.check(qwen.make_gemv(), x, weights)
    self.assertIn("exchange(", self.check(qwen.make_gemv_res(tp=2), x, weights, h))
    heads, chunks = qwen.H_Q + qwen.H_KV, qwen.HD_T // 4
    qkvg, norm, rope = rows(2 * heads * chunks, 4), rows(qwen.HD_T), rows(1024, qwen.ROPE_HALF_T)
    qk = rows(heads, chunks, 4, dtype=dtypes.bf16)
    cache = bh.Buffer((64, qwen.H_KV, chunks, 4, 16, 16), dtypes.bf16)
    self.check(qwen.make_qk_centered_partial_rope(), qkvg, norm, norm, rope, rope)
    self.check(qwen.make_kv_cache_append(), cache, cache, qk, qkvg)
    self.check(qwen.make_gqa_gated_attend(), qk, qkvg, cache, cache)
    state = bh.Buffer((qwen.VH, qwen.VD_T, qwen.KD_T, 16, 16))
    gdn = state, rows(qwen.CONV_BLK, 4), rows(2, 4), rows(4), rows(4)
    self.check(qwen.make_gdn_state_decode(), *gdn)
    self.check(qwen.make_gdn_state_decode(), *gdn, rows(qwen.CONV_BLK + qwen.VH * qwen.VD_T // 4, 4), rows(qwen.VD_T))

  def test_inkling(self):
    from infserver.models.inkling.model import Inkling2Mini
    m = Inkling2Mini(max_ctx=1024, layers=[5, 6], offline=True, bfp8_dense=True)
    q, s, layer, cache = m.ql, m.s, m.layers[5], m.cache(5, 0)
    self.assertIn("load_l1(", self.check(ink.embed, m.embed, s.tokens, m.embed_norm, s.streams))
    self.check(ink.qkv_project.specialize(n_s=3, x_map=q.inputs), s.streams, layer.qkv_norms, layer.qkv, s.qkv, layer.attn_query)
    qkv = s.qkv.view(-1, 2, 4, 1, 16)
    self.check(ink.kv_append_kernel(q.hkv).specialize(full=True, k_t8=q.k_t8, dyn_row=q.dyn_row),
               qkv, cache.kv_ring, layer.kv_conv, cache.kv.view(q.hkv, -1, 2, 8, 16, 1, 16))
    self.check(ink.kv_attend_kernel(q.hq, 4).specialize(global_attn=True),
               qkv, layer.q_scale, layer.r_scale, layer.rel, m.tau, cache.kv, s.attn)
    loop = m.layers[6]
    for n, down, fg in ((1, loop.mlp_down, loop.mlp_fg), (3, loop.akv_down, loop.akv_fg)):
      text = self.check(ink.controller(n).specialize(first=0, n_s=3), s.streams, loop.attn_query, s.messages, down, fg, s.gated)
      for sym in ("send(", "gather(", "else\n", "next ("): self.assertIn(sym, text)

  def test_matrix_add_and_transpose(self):
    @bh.kernel(cores=1)
    def pair(g, x):
      return x[0].elwadd(x[1].T).pack()
    p = pair.lower(bh.l1((2, 16, 16), dtypes.bf16), to="trace", grid=Grid())
    text = self.roundtrip(replace(p, return_count=None, name='matrix "sum"'))
    for s in ("transpose(", "add(", "fidelity=1"): self.assertIn(s, text)

  def test_layouts(self):
    @bh.kernel(cores=1)
    def layouts(g, x, padded):
      a = x[:, 2].pack(layout=bh.ROW_MAJOR, relu=True, depth=2)
      b = padded.sum().pack()
      return a, b
    text = self.check(layouts, bh.l1((4, 3, 16, 16), dtypes.bf16), bh.l1(bh.Buffer((1, 8), _face=1, valid=(1, 117))))
    for s in ("row_major", "depth=2", "relu", "pitch=3", "valid=(1, 117)"): self.assertIn(s, text)

  def test_specialization_and_predicates(self):
    @bh.kernel(cores=2)
    def mutate(g, x):
      n = g.param("n", 1, 8)
      i0 = g.param("i0", 0, 4)
      buf = g.l1((16, 16))
      v = x[g.core.id].read()
      for i in g.loop(n):
        pred = (((i << 2) | i0) ^ (n >> 1)) & 1
        v.pack(to=buf, add=(i != 0) & (pred == 1))
      x[g.core.id] = buf
    grid = Grid(4, 5, 6, 1, 0x555, 'custom "grid"')
    p = mutate.lower(bh.Buffer((2, 16, 16)), grid=grid, to="trace")
    self.assertEqual((p.return_count, p.updates), (0, ((0, 0),)))
    text = self.roundtrip(replace(p, l1_limit=L1_END - 4096))
    for s in ("l1_limit=", "$n[1, 7]", "$i0[0, 3]", "add=", " << ", " >> ", " ^ ", " | ", " & "): self.assertIn(s, text)

  def test_pinned_lane_dag(self):
    @bh.kernel(cores=1)
    def transform(g, x):
      v = x
      lut = bh.sfpu.lut6(v, (1.0,) * 6, (0.0,) * 6).eval()
      z = (lut * -0.0 + 1.234567891234567).eval()
      b = z.bitcast(dtypes.i32) ^ 0x1234
      return (bh.lane() < 8).where(b.bitcast(dtypes.f32), z.trunc()).pack()

    text = self.check(transform, bh.l1((16, 16)))
    for s in (" eval", "sf.lut", "sf.lane", "where.", "bitcast.", "-0.0", "f32(1.2345679)"): self.assertIn(s, text)

  def test_face_coordinates_and_splat(self):
    @bh.kernel(cores=1)
    def mask(g, x, counts):
      pos = g.param("pos", 0, 16)
      end = bh.splat(counts.scalar(pos).clamp(0, 16) + pos, x.shape)
      return (bh.lane_col() < end + bh.lane_row()).where(x, 0.).pack(), g.eval(bh.splat(-123456)).pack()
    text = self.check(mask, bh.l1((2, 8, 16)), bh.l1((1, 16), dtypes.i32))
    for s in ("splat(clamp(load_l1(%in1, $pos), 0, 16) + $pos)", "sf.lane_row.i32()", "sf.lane_col.i32()", "splat(-123456)"):
      self.assertIn(s, text)

  def test_shared_views_and_lane_values(self):
    @bh.kernel(cores=1)
    def shared(g, x):
      v = g.eval(x)
      a = v[0]
      i = (bh.lane() & 7).cast(dtypes.f32)
      return ((a * i) + (a - i)).pack()
    self.assertIn(" as %s", self.check(shared, bh.l1((4, 16, 16))))

  def test_lane_nodes(self):
    # Some legal trace expressions exceed the physical register budget or have no instruction selection.
    p = kernels.activate.lower(*kernels.activation_args(8), to="trace")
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
    p = kernels.activate.lower(*kernels.activation_args(7), to="trace")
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
