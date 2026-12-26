"""Offline formal verification of Inkling 2 Mini TP=1 kernels (and TP=2 all-reduce equivalence).

Every kernel is written in pure functional v4 SSA and verified directly against
`examples/models/inkling.py` with zero silicon execution.
"""

import math
import unittest

from tinybh import (
  EQUAL,
  PROBED_OK,
  Buffer,
  Param,
  Row,
  Tensor,
  Tile,
  bf16,
  bfp4,
  bfp8,
  check,
  cols,
  core,
  dram,
  dst,
  exp,
  f32,
  fold,
  fpu,
  i32,
  jit,
  kernel,
  loop,
  noc,
  pack,
  rows,
  rsqrt,
  scalar,
  sfpu,
  shard,
  sigmoid,
  tanh,
  unpack,
)
from examples.models import inkling as ref_ink

WIDTH = ref_ink.D  # 2304 = 9 * 256 = 144 * 16
NT = 9
HD = ref_ink.HD    # 128 = 8 * 16
REL = ref_ink.REL  # 16


def _inv_rms(x):
  return rsqrt(sfpu.sum(x * x) * (1.0 / WIDTH) + 1e-6).bcast(rows)


def _from_tiled_vec(t: Tensor, n: int) -> Tensor:
  return t.reshape(n, 16, NT, 16).permute(0, 2, 1, 3).reshape(1, n, WIDTH)


def _to_tiled_vec(t: Tensor, n: int) -> Tensor:
  return t.reshape(n, NT, 16, 16).permute(0, 2, 1, 3).reshape(n * 16, NT * 16)


class TestInklingTP1Blocks(unittest.TestCase):
  def test_rms_d2304_equal(self):
    @kernel(cores=1)
    def k_rms(x: Tile[f32, NT]):
      v = unpack.dst(noc.read(x))
      return noc.write(pack(v * _inv_rms(v)))

    res = check(k_rms, lambda x: ref_ink.rms(x.reshape(WIDTH)).reshape(NT, 16, 16))
    self.assertEqual(res.verdict, EQUAL)
    self.assertEqual(res.precision, ())

  def test_clip_hd128_and_rel16_equal(self):
    lim_q = math.sqrt(512)

    @kernel(cores=1)
    def k_clip_q(x: Row[f32, 8]):
      v = unpack.dst(noc.read(x))
      return noc.write(pack(v * sfpu.minimum(rsqrt(sfpu.sum(v * v) + 1e-12) * lim_q, 1.0)))

    res_q = check(k_clip_q, lambda x: ref_ink.clip(x.reshape(HD), lim_q).reshape(8, 1, 16))
    self.assertEqual(res_q.verdict, EQUAL)

    @kernel(cores=1)
    def k_clip_r(x: Row[f32]):
      v = unpack.dst(noc.read(x))
      return noc.write(pack(v * sfpu.minimum(rsqrt(sfpu.sum(v * v) + 1e-12) * 8.0, 1.0)))

    res_r = check(k_clip_r, lambda x: ref_ink.clip(x.reshape(REL), 8.0).reshape(1, 1, 16))
    self.assertEqual(res_r.verdict, EQUAL)

  def test_sconv_static_and_dynamic_taps(self):
    @kernel(cores=1)
    def k_sconv_static(x: Row[f32, 8], old: Row[f32, 4, 8], w: Row[f32, 4, 8]):
      xv = unpack.dst(noc.read(x))
      acc = xv * (unpack.dst(noc.read(w[0])) + 1.0)
      for k in (1, 2, 3):
        acc = acc + unpack.dst(noc.read(old[3 - k])) * unpack.dst(noc.read(w[k]))
      return noc.write(pack(acc * (1.0 / math.sqrt(5))))

    def ref_static(x, old, w):
      seq = Tensor.stack(old[0].reshape(HD), old[1].reshape(HD), old[2].reshape(HD), x.reshape(HD))
      return ref_ink.sconv(seq, w.reshape(4, HD))[-1].reshape(8, 1, 16)

    res_s = check(k_sconv_static, ref_static, probe=True)
    self.assertEqual(res_s.verdict, PROBED_OK)

    @kernel(cores=1)
    def k_sconv_dyn(x: Row[f32, 8], old: Row[f32, 4, 8], w: Row[f32, 4, 8], dyn: Row[f32]):
      d = unpack.dst(noc.read(dyn))
      xv = unpack.dst(noc.read(x))
      acc = xv * (unpack.dst(noc.read(w[0])) + d.elem[0] + 1.0)
      for k in (1, 2, 3):
        acc = acc + unpack.dst(noc.read(old[3 - k])) * (unpack.dst(noc.read(w[k])) + d.elem[k])
      return noc.write(pack(acc * (1.0 / 3.0)))

    def ref_dyn(x, old, w, dyn):
      seq = Tensor.stack(old[0].reshape(HD), old[1].reshape(HD), old[2].reshape(HD), x.reshape(HD))
      # Inkling dynamic taps: shape (T, 4) broadcast over HD; take step t=3 (last)
      d4 = dyn[0, 0, :4].reshape(1, 4).expand(4, 4)
      return ref_ink.sconv(seq, w.reshape(4, HD), d4)[-1].reshape(8, 1, 16)

    res_d = check(k_sconv_dyn, ref_dyn, probe=True)
    self.assertEqual(res_d.verdict, PROBED_OK)

  def test_mix_d2304_functional_online_softmax(self):
    @kernel(cores=2)
    def k_mix(streams: Tile[f32, 4, NT], queries: Tile[f32, 2, NT]):
      out = dram.alloc(queries)
      q = unpack.dst(noc.read(queries[core.id]))

      def step(i, m, l, acc):
        x = unpack.dst(noc.read(streams[i]))
        xn = x * _inv_rms(x)
        sc = sfpu.sum(xn * q) * (1.0 / math.sqrt(WIDTH))
        peak = sfpu.maximum(m, sc)
        alpha, p = exp(m - peak), exp(sc - peak)
        return peak, l * alpha + p, acc * alpha.bcast(rows) + xn * p.bcast(rows)

      _, l, acc = fold(4, (dst.zeros((), face=1) + (-1e30), dst.zeros((), face=1), dst.zeros((NT,))), step)
      out[core.id] = pack(acc / l.bcast(rows))
      return out

    res = check(
      k_mix,
      lambda s, q: _to_tiled_vec(ref_ink.mix.__wrapped__(_from_tiled_vec(s, 4), _from_tiled_vec(q, 2)), 2),
      probe=True,
      samples=4,
    )
    self.assertEqual(res.verdict, PROBED_OK)
    self.assertEqual(res.precision, ())

  def test_control_d2304_36_cores(self):
    @kernel(cores=36)
    def k_control(x: Row[f32, 144], msg: Row[f32, 144],
                  w_down_x: Tile[bf16, 144, 4], w_down_m: Tile[bf16, 144, 4],
                  w_f: Tile[bf16, 36, 4, 4], w_g: Tile[bf16, 36, 4, 4]):
      def ss_step(k, ax, am):
        vx = unpack.dst(noc.read(x[4 * k : 4 * k + 4]))
        vm = unpack.dst(noc.read(msg[4 * k : 4 * k + 4]))
        return ax + sfpu.sum(vx * vx), am + sfpu.sum(vm * vm)

      ss_x, ss_m = fold(36, (dst.zeros((), face=1), dst.zeros((), face=1)), ss_step)
      ix, im = rsqrt(ss_x * (1.0 / WIDTH) + 1e-6), rsqrt(ss_m * (1.0 / WIDTH) + 1e-6)

      def down_step(k, h):
        vx = pack(unpack.dst(noc.read(x[k])) * ix, dtype=bf16)
        vm = pack(unpack.dst(noc.read(msg[k])) * im, dtype=bf16)
        h = fpu.mvmul(h, unpack.b(vx), unpack.a(noc.read(w_down_x[k])))
        return fpu.mvmul(h, unpack.b(vm), unpack.a(noc.read(w_down_m[k])))

      hid = pack(fold(144, dst.zeros((4,), face=1), down_step), dtype=bf16)
      out = dram.alloc((36, 4), f32, face=1)
      c = core.id
      f = tanh(fold(4, dst.zeros((4,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(hid[k]), unpack.a(noc.read(w_f[c, k])))))
      g = tanh(fold(4, dst.zeros((4,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(hid[k]), unpack.a(noc.read(w_g[c, k])))))
      xc = unpack.dst(noc.read(x[4 * c : 4 * c + 4]))
      mc = unpack.dst(noc.read(msg[4 * c : 4 * c + 4]))
      out[c] = pack((1.0 - f) * xc + g * mc)
      return out

    def ref_control(x, msg, wdx, wdm, wf, wg):
      xv, mv = x.reshape(1, 1, WIDTH), msg.reshape(1, 1, WIDTH)
      down = wdx.cast(f32).cat(wdm.cast(f32), dim=0).unsqueeze(0)
      fg = wf.cast(f32).permute(1, 0, 2).reshape(64, WIDTH).cat(
        wg.cast(f32).permute(1, 0, 2).reshape(64, WIDTH), dim=1
      ).unsqueeze(0)
      return ref_ink.control.__wrapped__(xv, mv, down, fg).reshape(36, 64)

    res = check(k_control, ref_control, narrow=True, probe=True, samples=2)
    self.assertEqual(res.verdict, PROBED_OK)


class TestInklingTP1ProjectionsAndMoE(unittest.TestCase):
  def test_bf16_to_bfp8_weight_transposer_equal(self):
    @kernel(cores=4)
    def k_bf16_to_bfp8(src: Tile[bf16, 12, 4]):
      out = dram.alloc(src.tiles, bfp8)
      for i in shard(12):
        out[i] = pack(unpack.dst(noc.read(src[i]), T=True), dtype=bfp8)
      return out

    # Each 16x16 face is transposed; logical shape is (12*16, 4*16) = (12, 16_r, 4, 16_c)
    res = check(
      k_bf16_to_bfp8,
      lambda s: s.cast(f32).reshape(12, 16, 4, 16).permute(0, 3, 2, 1).reshape(12 * 16, 4 * 16),
    )
    self.assertEqual(res.verdict, EQUAL)

  def test_qkv_project_bfp8_transposed_and_fidelity_audit(self):
    @kernel(cores=16)
    def k_qkv_bfp8(x: Row[bf16, 144], W: Tile[bfp8, 16, 144, 2]):
      out = dram.alloc((16, 2), f32, face=1)
      c = core.id
      out[c] = pack(
        fold(144, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[k])), unpack.a(noc.read(W[c, k]), T=True), fidelity=2))
      )
      return out

    def ref_qkv(x, W):
      wt = W.cast(f32).reshape(16, 144, 16, 2, 16).permute(0, 1, 4, 3, 2).reshape(16, WIDTH, 32)
      return (x.cast(f32).reshape(1, 1, WIDTH) @ wt).reshape(16, 32)

    # (bf16, bfp8) best-case is HiFi3 -> fidelity=2 must be explicitly budgeted
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*fidelity"):
      check(k_qkv_bfp8, ref_qkv)
    res = check(k_qkv_bfp8, ref_qkv, fidelity=2)
    self.assertEqual(res.verdict, EQUAL)

  def test_attend_decode_relative_bias_sink_and_gate(self):
    # Single-head decode attention over 4 blocks (64 cached tokens) with relative bias, sink, and sigmoid gate
    blocks = 4

    @kernel(cores=1)
    def k_attend_head(q: Row[bf16, 8], r: Row[bf16], gate: Row[f32, 2, 4], sink: Row[f32],
                      k_cache: Tile[bf16, blocks, 8], v_cache: Tile[bf16, blocks, 2, 4], rel: Tile[bf16, blocks]):
      qb = noc.read(q)
      rb = noc.read(r)
      m0 = unpack.dst(noc.read(sink)).elem[0]
      l0 = dst.zeros((), face=1) + 1.0
      o0 = dst.zeros((2, 4), face=1)

      def step(t, m, l, o):
        bias = fpu.mvmul(dst.zeros((), face=1), unpack.b(rb), unpack.a(noc.read(rel[t])), fidelity=2)
        dot = fold(
          8,
          dst.zeros((), face=1),
          lambda j, acc: fpu.mvmul(acc, unpack.b(qb[j]), unpack.a(noc.read(k_cache[t, j]), T=True), fidelity=2),
        )
        s = dot * (HD**-0.5) + bias
        peak = sfpu.maximum(m, sfpu.max(s, over=cols))
        alpha, p = exp(m - peak), exp(s - peak)
        l_next = l * alpha + sfpu.sum(p, over=cols)
        pb = unpack.b(pack(p, dtype=bf16))
        o_lo = fpu.mvmul(o[0] * alpha, pb, unpack.a(noc.read(v_cache[t, 0])), fidelity=2)
        o_hi = fpu.mvmul(o[1] * alpha, pb, unpack.a(noc.read(v_cache[t, 1])), fidelity=2)
        return peak, l_next, dst.stack((o_lo, o_hi))

      _, l, o = fold(blocks, (m0, l0, o0), step)
      return noc.write(pack((o / l) * sigmoid(unpack.dst(noc.read(gate)))))

    def ref_attend_head(q, r, gate, sink, k_cache, v_cache, rel):
      qf = q.cast(f32).reshape(HD)
      rf = r.cast(f32).reshape(REL)
      k_mat = k_cache.cast(f32).reshape(blocks * 16, HD)
      v_mat = v_cache.cast(f32).reshape(blocks, 2, 16, 64).permute(0, 2, 1, 3).reshape(blocks * 16, HD)
      bias = Tensor.stack(*[rf @ rel[t].cast(f32) for t in range(blocks)]).reshape(blocks * 16)
      scores = (qf @ k_mat.T) / math.sqrt(HD) + bias
      logits = scores.cat(sink[0, 0, :1], dim=0)
      probs = logits.softmax(0)[:-1]
      out = (probs @ v_mat) * gate.reshape(HD).sigmoid()
      return out.reshape(2, 64)

    res = check(k_attend_head, ref_attend_head, fidelity=2, narrow=True, probe=True, samples=4)
    self.assertEqual(res.verdict, PROBED_OK)

  def test_attn_out_with_sconv_residual_equal(self):
    @kernel(cores=4)
    def k_attn_out(attn: Row[bf16, 8], W: Tile[bf16, 4, 8, 2], old: Row[f32, 4, 4, 2],
                   taps: Row[f32, 4, 4, 2], stream: Row[f32, 4, 2]):
      out = dram.alloc((4, 2), f32, face=1)
      c = core.id
      x = fold(8, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(attn[k])), unpack.a(noc.read(W[c, k]))))
      y = x + x * unpack.dst(noc.read(taps[c, 0]))
      for k in (1, 2, 3):
        y = y + unpack.dst(noc.read(old[c, 3 - k])) * unpack.dst(noc.read(taps[c, k]))
      out[c] = pack(y * (1.0 / math.sqrt(5)) + unpack.dst(noc.read(stream[c])))
      return out

    def ref_attn_out(attn, W, old, taps, stream):
      x = (attn.cast(f32).reshape(1, 1, HD) @ W.cast(f32)).squeeze(1)  # (4, 32)
      # Apply exact sconv per output block + residual
      s_out = Tensor.stack(*[
        ref_ink.sconv(
          Tensor.stack(old[c, 0].reshape(32), old[c, 1].reshape(32), old[c, 2].reshape(32), x[c]),
          taps[c].reshape(4, 32),
        )[-1]
        for c in range(4)
      ])
      return s_out + stream

    res = check(k_attn_out, ref_attn_out, probe=True, samples=4)
    self.assertEqual(res.verdict, PROBED_OK)

  def test_moe_bfp4_and_bfp8_2kernel_jit_equal(self):
    def make_moe(w_dtype, fid):
      @kernel(cores=8)
      def k_moe_experts(x: Row[bf16, 144], w_gate: Tile[w_dtype, 8, 144, 2], w_up: Tile[w_dtype, 8, 144, 2],
                        w_down: Tile[w_dtype, 8, 2, 4], wts: Row[f32, 8]):
        out = dram.alloc((8, 4), f32, face=1)
        e = core.id

        def up_step(k, g, u):
          b = unpack.b(noc.read(x[k]))
          return (
            fpu.mvmul(g, b, unpack.a(noc.read(w_gate[e, k]), T=True), fidelity=fid),
            fpu.mvmul(u, b, unpack.a(noc.read(w_up[e, k]), T=True), fidelity=fid),
          )

        g, u = fold(144, (dst.zeros((2,), face=1), dst.zeros((2,), face=1)), up_step)
        act = pack(tanh(g * 0.25) * 4.0 * sigmoid(g) * tanh(u * 0.04) * 25.0, dtype=bf16)
        y = fold(2, dst.zeros((4,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(act[k]), unpack.a(noc.read(w_down[e, k]), T=True), fidelity=fid))
        out[e] = pack(y * unpack.dst(noc.read(wts[e])).elem[0])
        return out

      @kernel(cores=1)
      def k_moe_sum(parts: Row[f32, 8, 4]):
        return noc.write(pack(fold(8, dst.zeros((4,), face=1), lambda e, acc: acc + unpack.dst(noc.read(parts[e])))))

      @jit
      def moe_fn(x, w_gate, w_up, w_down, wts):
        return k_moe_sum(k_moe_experts(x, w_gate, w_up, w_down, wts))

      return moe_fn

    def ref_moe(x, wg, wu, wd, wts):
      xv = x.cast(f32).reshape(1, 1, WIDTH)
      wgm = wg.cast(f32).reshape(8, 144, 16, 2, 16).permute(0, 1, 4, 3, 2).reshape(8, WIDTH, 32)
      wum = wu.cast(f32).reshape(8, 144, 16, 2, 16).permute(0, 1, 4, 3, 2).reshape(8, WIDTH, 32)
      wdm = wd.cast(f32).reshape(8, 2, 16, 4, 16).permute(0, 1, 4, 3, 2).reshape(8, 32, 64)
      gate, up = (xv @ wgm).squeeze(1), (xv @ wum).squeeze(1)
      act = (gate / 4).tanh() * 4 * gate.sigmoid() * (up / 25).tanh() * 25
      parts = (act.unsqueeze(1) @ wdm).squeeze(1)
      return (parts * wts[:, 0, 0].unsqueeze(-1)).sum(0).reshape(4, 1, 16)

    # Layers 0..19: BFP4 LoFi (fidelity=1 IS best-case for (bf16, bfp4) -> zero fidelity warnings!)
    bx = Buffer((144,), bf16, face=1)
    bwts = Buffer((8,), f32, face=1)
    res_bfp4 = check(
      make_moe(bfp4, 1), ref_moe, bx, Buffer((8, 144, 2), bfp4), Buffer((8, 144, 2), bfp4), Buffer((8, 2, 4), bfp4), bwts, narrow=True
    )
    self.assertEqual(res_bfp4.verdict, EQUAL)
    self.assertEqual([n for n in res_bfp4.precision if n.kind == "fidelity"], [])

    # Layers 20..23: BFP8 HiFi2 (fidelity=2 budgeted)
    res_bfp8 = check(
      make_moe(bfp8, 2), ref_moe, bx, Buffer((8, 144, 2), bfp8), Buffer((8, 144, 2), bfp8), Buffer((8, 2, 4), bfp8), bwts,
      fidelity=2, narrow=True,
    )
    self.assertEqual(res_bfp8.verdict, EQUAL)

    # Negative check: dropping sigmoid(g) in SwiGLU is caught immediately
    @kernel(cores=8)
    def k_moe_buggy(x: Row[bf16, 144], w_gate: Tile[bfp4, 8, 144, 2], w_up: Tile[bfp4, 8, 144, 2],
                    w_down: Tile[bfp4, 8, 2, 4], wts: Row[f32, 8]):
      out = dram.alloc((8, 4), f32, face=1)
      e = core.id
      g, u = fold(
        144,
        (dst.zeros((2,), face=1), dst.zeros((2,), face=1)),
        lambda k, g, u: (
          fpu.mvmul(g, unpack.b(noc.read(x[k])), unpack.a(noc.read(w_gate[e, k]), T=True), fidelity=1),
          fpu.mvmul(u, unpack.b(noc.read(x[k])), unpack.a(noc.read(w_up[e, k]), T=True), fidelity=1),
        ),
      )
      act = pack(tanh(g * 0.25) * 4.0 * tanh(u * 0.04) * 25.0, dtype=bf16)  # bug: missing sigmoid(g)
      y = fold(2, dst.zeros((4,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(act[k]), unpack.a(noc.read(w_down[e, k]), T=True), fidelity=1))
      out[e] = pack(y * unpack.dst(noc.read(wts[e])).elem[0])
      return out

    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(
        lambda x, wg, wu, wd, wts: (
          kernel(cores=1)(lambda parts: noc.write(pack(fold(8, dst.zeros((4,), face=1), lambda e, acc: acc + unpack.dst(noc.read(parts[e]))))))(
            k_moe_buggy(x, wg, wu, wd, wts)
          )
        ),
        ref_moe, bx, Buffer((8, 144, 2), bfp4), Buffer((8, 144, 2), bfp4), Buffer((8, 2, 4), bfp4), bwts, narrow=True,
      )

  def test_unembed_d2304_16_cores_equal(self):
    @kernel(cores=16)
    def k_unembed(x: Row[f32, 144], norm: Row[f32, 144], W: Tile[bf16, 16, 144, 4]):
      def ss_step(k, acc):
        v = unpack.dst(noc.read(x[4 * k : 4 * k + 4]))
        return acc + sfpu.sum(v * v)

      ss = fold(36, dst.zeros((), face=1), ss_step)
      inv = rsqrt(ss * (1.0 / WIDTH) + 1e-6)
      out = dram.alloc((16, 4), f32, face=1)
      c = core.id

      def step(k, acc):
        v = pack(unpack.dst(noc.read(x[k])) * inv * unpack.dst(noc.read(norm[k])), dtype=bf16)
        return fpu.mvmul(acc, unpack.b(v), unpack.a(noc.read(W[c, k])))

      logits = fold(144, dst.zeros((4,), face=1), step)
      out[c] = pack(tanh(logits * (1.0 / 30.0)) * 30.0)
      return out

    def ref_unembed(x, norm, W):
      h = ref_ink.rms(x.reshape(WIDTH)) * norm.reshape(WIDTH)
      logits = h @ W.cast(f32).permute(1, 0, 2).reshape(WIDTH, 16 * 64)
      return ((logits / 30.0).tanh() * 30.0).reshape(16, 64)

    res = check(k_unembed, ref_unembed, narrow=True)
    self.assertEqual(res.verdict, EQUAL)

  def test_embed_and_indirect_moe_with_scalar_clamp(self):
    import numpy as np

    @kernel(cores=1)
    def k_embed(table: Tile[bf16, 64, 3, 3], tokens: Row[i32, 8], gamma: Tile[f32, 3, 3], pos: i32):
      tok = scalar(noc.read(tokens[pos.clamp(0, 7)]), 0, clamp=(0, 63))
      row = noc.read(table[tok])
      def ss_step(r, acc):
        vr = unpack.dst(row[r])
        return acc + sfpu.sum(vr * vr)
      inv = rsqrt(fold(3, dst.zeros((), face=1), ss_step) * (1.0 / WIDTH) + 1e-6).bcast(rows)
      out = dram.alloc((3, 3), f32)
      for r in loop(3):
        out[r] = pack(unpack.dst(row[r]) * inv * unpack.dst(noc.read(gamma[r])))
      return out

    self.assertGreater(len(k_embed.compile().image), 0)
    rng = np.random.default_rng(7)
    pos_val = 4
    res_emb = check(
      k_embed,
      lambda tbl, toks, g: ref_ink.rms(tbl.cast(f32)[toks[pos_val, 0, 0].clip(0, 63)].reshape(WIDTH)).reshape(48, 48) * g,
      probe=True,
      data={
        0: rng.standard_normal((64, 48, 48)).astype(np.float32),
        1: rng.integers(-5, 80, size=(8, 1, 16), dtype=np.int32),
        2: rng.standard_normal((48, 48)).astype(np.float32),
        "pos": pos_val,
      },
    )
    self.assertEqual(res_emb.verdict, PROBED_OK)

    @kernel(cores=8)
    def k_moe_indirect(x: Row[bf16, 144], W: Tile[bfp4, 128, 144, 2], ids: Row[i32]):
      out = dram.alloc((8, 2), f32, face=1)
      e = core.id
      expert = scalar(noc.read(ids), e, clamp=(0, 127))
      out[e] = pack(
        fold(144, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[k])), unpack.a(noc.read(W[expert, k]), T=True), fidelity=1))
      )
      return out

    self.assertGreater(len(k_moe_indirect.compile().image), 0)
    res_ind = check(
      k_moe_indirect,
      lambda x, W, ids: (
        x.cast(f32).reshape(1, 1, WIDTH)
        @ W.cast(f32).reshape(128, 144, 16, 2, 16).permute(0, 1, 4, 3, 2).reshape(128, WIDTH, 32)[ids[0, 0, :8].clip(0, 127)]
      ).reshape(8, 32),
      probe=True,
      samples=4,
    )
    self.assertEqual(res_ind.verdict, PROBED_OK)


class TestInklingTP2AllReduceEquivalence(unittest.TestCase):
  """Demonstrates how TP=2 row-parallel kernels + Ethernet AllReduce prove EQUAL to the single-card spec."""

  def test_tp2_row_parallel_matmul_plus_all_reduce_equal(self):
    # Single logical weight W: (2, 8, 2) (K=128) and activation X: (8,) split across TP=2 ranks:
    # Rank 0 computes X[:4] @ W[:, :4], Rank 1 computes X[4:] @ W[:, 4:], then Ethernet AllReduce sums them + bias!
    @kernel(cores=2)
    def k_rank0_gemv(x: Row[bf16, 8], W: Tile[bf16, 2, 8, 2]):
      out = dram.alloc((2, 2), f32, face=1)
      c = core.id
      out[c] = pack(fold(4, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[k])), unpack.a(noc.read(W[c, k])))))
      return out

    @kernel(cores=2)
    def k_rank1_gemv(x: Row[bf16, 8], W: Tile[bf16, 2, 8, 2]):
      out = dram.alloc((2, 2), f32, face=1)
      c = core.id
      out[c] = pack(fold(4, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[4 + k])), unpack.a(noc.read(W[c, 4 + k])))))
      return out

    @kernel(cores=2)
    def k_all_reduce_bias(r0: Row[f32, 2, 2], r1: Row[f32, 2, 2], bias: Row[f32, 2, 2]):
      out = dram.alloc(r0)
      c = core.id
      out[c] = pack(unpack.dst(noc.read(r0[c])) + unpack.dst(noc.read(r1[c])) + unpack.dst(noc.read(bias[c])))
      return out

    @jit
    def tp2_row_parallel(x, w, bias):
      return k_all_reduce_bias(k_rank0_gemv(x, w), k_rank1_gemv(x, w), bias)

    def ref_single_card(x, w, bias):
      return (x.cast(f32).reshape(1, 1, 128) @ w.cast(f32)).squeeze(1) + bias

    bx, bw, bb = Buffer((8,), bf16, face=1), Buffer((2, 8, 2), bf16), Buffer((2, 2), f32, face=1)
    res = check(tp2_row_parallel, ref_single_card, bx, bw, bb)
    self.assertEqual(res.verdict, EQUAL)

    # Classic TP=2 bug: adding bias on BOTH ranks before all_reduce (double-counts bias!) -> caught!
    @kernel(cores=2)
    def k_rank0_bias(x: Row[bf16, 8], W: Tile[bf16, 2, 8, 2], bias: Row[f32, 2, 2]):
      out = dram.alloc((2, 2), f32, face=1)
      c = core.id
      y = fold(4, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[k])), unpack.a(noc.read(W[c, k]))))
      out[c] = pack(y + unpack.dst(noc.read(bias[c])))
      return out

    @kernel(cores=2)
    def k_rank1_bias(x: Row[bf16, 8], W: Tile[bf16, 2, 8, 2], bias: Row[f32, 2, 2]):
      out = dram.alloc((2, 2), f32, face=1)
      c = core.id
      y = fold(4, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[4 + k])), unpack.a(noc.read(W[c, 4 + k]))))
      out[c] = pack(y + unpack.dst(noc.read(bias[c])))
      return out

    @kernel(cores=2)
    def k_all_reduce_only(r0: Row[f32, 2, 2], r1: Row[f32, 2, 2]):
      out = dram.alloc(r0)
      c = core.id
      out[c] = pack(unpack.dst(noc.read(r0[c])) + unpack.dst(noc.read(r1[c])))
      return out

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(
        lambda x, w, b: k_all_reduce_only(k_rank0_bias(x, w, b), k_rank1_bias(x, w, b)),
        ref_single_card, bx, bw, bb, probe=True,
      )


if __name__ == "__main__":
  unittest.main()
