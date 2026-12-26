"""Offline formal verification of Inkling 2 Mini TP=1 kernels (and TP=2 all-reduce equivalence).

Every kernel is written in pure functional v4 SSA and verified directly against
`examples/models/inkling.py` with zero silicon execution.
"""

import math
import unittest

import numpy as np

from tinybh import (
  EQUAL,
  PROBED_OK,
  Buffer,
  L1,
  Param,
  Row,
  Tensor,
  Tile,
  all_cores,
  bf16,
  bfp4,
  bfp8,
  check,
  cols,
  cond,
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
  lane,
  loop,
  noc,
  on,
  pack,
  rows,
  rsqrt,
  scalar,
  sfpu,
  shard,
  sigmoid,
  tanh,
  unpack,
  where,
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


def _assert_emits(tc: unittest.TestCase, k, *args, **kwargs):
  p = k.lower(*args, to="emit", **kwargs)
  tc.assertEqual(p.stage, "emit")
  tc.assertIsNotNone(p.placement)
  tc.assertIsNotNone(p.streams)
  tc.assertGreater(len(p.binary.image), 0)
  return p


class TestInklingCollectivesAndDynamic(unittest.TestCase):
  """Collective (noc.send / noc.gather / noc.broadcast) & dynamic Inkling 2 Mini kernels:
  verified against `examples/models/inkling.py` AND lowered all the way to `to="emit"`."""

  def test_control_fused_collectives_emit_and_verify(self):
    @kernel(cores=36)
    def k_control_fused(
      x: Row[f32, 144],
      msg: Row[f32, 144],
      W_down: Tile[bf16, 36, 8, 4],
      W_fg: Tile[bf16, 36, 2, 4, 4],
    ):
      local = core.id
      is_mix = local < 18
      partner = (local + 18) % 36
      px, py = partner // 10, partner % 10

      # Partner swap: each core sends its partner's 4-tile slice of its own vector.
      send_buf = pack(
        cond(
          is_mix,
          lambda: unpack.dst(noc.read(x[partner * 4 : partner * 4 + 4], stages=1)),
          lambda: unpack.dst(noc.read(msg[partner * 4 : partner * 4 + 4], stages=1)),
        )
      )
      other = noc.send(send_buf, peer=(px, py))

      # Full RMSNorm over own 2304-element vector.
      def rms_inv(buf):
        ss = fold(
          36,
          dst.zeros((), face=1),
          lambda k, acc: acc + sfpu.sum((v := unpack.dst(noc.read(buf[k * 4 : k * 4 + 4], stages=1))) * v),
        )
        return rsqrt(ss * (1.0 / WIDTH) + 1e-6)

      inv = cond(is_mix, lambda: rms_inv(x), lambda: rms_inv(msg))

      # Down-projection (8 K-tiles per core -> partial hidden[64]) + 36-way gather + broadcast.
      k_base = (local % 18) * 8

      def down_step(k, acc):
        vk = cond(
          is_mix,
          lambda: unpack.dst(noc.read(x[k_base + k], stages=1)),
          lambda: unpack.dst(noc.read(msg[k_base + k], stages=1)),
        )
        xb = pack(vk * inv, dtype=bf16)
        return fpu.mvmul(acc, unpack.b(xb), unpack.a(noc.read(W_down[local, k])))

      part = pack(fold(8, dst.zeros((4,), face=1), down_step))
      parts = noc.gather(part, root=(0, 0), at=local, count=36)
      reduced_dst = cond(
        local == 0,
        lambda: fold(36, dst.zeros((4,), face=1), lambda i, acc: acc + unpack.dst(parts[i])),
        lambda: dst.zeros((4,), face=1),
      )
      hid = noc.broadcast(pack(reduced_dst, dtype=bf16), group=all_cores(root=(0, 0)))

      # Forget/gain projections + tanh + gated residual (1 - f) * x + g * msg.
      f_l1 = pack(tanh(fold(4, dst.zeros((4,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(hid[k]), unpack.a(noc.read(W_fg[local, 0, k]))))))
      g_l1 = pack(tanh(fold(4, dst.zeros((4,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(hid[k]), unpack.a(noc.read(W_fg[local, 1, k]))))))
      a_l1 = pack(cond(is_mix, lambda: unpack.dst(noc.read(x[local * 4 : local * 4 + 4], stages=1)), lambda: unpack.dst(other)))
      b_l1 = pack(cond(is_mix, lambda: unpack.dst(other), lambda: unpack.dst(noc.read(msg[local * 4 : local * 4 + 4], stages=1))))
      t1 = pack((1.0 - unpack.dst(f_l1)) * unpack.dst(a_l1))
      t2 = pack(unpack.dst(g_l1) * unpack.dst(b_l1))

      out = dram.alloc((36, 4), f32, face=1)
      out[local] = pack(unpack.dst(t1) + unpack.dst(t2))
      return out

    _assert_emits(self, k_control_fused)

    def ref_control(x, msg, w_down, w_fg):
      xv, mv = x.reshape(1, 1, WIDTH), msg.reshape(1, 1, WIDTH)
      down = w_down.cast(f32).reshape(1, 2 * WIDTH, 64)
      wf = w_fg[:, 0].cast(f32).permute(1, 0, 2).reshape(64, WIDTH)
      wg = w_fg[:, 1].cast(f32).permute(1, 0, 2).reshape(64, WIDTH)
      fg = wf.cat(wg, dim=1).unsqueeze(0)
      return ref_ink.control.__wrapped__(xv, mv, down, fg).reshape(36, 64)

    res = check(k_control_fused, ref_control, narrow=True, probe=True, samples=4)
    self.assertEqual(res.verdict, PROBED_OK)

    # Negative check: forgetting to swap partner slices on ~is_mix cores is caught immediately.
    @kernel(cores=36)
    def k_control_fused_buggy(
      x: Row[f32, 144],
      msg: Row[f32, 144],
      W_down: Tile[bf16, 36, 8, 4],
      W_fg: Tile[bf16, 36, 2, 4, 4],
    ):
      local = core.id
      is_mix = local < 18
      partner = (local + 18) % 36
      send_buf = pack(
        cond(
          is_mix,
          lambda: unpack.dst(noc.read(x[partner * 4 : partner * 4 + 4], stages=1)),
          lambda: unpack.dst(noc.read(msg[partner * 4 : partner * 4 + 4], stages=1)),
        )
      )
      other = noc.send(send_buf, peer=(partner // 10, partner % 10))
      def rms_inv(buf):
        ss = fold(36, dst.zeros((), face=1), lambda k, acc: acc + sfpu.sum((v := unpack.dst(noc.read(buf[k * 4 : k * 4 + 4], stages=1))) * v))
        return rsqrt(ss * (1.0 / WIDTH) + 1e-6)
      inv = cond(is_mix, lambda: rms_inv(x), lambda: rms_inv(msg))
      k_base = (local % 18) * 8
      part = pack(fold(8, dst.zeros((4,), face=1), lambda k, acc: fpu.mvmul(
        acc,
        unpack.b(pack(cond(is_mix, lambda: unpack.dst(noc.read(x[k_base + k], stages=1)), lambda: unpack.dst(noc.read(msg[k_base + k], stages=1))) * inv, dtype=bf16)),
        unpack.a(noc.read(W_down[local, k])),
      )))
      parts = noc.gather(part, root=(0, 0), at=local, count=36)
      hid = noc.broadcast(
        pack(cond(local == 0, lambda: fold(36, dst.zeros((4,), face=1), lambda i, acc: acc + unpack.dst(parts[i])), lambda: dst.zeros((4,), face=1)), dtype=bf16),
        group=all_cores(root=(0, 0)),
      )
      f_l1 = pack(tanh(fold(4, dst.zeros((4,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(hid[k]), unpack.a(noc.read(W_fg[local, 0, k]))))))
      g_l1 = pack(tanh(fold(4, dst.zeros((4,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(hid[k]), unpack.a(noc.read(W_fg[local, 1, k]))))))
      # Bug: always uses own local slice as `a` and `other` as `b` (inverted on cores 18..35!)
      a_l1 = pack(cond(is_mix, lambda: unpack.dst(noc.read(x[local * 4 : local * 4 + 4], stages=1)), lambda: unpack.dst(noc.read(msg[local * 4 : local * 4 + 4], stages=1))))
      t1 = pack((1.0 - unpack.dst(f_l1)) * unpack.dst(a_l1))
      t2 = pack(unpack.dst(g_l1) * unpack.dst(other))
      out = dram.alloc((36, 4), f32, face=1)
      out[local] = pack(unpack.dst(t1) + unpack.dst(t2))
      return out

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(k_control_fused_buggy, ref_control, narrow=True, probe=True, samples=4)

  def test_attn_out_l1_8way_ksplit_gather_sconv_emit_and_verify(self):
    # (1) Pure 128-core (16 output groups x 8 K-splits) projection: exact symbolic EQUAL + emit.
    @kernel(cores=128)
    def k_attn_out_l1_proj(attn: Row[bf16, 8, 24], W: Tile[bf16, 16, 8, 3, 24, 3]):
      out_g = core.id % 16
      kp = core.id // 16
      rx, ry = out_g // 10, out_g % 10

      def fill_part(_, buf):
        for j in loop(3):
          acc = fold(
            24,
            dst.zeros((3,), face=1),
            lambda k, a: fpu.mvmul(a, unpack.b(noc.read(attn[kp, k])), unpack.a(noc.read(W[out_g, kp, j, k])), fidelity=2),
          )
          yield pack(acc, add=buf[j])

      part = fold(1, L1[Row[f32, 3, 3]], fill_part)
      parts = noc.gather(part, root=(rx, ry), at=kp, count=8)

      out = dram.alloc((16, 3, 3), f32, face=1)
      with on(kp == 0):
        g = core.id
        for j in loop(3):
          out[g, j] = pack(fold(8, dst.zeros((3,), face=1), lambda k, a: a + unpack.dst(parts[k, j])))
      return out

    _assert_emits(self, k_attn_out_l1_proj)
    res_proj = check(
      k_attn_out_l1_proj,
      lambda attn, W: (attn.cast(f32).reshape(1, 3072) @ W.cast(f32).permute(1, 3, 0, 2, 4).reshape(3072, WIDTH)).reshape(16, 3, 48),
      fidelity=2,
    )
    self.assertEqual(res_proj.verdict, EQUAL)

    # (2) Full 128-core attn_out_l1: 8-way K-split noc.gather + reduce + circular-ring sconv + residual.
    @kernel(cores=128)
    def k_attn_out_l1(
      attn: Row[bf16, 8, 24],
      W: Tile[bf16, 16, 8, 3, 24, 3],
      ring: Row[f32, 16, 4, 3, 3],
      taps: Row[f32, 16, 4, 3, 3],
      stream: Row[f32, 16, 3, 3],
      pos: i32,
    ):
      out_g = core.id % 16
      kp = core.id // 16
      rx, ry = out_g // 10, out_g % 10
      p = pos.clamp(0, 2047)

      def fill_part(_, buf):
        for j in loop(3):
          acc = fold(
            24,
            dst.zeros((3,), face=1),
            lambda k, a: fpu.mvmul(a, unpack.b(noc.read(attn[kp, k])), unpack.a(noc.read(W[out_g, kp, j, k])), fidelity=2),
          )
          yield pack(acc, add=buf[j])

      part = fold(1, L1[Row[f32, 3, 3]], fill_part)
      parts = noc.gather(part, root=(rx, ry), at=kp, count=8)

      out = dram.alloc((16, 3, 3), f32, face=1)
      with on(kp == 0):
        g = core.id
        for j in loop(3):
          x = fold(8, dst.zeros((3,), face=1), lambda k, a: a + unpack.dst(parts[k, j]))
          y = x * (unpack.dst(noc.read(taps[g, 0, j])) + 1.0)
          for k in (1, 2, 3):
            y = y + unpack.dst(noc.read(ring[g, (p + 4 - k) & 3, j])) * unpack.dst(noc.read(taps[g, k, j]))
          out[g, j] = pack(y * (1.0 / math.sqrt(5)) + unpack.dst(noc.read(stream[g, j])))
      return out

    _assert_emits(self, k_attn_out_l1)

    rng = np.random.default_rng(11)
    pos_val = 5

    def ref_attn_out_l1(attn, W, ring, taps, stream):
      av = attn.cast(f32).reshape(1, 3072)
      wm = W.cast(f32).permute(1, 3, 0, 2, 4).reshape(3072, WIDTH)
      x = (av @ wm).reshape(WIDTH)
      r4 = ring.permute(1, 0, 2, 3).reshape(4, WIDTH)
      seq = Tensor.stack(r4[(pos_val + 1) & 3], r4[(pos_val + 2) & 3], r4[(pos_val + 3) & 3], x)
      t = taps.permute(1, 0, 2, 3).reshape(4, WIDTH)
      y = ref_ink.sconv(seq, t)[-1] + stream.reshape(WIDTH)
      return y.reshape(16, 3, 48)

    res_full = check(
      k_attn_out_l1,
      ref_attn_out_l1,
      fidelity=2,
      probe=True,
      samples=4,
      data={
        0: rng.standard_normal((8, 24, 16)).astype(np.float32),
        1: rng.standard_normal((16, 8, 3, 384, 48)).astype(np.float32),
        2: rng.standard_normal((16, 4, 3, 48)).astype(np.float32),
        3: rng.standard_normal((16, 4, 3, 48)).astype(np.float32),
        4: rng.standard_normal((16, 3, 48)).astype(np.float32),
        "pos": pos_val,
      },
    )
    self.assertEqual(res_full.verdict, PROBED_OK)

  def test_route_topk8_collectives_emit_and_verify(self):
    # (1) 128-core router projection (16 K-splits x 8 output groups = 128 experts) + noc.gather onto (0,0) + sigmoid + bias.
    @kernel(cores=128)
    def k_route_proj(x: Row[bf16, 16, 9], W: Tile[bf16, 8, 16, 9, 1], bias: Row[f32, 8]):
      out_i = core.id % 8
      kp = core.id // 8
      part = pack(
        fold(9, dst.zeros((), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[kp, k])), unpack.a(noc.read(W[out_i, kp, k, 0])), fidelity=2))
      )
      lg = noc.gather(part, root=(0, 0), at=kp * 8 + out_i, count=128)
      out_sc = dram.alloc((8,), f32, face=1)
      out_key = dram.alloc((8,), f32, face=1)
      with on(core.id == 0):
        for f in loop(8):
          acc = fold(16, dst.zeros((), face=1), lambda p, a: a + unpack.dst(lg[p * 8 + f]))
          sc = sigmoid(acc)
          out_sc[f] = pack(sc)
          out_key[f] = pack(sc + unpack.dst(noc.read(bias[f], stages=1)))
      return out_sc, out_key

    _assert_emits(self, k_route_proj)

    def ref_proj(x, W, bias):
      xv = x.cast(f32).reshape(1, WIDTH)
      router = W.cast(f32).permute(0, 3, 1, 2).reshape(128, WIDTH)
      sc = (xv @ router.T).sigmoid().reshape(8, 1, 16)
      return sc, sc + bias

    res_proj = check(k_route_proj, ref_proj, fidelity=2)
    self.assertEqual(res_proj.verdict, EQUAL)

    # (2) 128-core top-8 selection on core (0,0) + weight normalization (* 8.0) + noc.broadcast to all 128 cores.
    # Verified by reading the broadcast result on non-root worker core 127.
    @kernel(cores=128)
    def k_topk8_bcast(scores: Row[f32, 8], keys: Row[f32, 8]):
      def _topk_on_root():
        ids_row = dst.zeros((), face=1)
        wts_row = dst.zeros((), face=1)
        chosen_l1 = []
        for k in range(8):
          def face_step(f, best_val, best_neg_id, best_sc, base_idx, _chosen=tuple(chosen_l1)):
            kv = unpack.dst(noc.read(keys[f], stages=1))
            for pid_l1 in _chosen:
              kv = sfpu.map(lambda v, b, pid: where(lane().cast(f32) + b == pid, -1e30, v), kv, base_idx, unpack.dst(pid_l1))
            f_max = sfpu.max(kv, over=all)
            f_neg_id = sfpu.max(sfpu.map(lambda v, m, b: where(v < m, -999.0, -(lane().cast(f32) + b)), kv, f_max, base_idx), over=all)
            f_sc = sfpu.sum(
              sfpu.map(lambda sc, ni, b: where(lane().cast(f32) + b == -ni, sc, 0.0), unpack.dst(noc.read(scores[f], stages=1)), f_neg_id, base_idx),
              over=all,
            )
            take = f_max > best_val
            return (
              sfpu.max(sfpu.maximum(best_val, f_max), over=all),
              sfpu.max(where(take, f_neg_id, best_neg_id), over=all),
              sfpu.max(where(take, f_sc, best_sc), over=all),
              base_idx + 16.0,
            )

          _, best_neg_id, best_sc, _ = fold(
            8,
            (dst.zeros((), face=1) + (-1e30), dst.zeros((), face=1) + (-999.0), dst.zeros((), face=1), dst.zeros((), face=1)),
            face_step,
          )
          best_id = sfpu.max(-best_neg_id, over=all)
          ids_row = sfpu.map(lambda cur, bi, _k=k: where(lane() == _k, bi, cur), ids_row, best_id)
          wts_row = sfpu.map(lambda cur, bs, _k=k: where(lane() == _k, bs, cur), wts_row, best_sc)
          if k < 7:
            chosen_l1.append(pack(best_id))
        wts_norm = wts_row / (sfpu.sum(wts_row, over=all) + 1e-20) * 8.0
        return ids_row, wts_norm

      ids_dst, wts_dst = cond(core.id == 0, _topk_on_root, lambda: (dst.zeros((), face=1), dst.zeros((), face=1)))
      ids_b = noc.broadcast(pack(ids_dst), group=all_cores(root=(0, 0)))
      wts_b = noc.broadcast(pack(wts_dst), group=all_cores(root=(0, 0)))
      out_ids = dram.alloc((1,), f32, face=1)
      out_wts = dram.alloc((1,), f32, face=1)
      with on(core.id == 127):
        out_ids[0] = ids_b
        out_wts[0] = wts_b
      return out_ids, out_wts

    _assert_emits(self, k_topk8_bcast)

    @jit
    def route_topk8_d2304(x, W, bias):
      sc, key = k_route_proj(x, W, bias)
      return k_topk8_bcast(sc, key)

    def ref_route(x, W, bias):
      xv = x.cast(f32).reshape(1, WIDTH)
      router = W.cast(f32).permute(0, 3, 1, 2).reshape(128, WIDTH)
      ids, wts = ref_ink.route(xv, router, bias.reshape(128))
      z = Tensor.zeros(1, 8)
      return ids.cast(f32).cat(z, dim=1).reshape(1, 1, 16), wts.cat(z, dim=1).reshape(1, 1, 16)

    res_route = check(
      route_topk8_d2304,
      ref_route,
      Buffer((16, 9), bf16, face=1),
      Buffer((8, 16, 9, 1), bf16),
      Buffer((8,), f32, face=1),
      fidelity=2,
      probe=True,
      samples=16,
    )
    self.assertEqual(res_route.verdict, PROBED_OK)

    # (3) Single fused 128-core route_topk8 kernel (gather + sigmoid + bias + topk8 + broadcast) emits cleanly.
    @kernel(cores=128)
    def k_route_topk8_fused(x: Row[bf16, 16, 9], W: Tile[bf16, 8, 16, 9, 1], bias: Row[f32, 8]):
      out_i = core.id % 8
      kp = core.id // 8
      part = pack(
        fold(9, dst.zeros((), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[kp, k])), unpack.a(noc.read(W[out_i, kp, k, 0])), fidelity=2))
      )
      lg = noc.gather(part, root=(0, 0), at=kp * 8 + out_i, count=128)

      def _fill_scores(_, buf):
        for f in loop(8):
          acc = fold(16, dst.zeros((), face=1), lambda p, a: a + unpack.dst(lg[p * 8 + f]))
          yield pack(sigmoid(acc), add=buf[f])

      def _fill_keys(sc_l1):
        def _body(_, buf):
          for f in loop(8):
            yield pack(unpack.dst(sc_l1[f]) + unpack.dst(noc.read(bias[f], stages=1)), add=buf[f])
        return fold(1, L1[Row[f32, 8]], _body)

      def _topk_on_root():
        scores_l1 = fold(1, L1[Row[f32, 8]], _fill_scores)
        key_l1 = _fill_keys(scores_l1)
        ids_row = dst.zeros((), face=1)
        wts_row = dst.zeros((), face=1)
        chosen_l1 = []
        for k in range(8):
          def face_step(f, best_val, best_neg_id, best_sc, base_idx, _chosen=tuple(chosen_l1)):
            kv = unpack.dst(key_l1[f])
            for pid_l1 in _chosen:
              kv = sfpu.map(lambda v, b, pid: where(lane().cast(f32) + b == pid, -1e30, v), kv, base_idx, unpack.dst(pid_l1))
            f_max = sfpu.max(kv, over=all)
            f_neg_id = sfpu.max(sfpu.map(lambda v, m, b: where(v < m, -999.0, -(lane().cast(f32) + b)), kv, f_max, base_idx), over=all)
            f_sc = sfpu.sum(
              sfpu.map(lambda sc, ni, b: where(lane().cast(f32) + b == -ni, sc, 0.0), unpack.dst(scores_l1[f]), f_neg_id, base_idx),
              over=all,
            )
            take = f_max > best_val
            return (
              sfpu.max(sfpu.maximum(best_val, f_max), over=all),
              sfpu.max(where(take, f_neg_id, best_neg_id), over=all),
              sfpu.max(where(take, f_sc, best_sc), over=all),
              base_idx + 16.0,
            )

          _, best_neg_id, best_sc, _ = fold(
            8,
            (dst.zeros((), face=1) + (-1e30), dst.zeros((), face=1) + (-999.0), dst.zeros((), face=1), dst.zeros((), face=1)),
            face_step,
          )
          best_id = sfpu.max(-best_neg_id, over=all)
          ids_row = sfpu.map(lambda cur, bi, _k=k: where(lane() == _k, bi, cur), ids_row, best_id)
          wts_row = sfpu.map(lambda cur, bs, _k=k: where(lane() == _k, bs, cur), wts_row, best_sc)
          if k < 7:
            chosen_l1.append(pack(best_id))
        wts_norm = wts_row / (sfpu.sum(wts_row, over=all) + 1e-20) * 8.0
        return ids_row, wts_norm

      ids_dst, wts_dst = cond(core.id == 0, _topk_on_root, lambda: (dst.zeros((), face=1), dst.zeros((), face=1)))
      ids_b = noc.broadcast(pack(ids_dst), group=all_cores(root=(0, 0)))
      wts_b = noc.broadcast(pack(wts_dst), group=all_cores(root=(0, 0)))
      out_ids = dram.alloc((1,), f32, face=1)
      out_wts = dram.alloc((1,), f32, face=1)
      with on(core.id == 127):
        out_ids[0] = ids_b
        out_wts[0] = wts_b
      return out_ids, out_wts

    _assert_emits(self, k_route_topk8_fused)

  def test_kv_attend_decode_pos_rel_sink_gate_emit_and_verify(self):
    H, KV, BLOCKS, SPLITS = ref_ink.H, ref_ink.KV, 8, 4
    T_TOT = BLOCKS * 16

    def _make_kv_attend(*, scalar_pos: bool = False, drop_causal: bool = False):
      def _body(q, q_scale, r, r_scale, gate, sink, rel, tau, k_cache, v_cache, pos_arg):
        h = core.id % H
        part = core.id // H
        rx, ry = h // 10, h % 10
        p_clamped = scalar(noc.read(pos_arg, stages=1), 0, clamp=(0, T_TOT - 1)) if scalar_pos else pos_arg.clamp(0, T_TOT - 1)
        last_blk = p_clamped // 16
        p_in_blk = p_clamped % 16

        # Materialize float(p_in_blk) in Dst for exact causal lane masking (lane() <= p_in_blk).
        p_dst = dst.zeros((), face=1)
        for bit in range(4):
          p_dst = cond((p_in_blk >> bit) & 1, lambda d=p_dst, b=bit: d + float(1 << b), lambda d=p_dst: d)
        p_dst_l1 = pack(p_dst)

        tau_row = unpack.dst(noc.read(tau[last_blk], stages=1))
        tau_l1 = pack(sfpu.sum(sfpu.map(lambda tv, pd: where(lane().cast(f32) == pd, tv, 0.0), tau_row, unpack.dst(p_dst_l1)), over=all))

        rv = unpack.dst(noc.read(r[h], stages=1)) * unpack.dst(noc.read(r_scale[h], stages=1))
        rb = pack(rv * sfpu.minimum(rsqrt(sfpu.sum(rv * rv) + 1e-12) * 8.0, 1.0) * unpack.dst(tau_l1), dtype=bf16)

        q_lo_raw = unpack.dst(noc.read(q[h, 0:4], stages=1)) * unpack.dst(noc.read(q_scale[h, 0:4], stages=1))
        q_ss_lo = pack(sfpu.sum(q_lo_raw * q_lo_raw))
        q_lo_l1 = pack(q_lo_raw)
        q_hi_raw = unpack.dst(noc.read(q[h, 4:8], stages=1)) * unpack.dst(noc.read(q_scale[h, 4:8], stages=1))
        q_ss = unpack.dst(q_ss_lo) + sfpu.sum(q_hi_raw * q_hi_raw)
        q_norm_l1 = pack(sfpu.minimum(rsqrt(q_ss + 1e-12) * math.sqrt(512), 1.0) * unpack.dst(tau_l1))
        q_hi_l1 = pack(q_hi_raw)
        qb_lo = pack(unpack.dst(q_lo_l1) * unpack.dst(q_norm_l1), dtype=bf16)
        qb_hi = pack(unpack.dst(q_hi_l1) * unpack.dst(q_norm_l1), dtype=bf16)

        h_in_16 = h % 16
        h_dst = dst.zeros((), face=1)
        for bit in range(4):
          h_dst = cond((h_in_16 >> bit) & 1, lambda d=h_dst, b=bit: d + float(1 << b), lambda d=h_dst: d)
        sink_val = sfpu.sum(
          sfpu.map(lambda sv, hd: where(lane().cast(f32) == hd, sv, 0.0), unpack.dst(noc.read(sink[h // 16], stages=1)), h_dst),
          over=all,
        )

        m0_l1 = pack(sink_val)
        l0_l1 = pack(dst.zeros((), face=1) + (1.0 / SPLITS))
        o_lo0_l1 = pack(dst.zeros((4,), face=1))
        o_hi0_l1 = pack(dst.zeros((4,), face=1))

        def step(s_idx, m_l1, l_l1, o_lo_l1, o_hi_l1):
          t_blk = part + s_idx * SPLITS
          kv_h = h // (H // KV)

          def score_block():
            dist_blk = (last_blk - t_blk).clamp(0, BLOCKS)
            bias = fpu.mvmul(dst.zeros((), face=1), unpack.b(rb), unpack.a(noc.read(rel[p_in_blk, dist_blk], stages=1)), fidelity=2)
            dot = fold(4, dst.zeros((), face=1), lambda j, a: fpu.mvmul(a, unpack.b(qb_lo[j]), unpack.a(noc.read(k_cache[kv_h, t_blk, j], stages=1), T=True), fidelity=2))
            dot = fold(4, dot, lambda j, a: fpu.mvmul(a, unpack.b(qb_hi[j]), unpack.a(noc.read(k_cache[kv_h, t_blk, 4 + j], stages=1), T=True), fidelity=2))
            s = dot * (HD**-0.5) + bias
            if drop_causal:
              return s
            return cond(
              t_blk == last_blk,
              lambda: sfpu.map(lambda sv, pd: where(lane().cast(f32) <= pd, sv, -1e30), s, unpack.dst(p_dst_l1)),
              lambda: s,
            )

          s_l1 = pack(cond(t_blk <= last_blk, score_block, lambda: dst.zeros((), face=1) + (-1e30)))
          m_v = unpack.dst(m_l1)
          s_v = unpack.dst(s_l1)
          peak_v = sfpu.maximum(m_v, sfpu.max(s_v, over=all))
          peak_l1 = pack(peak_v, add=(m_l1, False))
          alpha_l1 = pack(exp(m_v - peak_v))
          p_v = exp(unpack.dst(s_l1) - unpack.dst(peak_l1))
          l_next_l1 = pack(unpack.dst(l_l1) * unpack.dst(alpha_l1) + sfpu.sum(p_v, over=all), add=(l_l1, False))
          pb_l1 = pack(p_v, dtype=bf16)
          olo_next_l1 = pack(
            fpu.mvmul(unpack.dst(o_lo_l1) * unpack.dst(alpha_l1), unpack.b(pb_l1), unpack.a(noc.read(v_cache[kv_h, t_blk, 0], stages=1)), fidelity=2),
            add=(o_lo_l1, False),
          )
          ohi_next_l1 = pack(
            fpu.mvmul(unpack.dst(o_hi_l1) * unpack.dst(alpha_l1), unpack.b(pb_l1), unpack.a(noc.read(v_cache[kv_h, t_blk, 1], stages=1)), fidelity=2),
            add=(o_hi_l1, False),
          )
          return peak_l1, l_next_l1, olo_next_l1, ohi_next_l1

        m_f, l_f, olo_f, ohi_f = fold(BLOCKS // SPLITS, (m0_l1, l0_l1, o_lo0_l1, o_hi0_l1), step)
        gm = noc.gather(m_f, root=(rx, ry), at=part, count=SPLITS)
        gl = noc.gather(l_f, root=(rx, ry), at=part, count=SPLITS)
        golo = noc.gather(olo_f, root=(rx, ry), at=part, count=SPLITS)
        gohi = noc.gather(ohi_f, root=(rx, ry), at=part, count=SPLITS)

        out = dram.alloc((2, H, 4), bf16, face=1)
        with on(part == 0):
          hd_i = core.id
          ms = fold(SPLITS, dst.zeros((), face=1) + (-1e30), lambda i, a: sfpu.maximum(a, unpack.dst(gm[i])))
          ms_l1 = pack(ms)
          l_tot = fold(SPLITS, dst.zeros((), face=1), lambda i, a: a + unpack.dst(gl[i]) * exp(unpack.dst(gm[i]) - unpack.dst(ms_l1)))
          inv_l_l1 = pack(1.0 / l_tot)
          olo_tot = fold(SPLITS, dst.zeros((4,), face=1), lambda i, a: a + unpack.dst(golo[i]) * exp(unpack.dst(gm[i]) - unpack.dst(ms_l1)))
          out[0, hd_i] = pack(olo_tot * unpack.dst(inv_l_l1) * sigmoid(unpack.dst(noc.read(gate[hd_i, 0], stages=1))), dtype=bf16)
          ohi_tot = fold(SPLITS, dst.zeros((4,), face=1), lambda i, a: a + unpack.dst(gohi[i]) * exp(unpack.dst(gm[i]) - unpack.dst(ms_l1)))
          out[1, hd_i] = pack(ohi_tot * unpack.dst(inv_l_l1) * sigmoid(unpack.dst(noc.read(gate[hd_i, 1], stages=1))), dtype=bf16)
        return out

      if scalar_pos:
        @kernel(cores=H * SPLITS)
        def k_attend(
          q: Row[f32, H, 8], q_scale: Row[f32, H, 8], r: Row[f32, H], r_scale: Row[f32, H],
          gate: Row[f32, H, 2, 4], sink: Row[f32, 2], rel: Tile[bf16, 16, BLOCKS + 1], tau: Row[f32, BLOCKS],
          k_cache: Tile[bf16, KV, BLOCKS, 8], v_cache: Tile[bf16, KV, BLOCKS, 2, 4], pos_buf: Row[i32],
        ):
          return _body(q, q_scale, r, r_scale, gate, sink, rel, tau, k_cache, v_cache, pos_buf)
        return k_attend

      @kernel(cores=H * SPLITS)
      def k_attend(
        q: Row[f32, H, 8], q_scale: Row[f32, H, 8], r: Row[f32, H], r_scale: Row[f32, H],
        gate: Row[f32, H, 2, 4], sink: Row[f32, 2], rel: Tile[bf16, 16, BLOCKS + 1], tau: Row[f32, BLOCKS],
        k_cache: Tile[bf16, KV, BLOCKS, 8], v_cache: Tile[bf16, KV, BLOCKS, 2, 4], pos: i32,
      ):
        return _body(q, q_scale, r, r_scale, gate, sink, rel, tau, k_cache, v_cache, pos)
      return k_attend

    k_kv_attend = _make_kv_attend(scalar_pos=False)
    k_kv_attend_scalar = _make_kv_attend(scalar_pos=True)
    _assert_emits(self, k_kv_attend)
    _assert_emits(self, k_kv_attend_scalar)

    rng = np.random.default_rng(42)
    pos_val = 85  # block 5, lane 5: exercises full blocks, partial last block, and masked future blocks

    rel_w = rng.standard_normal((REL, ref_ink.WINDOW)).astype(np.float32) * 0.2
    dist = np.arange(16)[:, None, None] + 16 * np.arange(BLOCKS + 1)[None, :, None] - np.arange(16)[None, None, :]
    rel_pad = np.pad(rel_w, ((0, 0), (0, 1)))
    rel_idx = np.where((dist < 0) | (dist >= ref_ink.WINDOW), ref_ink.WINDOW, dist)
    rel_logical = rel_pad.T[rel_idx].transpose(0, 1, 3, 2).astype(np.float32).transpose(0, 2, 1, 3).reshape(16 * 16, (BLOCKS + 1) * 16)

    tau_vals = (1.0 + 0.1 * np.log(np.maximum((np.arange(T_TOT) + 1) / 8192.0, 1.0))).astype(np.float32).reshape(BLOCKS, 1, 16)
    base_data = {
      0: rng.standard_normal((H, 128)).astype(np.float32),
      1: rng.standard_normal((H, 128)).astype(np.float32),
      2: rng.standard_normal((H, 1, 16)).astype(np.float32),
      3: rng.standard_normal((H, 1, 16)).astype(np.float32),
      4: rng.standard_normal((H, 2, 64)).astype(np.float32),
      5: rng.standard_normal((2, 1, 16)).astype(np.float32),
      6: rel_logical,
      7: tau_vals,
      8: rng.standard_normal((KV, T_TOT, 128)).astype(np.float32),
      9: rng.standard_normal((KV, BLOCKS, 2, 16, 64)).astype(np.float32),
    }

    def _ref_attend(q, q_scale, r, r_scale, gate, sink, rel, tau, k_cache, v_cache):
      T = pos_val + 1
      q_step = ref_ink.clip((q.reshape(H, HD) * q_scale.reshape(H, HD)), math.sqrt(512))
      r_step = ref_ink.clip((r.reshape(H, REL) * r_scale.reshape(H, REL)), 8.0)
      k_seq = k_cache.cast(f32).reshape(KV, T_TOT, HD)[:, :T, :].transpose(0, 1)
      v_seq = v_cache.cast(f32).reshape(KV, BLOCKS, 2, 16, 64).permute(0, 1, 3, 2, 4).reshape(KV, T_TOT, HD)[:, :T, :].transpose(0, 1)
      rel_sub = rel.cast(f32).reshape(16, 16, BLOCKS + 1, 16)[:, :, :BLOCKS, 0].permute(1, 2, 0).reshape(REL, T_TOT)
      rel_t = rel_sub.pad((None, (0, ref_ink.WINDOW - T_TOT)))
      out = ref_ink.attend(
        q_step.unsqueeze(0).expand(T, H, HD),
        k_seq,
        v_seq,
        r_step.unsqueeze(0).expand(T, H, REL),
        rel_t,
        sink.reshape(32)[:H].unsqueeze(0).expand(T, H),
        gate.reshape(H, HD).unsqueeze(0).expand(T, H, HD),
        full=True,
      )
      return out[pos_val].reshape(H, 2, 64).permute(1, 0, 2)

    # (1) Runtime `pos: i32` parameter: emit + verify directly against `examples/models/inkling.py:attend`
    res_pos = check(
      k_kv_attend,
      _ref_attend,
      fidelity=2,
      narrow=True,
      probe=True,
      samples=8,
      data={**base_data, "pos": pos_val},
    )
    self.assertEqual(res_pos.verdict, PROBED_OK)

    # (2) Indirect `scalar(clamp)` indexing of the relative bias table (`rel[scalar(pos_mod16), dist_blk]`):
    # emit + verify directly against `examples/models/inkling.py:attend`.
    @kernel(cores=H * SPLITS)
    def k_kv_attend_scalar_rel(
      q: Row[f32, H, 8], q_scale: Row[f32, H, 8], r: Row[f32, H], r_scale: Row[f32, H],
      gate: Row[f32, H, 2, 4], sink: Row[f32, 2], rel: Tile[bf16, 16, BLOCKS + 1], tau: Row[f32, BLOCKS],
      k_cache: Tile[bf16, KV, BLOCKS, 8], v_cache: Tile[bf16, KV, BLOCKS, 2, 4],
      rel_row_buf: Row[i32], pos: i32,
    ):
      h = core.id % H
      part = core.id // H
      rx, ry = h // 10, h % 10
      p_clamped = pos.clamp(0, T_TOT - 1)
      last_blk = p_clamped // 16
      p_in_blk = p_clamped % 16
      rel_row = scalar(noc.read(rel_row_buf, stages=1), 0, clamp=(0, 15))

      p_dst = dst.zeros((), face=1)
      for bit in range(4):
        p_dst = cond((p_in_blk >> bit) & 1, lambda d=p_dst, b=bit: d + float(1 << b), lambda d=p_dst: d)
      p_dst_l1 = pack(p_dst)

      tau_row = unpack.dst(noc.read(tau[last_blk], stages=1))
      tau_l1 = pack(sfpu.sum(sfpu.map(lambda tv, pd: where(lane().cast(f32) == pd, tv, 0.0), tau_row, unpack.dst(p_dst_l1)), over=all))
      rv = unpack.dst(noc.read(r[h], stages=1)) * unpack.dst(noc.read(r_scale[h], stages=1))
      rb = pack(rv * sfpu.minimum(rsqrt(sfpu.sum(rv * rv) + 1e-12) * 8.0, 1.0) * unpack.dst(tau_l1), dtype=bf16)

      q_lo_raw = unpack.dst(noc.read(q[h, 0:4], stages=1)) * unpack.dst(noc.read(q_scale[h, 0:4], stages=1))
      q_ss_lo = pack(sfpu.sum(q_lo_raw * q_lo_raw))
      q_lo_l1 = pack(q_lo_raw)
      q_hi_raw = unpack.dst(noc.read(q[h, 4:8], stages=1)) * unpack.dst(noc.read(q_scale[h, 4:8], stages=1))
      q_ss = unpack.dst(q_ss_lo) + sfpu.sum(q_hi_raw * q_hi_raw)
      q_norm_l1 = pack(sfpu.minimum(rsqrt(q_ss + 1e-12) * math.sqrt(512), 1.0) * unpack.dst(tau_l1))
      q_hi_l1 = pack(q_hi_raw)
      qb_lo = pack(unpack.dst(q_lo_l1) * unpack.dst(q_norm_l1), dtype=bf16)
      qb_hi = pack(unpack.dst(q_hi_l1) * unpack.dst(q_norm_l1), dtype=bf16)

      h_in_16 = h % 16
      h_dst = dst.zeros((), face=1)
      for bit in range(4):
        h_dst = cond((h_in_16 >> bit) & 1, lambda d=h_dst, b=bit: d + float(1 << b), lambda d=h_dst: d)
      sink_val = sfpu.sum(
        sfpu.map(lambda sv, hd: where(lane().cast(f32) == hd, sv, 0.0), unpack.dst(noc.read(sink[h // 16], stages=1)), h_dst),
        over=all,
      )

      m0_l1 = pack(sink_val)
      l0_l1 = pack(dst.zeros((), face=1) + (1.0 / SPLITS))
      o_lo0_l1 = pack(dst.zeros((4,), face=1))
      o_hi0_l1 = pack(dst.zeros((4,), face=1))

      def step(s_idx, m_l1, l_l1, o_lo_l1, o_hi_l1):
        t_blk = part + s_idx * SPLITS
        kv_h = h // (H // KV)

        def score_block():
          dist_blk = (last_blk - t_blk).clamp(0, BLOCKS)
          bias = fpu.mvmul(dst.zeros((), face=1), unpack.b(rb), unpack.a(noc.read(rel[rel_row, dist_blk], stages=1)), fidelity=2)
          dot = fold(4, dst.zeros((), face=1), lambda j, a: fpu.mvmul(a, unpack.b(qb_lo[j]), unpack.a(noc.read(k_cache[kv_h, t_blk, j], stages=1), T=True), fidelity=2))
          dot = fold(4, dot, lambda j, a: fpu.mvmul(a, unpack.b(qb_hi[j]), unpack.a(noc.read(k_cache[kv_h, t_blk, 4 + j], stages=1), T=True), fidelity=2))
          s = dot * (HD**-0.5) + bias
          return cond(
            t_blk == last_blk,
            lambda: sfpu.map(lambda sv, pd: where(lane().cast(f32) <= pd, sv, -1e30), s, unpack.dst(p_dst_l1)),
            lambda: s,
          )

        s_l1 = pack(cond(t_blk <= last_blk, score_block, lambda: dst.zeros((), face=1) + (-1e30)))
        m_v = unpack.dst(m_l1)
        s_v = unpack.dst(s_l1)
        peak_v = sfpu.maximum(m_v, sfpu.max(s_v, over=all))
        peak_l1 = pack(peak_v, add=(m_l1, False))
        alpha_l1 = pack(exp(m_v - peak_v))
        p_v = exp(unpack.dst(s_l1) - unpack.dst(peak_l1))
        l_next_l1 = pack(unpack.dst(l_l1) * unpack.dst(alpha_l1) + sfpu.sum(p_v, over=all), add=(l_l1, False))
        pb_l1 = pack(p_v, dtype=bf16)
        olo_next_l1 = pack(
          fpu.mvmul(unpack.dst(o_lo_l1) * unpack.dst(alpha_l1), unpack.b(pb_l1), unpack.a(noc.read(v_cache[kv_h, t_blk, 0], stages=1)), fidelity=2),
          add=(o_lo_l1, False),
        )
        ohi_next_l1 = pack(
          fpu.mvmul(unpack.dst(o_hi_l1) * unpack.dst(alpha_l1), unpack.b(pb_l1), unpack.a(noc.read(v_cache[kv_h, t_blk, 1], stages=1)), fidelity=2),
          add=(o_hi_l1, False),
        )
        return peak_l1, l_next_l1, olo_next_l1, ohi_next_l1

      m_f, l_f, olo_f, ohi_f = fold(BLOCKS // SPLITS, (m0_l1, l0_l1, o_lo0_l1, o_hi0_l1), step)
      gm = noc.gather(m_f, root=(rx, ry), at=part, count=SPLITS)
      gl = noc.gather(l_f, root=(rx, ry), at=part, count=SPLITS)
      golo = noc.gather(olo_f, root=(rx, ry), at=part, count=SPLITS)
      gohi = noc.gather(ohi_f, root=(rx, ry), at=part, count=SPLITS)

      out = dram.alloc((2, H, 4), bf16, face=1)
      with on(part == 0):
        hd_i = core.id
        ms = fold(SPLITS, dst.zeros((), face=1) + (-1e30), lambda i, a: sfpu.maximum(a, unpack.dst(gm[i])))
        ms_l1 = pack(ms)
        l_tot = fold(SPLITS, dst.zeros((), face=1), lambda i, a: a + unpack.dst(gl[i]) * exp(unpack.dst(gm[i]) - unpack.dst(ms_l1)))
        inv_l_l1 = pack(1.0 / l_tot)
        olo_tot = fold(SPLITS, dst.zeros((4,), face=1), lambda i, a: a + unpack.dst(golo[i]) * exp(unpack.dst(gm[i]) - unpack.dst(ms_l1)))
        out[0, hd_i] = pack(olo_tot * unpack.dst(inv_l_l1) * sigmoid(unpack.dst(noc.read(gate[hd_i, 0], stages=1))), dtype=bf16)
        ohi_tot = fold(SPLITS, dst.zeros((4,), face=1), lambda i, a: a + unpack.dst(gohi[i]) * exp(unpack.dst(gm[i]) - unpack.dst(ms_l1)))
        out[1, hd_i] = pack(ohi_tot * unpack.dst(inv_l_l1) * sigmoid(unpack.dst(noc.read(gate[hd_i, 1], stages=1))), dtype=bf16)
      return out

    _assert_emits(self, k_kv_attend_scalar_rel)
    rel_row_np = np.full((1, 1, 16), pos_val % 16, dtype=np.int32)
    res_sc = check(
      k_kv_attend_scalar_rel,
      lambda q, qs, r, rs, gate, sink, rel, tau, kc, vc, _rb: _ref_attend(q, qs, r, rs, gate, sink, rel, tau, kc, vc),
      fidelity=2,
      narrow=True,
      probe=True,
      samples=8,
      data={**base_data, 10: rel_row_np, "pos": pos_val},
    )
    self.assertEqual(res_sc.verdict, PROBED_OK)

    # (3) Negative check: omitting causal lane mask on the partial last block is caught!
    k_kv_attend_buggy = _make_kv_attend(scalar_pos=False, drop_causal=True)
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(
        k_kv_attend_buggy,
        _ref_attend,
        fidelity=2,
        narrow=True,
        probe=True,
        samples=8,
        data={**base_data, "pos": pos_val},
      )


if __name__ == "__main__":
  unittest.main()
