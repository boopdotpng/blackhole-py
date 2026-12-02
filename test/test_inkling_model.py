"""Hardware tests for the remaining Inkling 2 Mini kernels (conv, head norms, KV append, attention, router, MoE)."""
import math
import os
import unittest
import numpy as np
import tinybh as bh
from tinybh import dtypes
from examples import inkling as ink
from test.test_inkling import quant_bfp4_image, l2clip_np

bf = lambda x: ink.bf16_to_f32(ink.f32_to_bf16(x))  # noqa: E731
til = lambda x: ink.tilize_panels(np.asarray(x))  # noqa: E731


def untile(b, ct, f32=False):
  t = b.numpy().reshape(1, ct, 1024)
  x = ink.untilize_panels(t, 1, ct)
  return x if f32 else ink.bf16_to_f32(x)


def kv_cache_put(cache, slot, pos, vec):
  tile = cache[slot, (pos >> 5) % cache.shape[1]].reshape(-1, 2, 2, 16, 16)
  tile[:, (pos >> 4) & 1, :, pos & 15] = vec.reshape(-1, 2, 16)


@unittest.skipUnless(os.environ.get("BH_HW") == "1", "set BH_HW=1 to run on Blackhole silicon")
class TestInklingModelKernels(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    cls.sel = cls.dev.array(ink.selector_tiles(), dtypes.bf16)

  @classmethod
  def tearDownClass(cls):
    cls.dev.close()

  def table(self, rows):
    t = np.zeros((32, 16), np.uint32)
    for r, (pos, slot) in rows.items(): t[r, :3] = pos, 1, slot
    return t

  def test_conv_decode_prefill_dyn(self):
    dev, rng = self.dev, np.random.default_rng(5)
    for ct, dyn in ((ink.DT, False), (32, True)):
      taps = rng.uniform(-0.5, 0.5, (4, ct * 32)).astype(np.float32)
      btaps = dev.array(np.stack([ink.bcast_vec_to_tiles(taps[l], dtypes.bf16) for l in range(4)]), dtypes.bf16)
      bhist = dev.zeros((2, 4, ct, 32), dtypes.bf16)
      nt = ct + (1 if dyn else 0)
      seq = bf(rng.uniform(-1, 1, (11, nt * 32)).astype(np.float32))
      res = rng.uniform(-1, 1, (32, ct * 32)).astype(np.float32)
      norm = 1 / 3 if dyn else 1 / math.sqrt(5)
      tf = bf(taps)

      def ref(rows):  # rows: list of (row index into out, seq index)
        out = {}
        for r, si in rows:
          acc = seq[si, :ct * 32].copy()
          for l in range(4):
            w = tf[l].copy()
            if dyn: w = w + np.repeat(seq[si, ct * 32 + np.arange(8) * 4 + l], 128)
            if si - l >= 0: acc = acc + seq[si - l, :ct * 32] * w
          out[r] = acc * norm + res[r]
        return out

      # prefill rows 0..9 (slot 1, pos 0..9), then decode pos 10 in row 7
      y = np.zeros((32, nt * 32), np.float32); y[:10] = seq[:10]
      tab = self.table({r: (r, 1) for r in range(10)}); tab[0, 4] = 10
      bo = dev.zeros((1, ct, 1024), dtypes.fp32)
      k = dev.compile(ink.k_conv, grid=(ct,), ct=ct, resid=True, prompt=True, dyn=dyn, norm=norm, out_dtype=dtypes.fp32, workers=ct)
      k(y=dev.array(til(ink.f32_to_bf16(y)), dtypes.bf16), taps=btaps, history=bhist, residual=dev.array(til(res)),
        sel=self.sel, out=bo, table=dev.array(tab)).wait(5)
      got = untile(bo, ct, True)
      for r, want in ref([(r, r) for r in range(10)]).items():
        np.testing.assert_allclose(got[r], want, rtol=2e-2, atol=2e-2, err_msg=f"prefill row {r} dyn={dyn}")
      y = np.zeros((32, nt * 32), np.float32); y[7] = seq[10]
      res[7] = rng.uniform(-1, 1, ct * 32)
      k = dev.compile(ink.k_conv, grid=(ct,), ct=ct, resid=True, prompt=False, dyn=dyn, norm=norm, out_dtype=dtypes.fp32, workers=ct)
      k(y=dev.array(til(ink.f32_to_bf16(y)), dtypes.bf16), taps=btaps, history=bhist, residual=dev.array(til(res)),
        sel=self.sel, out=bo, table=dev.array(self.table({7: (10, 1)}))).wait(5)
      got = untile(bo, ct, True)
      np.testing.assert_allclose(got[7], ref([(7, 10)])[7], rtol=2e-2, atol=2e-2, err_msg=f"decode dyn={dyn}")

  def test_headnorm(self):
    dev, rng = self.dev, np.random.default_rng(6)
    qp = bf(rng.uniform(-3, 3, (32, 6560)).astype(np.float32))
    bqp = dev.array(til(ink.f32_to_bf16(qp)), dtypes.bf16)
    qs = rng.uniform(0.5, 2, ink.H * ink.HD).astype(np.float32)
    rs = rng.uniform(0.5, 2, ink.H * 16).astype(np.float32)
    bq, br = dev.zeros((1, 96, 1024), dtypes.bf16), dev.zeros((1, 12, 1024), dtypes.bf16)
    dev.compile(ink.k_headnorm, grid=(24,), x_dtype=dtypes.bf16, x_c0=0, hw=4, mode="clip", clip=ink.Q_CLIP,
                post=1 / math.sqrt(128), has_scale=True, face=False)(
      x=bqp, scale=dev.array(ink.bcast_vec_to_tiles(qs, dtypes.bf16), dtypes.bf16), out=bq, table=bqp).wait(5)
    want = l2clip_np((qp[:, :3072] * bf(qs)).reshape(32, 24, 128), ink.Q_CLIP).reshape(32, -1) / math.sqrt(128)
    np.testing.assert_allclose(untile(bq, 96), want, rtol=2e-2, atol=1e-2)
    dev.compile(ink.k_headnorm, grid=(12,), x_dtype=dtypes.bf16, x_c0=192, hw=1, mode="clip", clip=8.0,
                post=1.0, has_scale=True, face=True)(
      x=bqp, scale=dev.array(ink.bcast_vec_to_tiles(rs, dtypes.bf16), dtypes.bf16), out=br, table=bqp).wait(5)
    want = l2clip_np((qp[:, 6144:6528] * bf(rs)).reshape(32, 24, 16), 8.0).reshape(32, -1)
    np.testing.assert_allclose(untile(br, 12), want, rtol=2e-2, atol=1e-2)
    v = rng.uniform(-2, 2, (32, 1024)).astype(np.float32)
    bv = dev.zeros((1, 32, 1024), dtypes.bf16)
    dev.compile(ink.k_headnorm, grid=(8,), x_dtype=dtypes.fp32, x_c0=0, hw=4, mode="rms", clip=0.0, post=1.0,
                has_scale=False, face=False)(x=dev.array(til(v)), scale=bqp, out=bv, table=bqp).wait(5)
    vv = v.reshape(32, 8, 128)
    want = (vv / np.sqrt((vv ** 2).mean(-1, keepdims=True) + 1e-6)).reshape(32, -1)
    np.testing.assert_allclose(untile(bv, 32), want, rtol=2e-2, atol=1e-2)

  def test_append_attention_gather(self):
    dev, rng = self.dev, np.random.default_rng(7)
    H, KV, HD, G = ink.H, ink.KV, ink.HD, ink.GQA
    rp = bf(rng.uniform(-1, 1, (16, 1024)).astype(np.float32))
    brps = dev.array(ink.rel_shift_tiles(rp), dtypes.bf16)
    for sliding, nblk, rows in ((True, ink.RING, {0: (40, 0), 3: (1100, 1), 31: (1023, 2)}),
                                (False, 48, {0: (5, 0), 9: (1500, 2), 17: (31, 1)})):
      slots = 3
      kc = np.zeros((slots, nblk, KV * 4, 1024), np.uint16)
      vc = np.zeros_like(kc)
      keys, vals = {}, {}
      for r, (pos, slot) in rows.items():   # history for positions [max(0, pos - 1100), pos)
        for t in range(max(0, pos - 1100) if sliding else 0, pos):
          keys[slot, t] = ink.f32_to_bf16(l2clip_np(rng.normal(size=(KV, HD)).astype(np.float32), 3.0).reshape(-1))
          vals[slot, t] = ink.f32_to_bf16(rng.normal(size=KV * HD).astype(np.float32))
          kv_cache_put(kc, slot, t, keys[slot, t]); kv_cache_put(vc, slot, t, vals[slot, t])
      kn, vn = np.zeros((32, KV * HD), np.uint16), np.zeros((32, KV * HD), np.uint16)
      for r, (pos, slot) in rows.items():
        keys[slot, pos] = kn[r] = ink.f32_to_bf16(l2clip_np(rng.normal(size=(KV, HD)).astype(np.float32), 3.0).reshape(-1))
        vals[slot, pos] = vn[r] = ink.f32_to_bf16(rng.normal(size=KV * HD).astype(np.float32))
      q = bf(rng.normal(size=(32, H * HD)).astype(np.float32) * 0.2)
      rv = bf(rng.normal(size=(32, H * 16)).astype(np.float32))
      qp = bf(rng.normal(size=(32, 6560)).astype(np.float32))
      tab = self.table(rows)
      bkc, bvc = dev.array(kc, dtypes.bf16), dev.array(vc, dtypes.bf16)
      btab = dev.array(tab)
      bqp = dev.array(til(ink.f32_to_bf16(qp)), dtypes.bf16)
      for src, cache, mode in ((kn, bkc, "clip"), (vn, bvc, "rms")):
        dev.compile(ink.k_headnorm, grid=(KV,), x_dtype=dtypes.bf16, x_c0=0, hw=4, mode=mode,
                    clip=ink.Q_CLIP, post=1.0, has_scale=False, face=False, nblk=nblk)(
          x=dev.array(til(src), dtypes.bf16), scale=bqp, out=cache, table=btab).wait(5)
      for r, (pos, slot) in rows.items():
        v = ink.bf16_to_f32(vn[r]).reshape(KV, HD)
        vals[slot, pos] = ink.f32_to_bf16(v / np.sqrt((v * v).mean(-1, keepdims=True) + ink.EPS)).reshape(-1)
      batt = dev.zeros((32, KV, 4, 1024), dtypes.bf16)
      dev.compile(ink.k_attention, grid=(128,), nblk=nblk, sliding=sliding, sink_tile=204, workers=128)(
        q=dev.array(til(ink.f32_to_bf16(q)), dtypes.bf16), rv=dev.array(til(ink.f32_to_bf16(rv)), dtypes.bf16), qp=bqp,
        kcache=bkc, vcache=bvc, rps=brps, table=btab, out=batt).wait(10)
      bo = dev.zeros((1, 96, 1024), dtypes.bf16)
      dev.compile(ink.k_attn_out, grid=(96,), gate_t0=96, workers=96)(att=batt, qp=bqp, out=bo, table=btab).wait(5)
      got = untile(bo, 96)
      for r, (pos, slot) in rows.items():
        lo = max(0, pos - 1023) if sliding else 0
        ts = np.arange(lo, pos + 1)
        K = np.stack([ink.bf16_to_f32(keys[slot, t]) for t in ts]).reshape(-1, KV, HD)
        V = np.stack([ink.bf16_to_f32(vals[slot, t]) for t in ts]).reshape(-1, KV, HD)
        dist = pos - ts
        rel = rv[r].reshape(H, 16) @ rp                              # [H, 1024]
        bias = np.where(dist < 1024, rel[:, np.minimum(dist, 1023)], 0.0)
        sc = np.einsum("khd,nkd->khn", q[r].reshape(KV, G, HD), K).reshape(H, -1) + bias
        sink = qp[r, 6528:6528 + H]
        z = np.concatenate([sc, sink[:, None]], 1)
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        o = np.einsum("khn,nkd->khd", p[:, :-1].reshape(KV, G, -1), V).reshape(-1)
        want = o / (1 + np.exp(-qp[r, 3072:6144]))
        np.testing.assert_allclose(got[r], want, rtol=3e-2, atol=2e-2, err_msg=f"row {r} sliding={sliding}")
      for r in range(32):
        if r not in rows: self.assertTrue(np.all(got[r] == 0))
      # cache holds the appended rows
      kc2 = bkc.numpy()
      for r, (pos, slot) in rows.items():
        t = kc2[slot, (pos >> 5) % nblk].reshape(KV * 4, 2, 2, 16, 16)
        rr = pos & 31
        row = np.concatenate([t[:, rr >> 4, 0, rr & 15], t[:, rr >> 4, 1, rr & 15]], -1).reshape(-1)
        np.testing.assert_array_equal(row, kn[r])

  def test_router_moe(self):
    """k_topk -> k_moe_plan -> k_moe_w13 -> k_moe_w2 on BFP4 experts; a bias steers routing onto 12 experts."""
    dev, rng = self.dev, np.random.default_rng(11)
    E, D, I = ink.EXPERTS, ink.D, ink.INTER
    hot = rng.choice(E, 12, replace=False)
    logits = rng.normal(size=(32, E)).astype(np.float32)
    bias = rng.normal(size=E).astype(np.float32) * 0.01
    bias[hot] += 5.0
    rows = {r: (r, 0) for r in range(32) if r % 5 != 3}
    btab = dev.array(self.table(rows))
    bsel = dev.zeros((32, 16), dtypes.u32)
    dev.compile(ink.k_topk, grid=(32,))(logits=dev.array(til(logits)), bias=dev.array(ink.bcast_vec_to_tiles(bias)),
                                       table=btab, sel=bsel).wait(5)
    sel = bsel.numpy()
    sig = 1 / (1 + np.exp(-logits.astype(np.float64)))
    for r in rows:
      want = np.argsort(-(sig[r] + bias))[:8]
      np.testing.assert_array_equal(sel[r, :8], want, err_msg=f"row {r}")
      np.testing.assert_allclose(sel[r, 8:].view(np.float32), sig[r, want], rtol=1e-3)
    bwn = dev.zeros((4, 1024), dtypes.bf16)
    bplan = dev.zeros(ink.PLAN_BYTES // 4, dtypes.u32)
    dev.compile(ink.k_moe_plan, grid=(1,))(sel=bsel, table=btab, wn=bwn, plan=bplan).wait(5)
    plan = bplan.numpy()
    used = sorted({int(e) for r in rows for e in sel[r, :8]})
    self.assertEqual(int(plan[0]), len(used))
    self.assertEqual(list(plan[1:1 + len(used)]), used)
    wn = untile(bwn, 4)
    wref = np.zeros((32, E), np.float32)
    for r in rows:
      s = sig[r, sel[r, :8]]; wref[r, sel[r, :8]] = s / s.sum() * ink.ROUTE_SCALE
    np.testing.assert_allclose(wn, wref, rtol=1e-2, atol=1e-2)

    imgs13, imgs2, w13s, w2s = {}, {}, {}, {}
    for e in used:   # only the used experts carry weights
      imgs13[e], w13s[e], lay13 = quant_bfp4_image(rng.normal(size=(2 * I, D)).astype(np.float32) * 0.03, 8)
      imgs2[e], w2s[e], lay2 = quant_bfp4_image(rng.normal(size=(D, I)).astype(np.float32) * 0.03, 4)
    s13 = -(-imgs13[used[0]].nbytes // 4096) * 4096
    s2 = -(-imgs2[used[0]].nbytes // 4096) * 4096
    a13, a2 = np.zeros((E, s13), np.uint8), np.zeros((E, s2), np.uint8)
    for e in used: a13[e, :imgs13[e].nbytes] = imgs13[e]; a2[e, :imgs2[e].nbytes] = imgs2[e]
    x = bf(rng.normal(size=(32, D)).astype(np.float32))
    bact = dev.zeros((E, ink.INTER_T, 1024), dtypes.bf16)
    dev.compile(ink.k_moe_w13, grid=(110,), e_stride=s13, pitch=lay13["pitch"], group=8, w_dtype=dtypes.bfp4, workers=110)(
      x=dev.array(til(ink.f32_to_bf16(x)), dtypes.bf16), w13=dev.array(a13.reshape(-1), dtypes.u8), plan=bplan, wn=bwn,
      sel=self.sel, act=bact).wait(10)
    bout = dev.zeros((1, ink.DT, 1024), dtypes.bf16)
    dev.compile(ink.k_moe_w2, grid=(80,), e_stride=s2, pitch=lay2["pitch"], group=4, w_dtype=dtypes.bfp4, workers=80)(
      act=bact, w2=dev.array(a2.reshape(-1), dtypes.u8), plan=bplan, out=bout).wait(10)
    got = untile(bout, ink.DT)
    want = np.zeros((32, D), np.float32)
    acts = bact.numpy().reshape(E, ink.INTER_T, 1024)
    for e in used:
      gu = x @ w13s[e].T
      g, u = gu[:, :I], gu[:, I:]
      h = np.tanh(g / ink.GC) * ink.GC / (1 + np.exp(-g)) * np.tanh(u / ink.UC) * ink.UC * wn[:, e:e + 1]
      ah = ink.bf16_to_f32(ink.untilize_panels(acts[e].reshape(1, ink.INTER_T, 1024), 1, ink.INTER_T))
      aerr = np.abs(ah - h).max() / max(np.abs(h).max(), 1e-6)
      self.assertLess(aerr, 3e-2, f"expert {e} act rel err {aerr}")
      want += bf(h) @ w2s[e].T
    err = np.abs(got - want).max() / np.abs(want).max()
    print("moe rel err", err, "used", len(used), "max", np.abs(want).max())
    self.assertLess(err, 3e-2, f"moe rel err {err}")


@unittest.skipUnless(os.environ.get("BH_HW") == "1", "set BH_HW=1 to run on Blackhole silicon")
class TestInklingReplay(unittest.TestCase):
  @unittest.skipUnless((ink.WEIGHTS / "mixed/head.safetensors").exists(), "requires local Inkling weights")
  def test_full_panel_prefill_and_decode_replay(self):
    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    self.addCleanup(dev.close)
    model = ink.Inkling(dev, slots=2, max_ctx=64, verbose=False)
    # "The capital of France is" followed by the greedy continuation " Paris."
    prompt = [371, 151451, 149879, 151194, 149884]
    for slot in range(2): self.assertEqual(int(model.prefill(slot, prompt)), 152717)
    np.testing.assert_array_equal(model.decode([(5, 0, 152717), (5, 1, 152717)]), [13, 13])
    tokens = (prompt * 8)[:37]
    whole = int(model.prefill(0, tokens))
    model.prefill(1, tokens[:18])
    self.assertEqual(int(model.prefill(1, tokens[18:], start=18)), whole)
    a, b = model.decode([(37, 0, whole), (37, 1, whole)])
    self.assertEqual(a, b)
