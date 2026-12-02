"""Hardware verification tests for Inkling 2 Mini tilized batched kernels on Blackhole silicon."""
import math
import os
import unittest
import numpy as np
import tinybh as bh
from tinybh import dtypes
from examples import inkling as ink


def rms_np(x: np.ndarray, w: np.ndarray | None = None, eps: float = 1e-6) -> np.ndarray:
  y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
  return y if w is None else y * w


def l2clip_np(x: np.ndarray, thr: float) -> np.ndarray:
  n = np.linalg.norm(x, axis=-1, keepdims=True)
  return x * np.minimum(thr / (n + 1e-6), 1.0)


def quant_bfp4_image(w: np.ndarray, group: int = 8) -> tuple[np.ndarray, np.ndarray, dict]:
  """Pack fp32 W [N, K] into BFP4_B weight image matching repack.py, returning (raw_u8, deq_W_f32, layout)."""
  w = np.asarray(w, dtype=np.float32)
  n, k = w.shape
  if n % 32: w = np.pad(w, ((0, 32 - n % 32), (0, 0))); n = w.shape[0]
  kt, nt = k // 32, n // 32
  wt = w.T.reshape(kt, 2, 16, nt, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(kt, nt, 4, 16, 16)
  exps = np.zeros((kt, nt, 4, 16), dtype=np.uint8)
  codes = np.zeros((kt, nt, 4, 16, 16), dtype=np.uint8)
  deq = np.zeros_like(wt)
  m = np.max(np.abs(wt), axis=-1, keepdims=True)
  nz = m > 0
  e = np.where(nz, np.floor(np.log2(np.where(nz, m, 1.0))).astype(np.int32) + 127, 0)
  exps[:] = e[..., 0].astype(np.uint8)
  scale = np.where(nz, np.exp2(e - 127 - 2).astype(np.float32), 1.0)
  mag = np.where(nz, np.clip(np.round(np.abs(wt) / scale), 0, 7).astype(np.uint8), 0)
  sgn = np.where((wt < 0) & (mag > 0), np.uint8(0x8), np.uint8(0))
  codes[:] = sgn | mag
  deq[:] = np.where(wt < 0, -1.0, 1.0) * mag.astype(np.float32) * scale
  packed = (codes[..., 0::2] & 0xF) | ((codes[..., 1::2] & 0xF) << 4)
  tiles = np.concatenate([exps.reshape(kt, nt, 64), packed.reshape(kt, nt, 512)], axis=-1)  # [kt, nt, 576]
  pitch = nt + (nt + 1) % 2
  img = np.zeros((kt // group, pitch, group, 576), dtype=np.uint8)
  img[:, :nt] = tiles.reshape(kt // group, group, nt, 576).swapaxes(1, 2)
  deq_w = deq.reshape(kt, nt, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(k, n).T
  return img.reshape(-1), deq_w, {"K": k, "N": n, "GROUP": group, "pitch": pitch, "format": "bfp4_b"}


class TestInklingCodeSize(unittest.TestCase):
  def test_fused_kernels_fit_one_code_bank(self):
    from examples import inkling_prefill as pf
    grid = (8, 9)
    kernels = (bh.trace(ink.k_mix_fused, grid=grid),
               bh.trace(ink.k_attn_mix_gate, grid=grid),
               bh.trace(ink.k_mlp_mix_router, grid=grid),
               bh.trace(pf.k_mix_p, grid=grid, panels=8),
               bh.trace(pf.k_attn_mix_gate_p, grid=grid, panels=8),
               bh.trace(pf.k_mlp_mix_router_p, grid=grid, panels=8))
    for kernel in kernels:
      with self.subTest(kernel=kernel.name):
        images, layout = bh.compiler.compile_with_layout(kernel)
        bh.fw.pack_kernel(images, ctrl_bytes=layout.ctrl_bytes)


@unittest.skipUnless(os.environ.get("BH_HW") == "1", "set BH_HW=1 to run on Blackhole silicon")
class TestInklingKernels(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))

  @classmethod
  def tearDownClass(cls):
    cls.dev.close()

  def test_embedding_and_rmsnorm(self):
    dev = self.dev
    rng = np.random.default_rng(1)
    vocab = 64
    w_f32 = rng.uniform(-1, 1, (vocab, ink.D)).astype(np.float32)
    w_bf16 = ink.f32_to_bf16(w_f32)
    gamma = rng.uniform(0.5, 1.5, ink.D).astype(np.float32)

    bw = dev.array(w_bf16, dtypes.bf16)
    bo = dev.zeros((1, ink.DT, 1024), dtypes.bf16)
    htab = dev.zeros((32, 16), dtypes.u32, host=True)
    dtab = dev.zeros((32, 16), dtypes.u32)
    htau = dev.zeros((1, 1024), dtypes.fp32, host=True)
    dtau = dev.zeros((1, 1024), dtypes.fp32)
    t = htab.numpy()
    active_rows = [0, 1, 5, 15, 16, 31]
    toks = [3, 17, 42, 0, 63, 7]
    for r, tok in zip(active_rows, toks):
      t[r, :4] = (r, 1, 0, tok)

    k_emb = dev.compile(ink.k_embedding, grid=(ink.DT,), panels=1, workers=ink.DT)
    k_emb(weights=bw, output=bo, host_table=htab, table=dtab, host_tau=htau, tau=dtau, use_tau=0).wait(5)

    got_emb = ink.bf16_to_f32(ink.untilize_panels(bo.numpy(), 1, ink.DT))
    ref_emb = np.zeros((32, ink.D), dtype=np.float32)
    for r, tok in zip(active_rows, toks):
      ref_emb[r] = ink.bf16_to_f32(w_bf16[tok])
    np.testing.assert_array_equal(got_emb, ref_emb)
    np.testing.assert_array_equal(dtab.numpy(), t)

    bg = dev.array(ink.bcast_vec_to_tiles(gamma, dtypes.fp32), dtypes.fp32)
    bn = dev.zeros((1, ink.DT, 1024), dtypes.fp32)
    k_rn = dev.compile(ink.k_embed_norm, grid=(1,))
    k_rn(cur=bo, gamma=bg, out=bn).wait(5)
    got_rn = ink.untilize_panels(bn.numpy(), 1, ink.DT)
    ref_rn = rms_np(ref_emb, gamma)
    for r in active_rows:
      np.testing.assert_allclose(got_rn[r], ref_rn[r], rtol=2e-3, atol=2e-3)

  def test_matmul_bfp4_and_x2(self):
    dev = self.dev
    rng = np.random.default_rng(2)
    panels = 1
    rows = panels * 32
    k, n, group = 512, 256, 8
    x_u16 = ink.f32_to_bf16(rng.uniform(-1, 1, (rows, k)).astype(np.float32))
    w_raw, w_deq, lay = quant_bfp4_image(rng.uniform(-1, 1, (n, k)).astype(np.float32), group=group)
    bx = dev.array(ink.tilize_panels(x_u16), dtypes.bf16)
    bw = dev.array(w_raw, dtypes.u8)
    bo = dev.zeros((panels, n // 32, 1024), dtypes.fp32)
    kern = dev.compile(ink.k_mm, grid=(10,), k0=k, k1=0, ksplit=1, n=n, group=group, pitch=lay["pitch"],
                       w_dtype=dtypes.bfp4, out_dtype=dtypes.fp32, workers=10)
    kern(x0=bx, x1=bx, weights=bw, out=bo).wait(5)
    got = ink.untilize_panels(bo.numpy(), panels, n // 32)
    ref = ink.bf16_to_f32(x_u16) @ w_deq.T
    np.testing.assert_allclose(got, ref, rtol=3e-2, atol=5e-2)

    # Test k_matmul_x2 (concatenated [x0 | x1] -> 64, BF16 weights -> BF16 out)
    x0_u16 = ink.f32_to_bf16(rng.uniform(-0.5, 0.5, (32, 256)).astype(np.float32))
    x1_u16 = ink.f32_to_bf16(rng.uniform(-0.5, 0.5, (32, 256)).astype(np.float32))
    w2_f32 = rng.uniform(-0.5, 0.5, (64, 512)).astype(np.float32)
    w2_img, lay2 = ink.bf16_weight_image(w2_f32, group=8)
    bx0, bx1 = dev.array(ink.tilize_panels(x0_u16), dtypes.bf16), dev.array(ink.tilize_panels(x1_u16), dtypes.bf16)
    bw2 = dev.array(w2_img.view(np.uint8), dtypes.u8)
    bo2 = dev.zeros((1, 2, 1024), dtypes.bf16)
    kern2 = dev.compile(ink.k_mm, grid=(10,), k0=256, k1=256, ksplit=1, n=64, group=8, pitch=lay2["pitch"],
                        w_dtype=dtypes.bf16, out_dtype=dtypes.bf16, workers=10)
    kern2(x0=bx0, x1=bx1, weights=bw2, out=bo2).wait(5)
    got2 = ink.bf16_to_f32(ink.untilize_panels(bo2.numpy(), 1, 2))
    ref2 = np.concatenate([ink.bf16_to_f32(x0_u16), ink.bf16_to_f32(x1_u16)], axis=1) @ w2_f32.T
    np.testing.assert_allclose(got2, ref2, rtol=3e-2, atol=3e-2)

  def test_mix_block_residual(self):
    dev = self.dev
    rng = np.random.default_rng(3)
    nb, nq = 3, 3
    blocks = rng.uniform(-1, 1, (nb, 32, ink.D)).astype(np.float32)
    cur = rng.uniform(-1, 1, (32, ink.D)).astype(np.float32)
    queries = rng.uniform(-1, 1, (nq, ink.D)).astype(np.float32)
    gamma = rng.uniform(0.5, 1.5, (nq, ink.D)).astype(np.float32)

    b_blk = dev.array(np.stack([ink.tilize_panels(blocks[j])[0] for j in range(nb)]), dtypes.fp32)
    b_cur = dev.array(ink.tilize_panels(cur), dtypes.fp32)
    b_q = dev.array(np.stack([ink.bcast_vec_to_tiles(queries[q], dtypes.fp32) for q in range(nq)]), dtypes.fp32)
    b_g = dev.array(np.stack([ink.bcast_vec_to_tiles(gamma[q], dtypes.fp32) for q in range(nq)]), dtypes.fp32)
    b_out = dev.zeros((nq, 1, ink.DT, 1024), dtypes.fp32)
    b_norm = dev.zeros((nq, 1, ink.DT, 1024), dtypes.bf16)

    model = object.__new__(ink.Inkling)
    model.dev, model.nw, model.blocks, model.x = dev, 128, b_blk, b_cur
    nstat = ink.mix_nstat(nb, nq, True)
    model.parts = dev.zeros((ink.DT * nstat, 1024), dtypes.fp32)
    model.stats = dev.zeros((nstat, 1024), dtypes.fp32)
    model.mix(nb, b_cur, b_q, nq=nq, out=b_out, gamma=b_g, normed=b_norm)

    out_np = b_out.numpy()
    norm_np = b_norm.numpy()
    for q in range(nq):
      got_o = ink.untilize_panels(out_np[q], 1, ink.DT)
      got_n = ink.bf16_to_f32(ink.untilize_panels(norm_np[q], 1, ink.DT))
      # Exact CPU reference per row
      s = np.stack([rms_np(blocks[j]) for j in range(nb)] + [rms_np(cur)], axis=0)  # [nv, 32, D]
      logits = np.einsum("d,nrd->rn", queries[q], s) / math.sqrt(ink.D)
      p = np.exp(logits - logits.max(-1, keepdims=True))
      p /= p.sum(-1, keepdims=True)
      ref_o = np.einsum("rn,nrd->rd", p, s)
      ref_n = rms_np(ref_o, gamma[q])
      np.testing.assert_allclose(got_o, ref_o, rtol=3e-3, atol=3e-3)
      np.testing.assert_allclose(got_n, ref_n, rtol=2e-2, atol=2e-2)

  def test_parallel_prefill_expert_plan(self):
    from examples import inkling_prefill as pf
    panels, workers = 8, 8
    max_pan = ink.EXPERTS + panels * ink.TOP_K
    rng = np.random.default_rng(17)
    # Include one expert for every token and leave most experts unused.
    selected = np.array([[0, *rng.choice(np.arange(1, 28), 7, replace=False)] for _ in range(32 * panels)], np.uint32)
    weights = rng.random(selected.shape, dtype=np.float32).view(np.uint32)
    routes = self.dev.array(np.concatenate((selected, weights), axis=1))
    plan = self.dev.zeros((pf.EXP_PLAN_BYTES // 4,), dtypes.u32)
    meta = self.dev.zeros((max_pan * 32, 2), dtypes.u32)
    scatter = self.dev.zeros(selected.shape, dtypes.u32)
    kernel = self.dev.compile(pf.k_moe_bucket_plan, grid=(workers,), panels=panels, max_pan=max_pan, workers=workers)
    for n in (256, 33, 1):
      table = np.zeros(16, np.uint32)
      table[4] = n
      kernel(sel_p=routes, table=self.dev.array(table), exp_plan=plan, pan_meta=meta, tok_scatter=scatter).wait(5)
      entries, slots, inverse = plan.numpy(), meta.numpy(), scatter.numpy()
      experts = np.unique(selected[:n])
      self.assertEqual(entries[0], len(experts))
      base = 0
      for i, expert in enumerate(experts):
        tok, k = np.where(selected[:n] == expert)
        count = (len(tok) + 31) // 32
        np.testing.assert_array_equal(entries[16 + i * 4:20 + i * 4], [expert, base, count, 0])
        ids = base * 32 + np.arange(len(tok))
        np.testing.assert_array_equal(inverse[tok, k], ids)
        np.testing.assert_array_equal(slots[ids, 0], tok)
        np.testing.assert_array_equal(slots[ids, 1], weights[tok, k])
        base += count
        pad = slots[ids[-1] + 1:base * 32]
        np.testing.assert_array_equal(pad[:, 0], 0xFFFF)
        np.testing.assert_array_equal(pad[:, 1], 0)
      self.assertEqual(entries[1], base)

  def test_prefill_mix_query_offset(self):
    from examples import inkling_prefill as pf
    rng, dev = np.random.default_rng(23), self.dev
    panels, nq, q0 = 2, 3, 2
    x, h = (rng.normal(size=(panels * 32, ink.D)).astype(np.float32) for _ in range(2))
    queries = rng.normal(size=(q0 + nq, ink.D)).astype(np.float32)
    shape = (q0 + nq, panels, ink.DT, 1024)
    out, norm = dev.zeros(shape, dtypes.fp32), dev.zeros(shape, dtypes.bf16)
    query_tiles = np.stack([ink.bcast_vec_to_tiles(v) for v in queries])
    dev.compile(pf.k_mix_p, grid=(8, 9), panels=panels)(
      nb=1, b0=0, nq=nq, q0=q0, flags=ink.MIX_OUT | ink.MIX_NORMED,
      blocks=dev.array(ink.tilize_panels(h)), cur=dev.array(ink.tilize_panels(x)), queries=dev.array(query_tiles),
      gamma=out, out=out, normed=norm).wait(5)
    raw, normalized = out.numpy(), norm.numpy()
    np.testing.assert_array_equal(raw[:q0], 0)
    src = np.stack((rms_np(h), rms_np(x)))
    for q in range(q0, q0 + nq):
      logits = np.einsum("d,nrd->rn", queries[q], src) / math.sqrt(ink.D)
      prob = np.exp(logits - logits.max(axis=1, keepdims=True))
      expected = np.einsum("rn,nrd->rd", prob / prob.sum(axis=1, keepdims=True), src)
      np.testing.assert_allclose(ink.untilize_panels(raw[q], panels, ink.DT), expected, rtol=3e-3, atol=3e-3)
      np.testing.assert_allclose(ink.bf16_to_f32(ink.untilize_panels(normalized[q], panels, ink.DT)),
                                 rms_np(expected), rtol=2e-2, atol=2e-2)

  def test_fused_message_offsets(self):
    from examples import inkling_prefill as pf
    dev, rng = self.dev, np.random.default_rng(31)
    panels, mi0 = 8, 2
    msgs = rng.uniform(-1, 1, (mi0 + 3, panels * 32, ink.D)).astype(np.float32)
    msg_tiles = np.stack([ink.tilize_panels(m) for m in msgs])
    down = np.zeros((64, 2 * ink.D), np.float32)
    down[0, 0] = 1
    gain = np.zeros((ink.D, 64), np.float32)
    gain[:, 0] = 0.5
    gate = ink.pack_gate_c(down, np.zeros_like(gain), gain)
    w = dev.array(np.stack([gate] * 3), dtypes.bf16)
    gamma = dev.array(ink.bcast_vec_to_tiles(np.ones(ink.D, np.float32)))
    for count, fn in ((1, ink.k_attn_mix_gate), (panels, pf.k_attn_mix_gate_p)):
      shape = (count, ink.DT, 1024)
      ones = dev.array(np.ones(shape, np.float32))
      buf = dev.array(np.ascontiguousarray(msg_tiles[:, :count]))
      out = dev.zeros((3, *shape), dtypes.bf16)
      if count == 1: kern = dev.compile(fn, grid=(8, 9))
      else: kern = dev.compile(fn, grid=(8, 9), panels=count)
      kern(nb=1, b0=0, nq=1, mi0=mi0, blocks=ones, cur=ones, queries=gamma, gamma=gamma, msgs=buf,
           msgn=dev.zeros(buf.shape, dtypes.bf16), gate_w=w, normed=out).wait(5)
      for gate_idx, tiles in enumerate(out.numpy()):
        expected = rms_np(1 + np.tanh(0.5) * msgs[mi0 + gate_idx, :count * 32])
        got = ink.bf16_to_f32(ink.untilize_panels(tiles, count, ink.DT))
        np.testing.assert_allclose(got, expected, rtol=0.012, atol=0.004)

  def test_message_gate(self):
    dev = self.dev
    rng = np.random.default_rng(4)
    # Message gate
    h = rng.uniform(-1, 1, (32, ink.D)).astype(np.float32)
    m = rng.uniform(-1, 1, (32, ink.D)).astype(np.float32)
    g = ink.f32_to_bf16(rng.normal(size=(32, 64)).astype(np.float32))
    w = rng.normal(0, 0.1, (2 * ink.D, 64)).astype(np.float32)
    weights, _ = ink.bf16_weight_image(w, group=2)
    f, a = np.split(ink.bf16_to_f32(g) @ ink.bf16_to_f32(ink.f32_to_bf16(w)).T, 2, axis=1)
    bo = dev.zeros((1, ink.DT, 1024), dtypes.fp32)
    dev.compile(ink.k_message_gate, grid=(ink.DT,))(
      g=dev.array(ink.tilize_panels(g), dtypes.bf16), weights=dev.array(weights.view(np.uint8), dtypes.u8),
      h=dev.array(ink.tilize_panels(h)), m=dev.array(ink.tilize_panels(m)), out=bo).wait(5)
    got = ink.untilize_panels(bo.numpy(), 1, ink.DT)
    ref = (1.0 - np.tanh(f)) * h + np.tanh(a) * m
    np.testing.assert_allclose(got, ref, rtol=5e-3, atol=5e-3)

if __name__ == "__main__":
  unittest.main()
