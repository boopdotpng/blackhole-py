"""CPU tests for Inkling tensor parallelism: weight shards against slices of the original matrices, and TP2 kernels compile."""
import unittest
import numpy as np
import tinybh as bh
from tinybh import dtypes
from examples import inkling as ink
from examples import inkling_prefill as pf
from examples import inkling_tp as tpm

HT, H, KV = ink.HT, ink.H, ink.KV


def unpack_bf16(img: np.ndarray, lay: dict) -> np.ndarray:
  """Inverse of ink.bf16_weight_image: image -> fp32 W [N, K]."""
  kt, nt, g = lay["K"] // 32, lay["N"] // 32, lay["GROUP"]
  t = np.asarray(img).view(np.uint16).reshape(kt // g, lay["pitch"], g, 1024)[:, :nt]      # [kg, nt, g, 1024]
  t = t.swapaxes(1, 2).reshape(kt, nt, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(kt * 32, nt * 32)
  return ink.bf16_to_f32(t).T


def bf16_image(w: np.ndarray, group: int = 8):
  img, lay = ink.bf16_weight_image(w, group)
  return img.view(np.uint8), lay


def opaque_image(kt: int, nt: int, group: int, tb: int) -> tuple[np.ndarray, dict]:
  """Block-format-agnostic image whose tile (k, n) bytes encode (k, n), for checking tile order only."""
  pitch = nt + (nt + 1) % 2
  img = np.zeros((kt // group, pitch, group, tb), np.uint8)
  for k in range(kt):
    for n in range(nt):
      img[k // group, n, k % group, :4] = (k, n, 0xA5, 0x5A)
  fmt = {576: "bfp4_b", 1088: "bfp8_b"}[tb]
  return img.reshape(-1), {"K": kt * 32, "N": nt * 32, "GROUP": group, "pitch": pitch, "format": fmt}


def opaque_tiles(img: np.ndarray, lay: dict) -> np.ndarray:
  """(k, n) id of every tile of an opaque image, as [kt, nt, 2]."""
  tb = ink.TILE_BYTES[ink.FMT_FROM_LAYOUT[lay["format"]]]
  kt, nt, g = lay["K"] // 32, lay["N"] // 32, lay["GROUP"]
  t = img.reshape(kt // g, lay["pitch"], g, tb)[:, :nt, :, :2]
  return t.swapaxes(1, 2).reshape(kt, nt, 2)


class TestInklingTPShards(unittest.TestCase):
  def setUp(self):
    self.rng = np.random.default_rng(0)

  def test_q_shard_heads_gate_rv_and_sink(self):
    nt = 2 * H * HT + H // 2 + 1
    w = self.rng.standard_normal((nt * 32, 256)).astype(np.float32)
    img, lay = bf16_image(w)
    full = unpack_bf16(img, lay)
    for r in range(2):
      simg, sl = tpm.shard_q(img, lay, r)
      got = unpack_bf16(simg, sl)
      nh, h0 = H // 2, r * H // 2
      self.assertEqual(sl["N"] // 32, 2 * nh * HT + nh // 2 + 1)
      q = full[h0 * HT * 32:(h0 + nh) * HT * 32]
      gate = full[(H + h0) * HT * 32:(H + h0 + nh) * HT * 32]
      rv0 = 2 * H * HT
      rv = full[(rv0 + h0 // 2) * 32:(rv0 + (h0 + nh) // 2) * 32]
      sink = full[(rv0 + H // 2) * 32:(rv0 + H // 2 + 1) * 32]
      perm = list(range(h0, h0 + nh)) + [c for c in range(32) if not h0 <= c < h0 + nh]
      np.testing.assert_array_equal(got[:nh * HT * 32], q)
      np.testing.assert_array_equal(got[nh * HT * 32:2 * nh * HT * 32], gate)
      np.testing.assert_array_equal(got[2 * nh * HT * 32:(2 * nh * HT + nh // 2) * 32], rv)
      np.testing.assert_array_equal(got[-32:], sink[perm])       # local head h at sink column h

  def test_kv_shard_heads_and_dyn_tile(self):
    nt = KV * HT
    w = self.rng.standard_normal(((nt + 1) * 32, 256)).astype(np.float32)   # the dyn tile lives in the pitch pad
    img, lay = bf16_image(w)
    self.assertEqual(lay["pitch"], nt + 1)
    lay = dict(lay, N=nt * 32)                                           # what layout.json says
    full = unpack_bf16(img, dict(lay, N=(nt + 1) * 32))
    for r in range(2):
      simg, sl = tpm.shard_kv(img, lay, r)
      nkv = KV // 2
      got = unpack_bf16(simg, dict(sl, N=(nkv * HT + 1) * 32))
      np.testing.assert_array_equal(got[:nkv * HT * 32], full[r * nkv * HT * 32:(r + 1) * nkv * HT * 32])
      dyn = full[nt * 32:]
      own = list(range(r * nkv * 4, (r + 1) * nkv * 4))
      np.testing.assert_array_equal(got[nkv * HT * 32:], dyn[own + [c for c in range(32) if c not in own]])

  def test_o_shard_is_this_ranks_head_rows(self):
    w = self.rng.standard_normal((64, H * HT * 32)).astype(np.float32)
    img, lay = bf16_image(w)
    full = unpack_bf16(img, lay)
    for r in range(2):
      simg, sl = tpm.shard_o(img, lay, r)
      k = H * HT * 32 // 2
      np.testing.assert_array_equal(unpack_bf16(simg, sl), full[:, r * k:(r + 1) * k])
      self.assertEqual(sl["GROUP"], lay["GROUP"])

  def test_expert_shards_tile_order(self):
    it, DT = ink.INTER_T, ink.DT
    for tb in (576, 1088):
      w13, l13 = opaque_image(DT, 2 * it, 8, tb)
      w2, l2 = opaque_image(it, DT, 4, tb)
      for r in range(2):
        s13, sl13 = tpm.shard_w13(w13, l13, r)
        ids = opaque_tiles(s13, sl13)
        want_n = [*range(r * it // 2, (r + 1) * it // 2), *range(it + r * it // 2, it + (r + 1) * it // 2)]
        np.testing.assert_array_equal(ids[..., 1], np.broadcast_to(np.array(want_n), (DT, it)))
        np.testing.assert_array_equal(ids[..., 0], np.broadcast_to(np.arange(DT)[:, None], (DT, it)))
        s2, sl2 = tpm.shard_w2(w2, l2, r)
        self.assertEqual((sl2["GROUP"], sl2["K"] // 32), (tpm.W2_GROUP, it // 2))
        ids = opaque_tiles(s2, sl2)
        np.testing.assert_array_equal(ids[..., 0], np.broadcast_to(np.arange(r * it // 2, (r + 1) * it // 2)[:, None], (it // 2, DT)))
        np.testing.assert_array_equal(ids[..., 1], np.broadcast_to(np.arange(DT), (it // 2, DT)))

  def test_head_columns_cover_vocab_once(self):
    for nt in (6252, 6253, 7):
      cols = [c for r in range(2) for c in tpm.head_cols(nt, r)]
      self.assertEqual(cols, list(range(nt)))


class TestInklingTPCompile(unittest.TestCase):
  """Every kernel the TP2 graphs launch traces and compiles; exactly the row-parallel ones talk to the peer card."""
  def test_tp2_kernels_compile(self):
    W, bf, b8 = 138, dtypes.bf16, dtypes.bfp8
    nh, nkv, it = H // 2, KV // 2, ink.INTER_T // 2
    qn, nk, P = 2 * nh * HT + nh // 2 + 1, nkv * HT + 1, 8
    cases = [
      (ink.k_qkv_project, (W,), dict(nh=nh, kv_tiles=nk, q_pitch=qn, kv_pitch=nk, group=8, w_dtype=bf, workers=W,
                                     shared_x=False, x_stride=ink.SMALL_BF16_STRIDE, tile_rows=4), False),
      (ink.k_q_headnorm, (W,), dict(k0=2304, n=qn * 32, group=8, pitch=qn, w_dtype=bf, workers=W, fid=4, nh=nh), False),
      (ink.k_kv_fused, (W,), dict(k0=2304, group=8, pitch=nk, w_dtype=bf, workers=W, fid=4, nkv=nkv), False),
      (ink.k_attention_fused, (W,), dict(sink_tile=qn - 1, gate_t0=nh * HT, workers=W, nkv=nkv), False),
      (ink.k_mm_conv_res, (80,), dict(k0=1536, n=2304, group=8, pitch=73, w_dtype=bf, norm=0.4, workers=80, fid=4, tp=2), True),
      (ink.k_mm_conv_res, (80,), dict(k0=1536, n=2304, group=8, pitch=73, w_dtype=bf, norm=0.4, workers=80, fid=4, tp=2,
                                      grouped_tp=True, x_stride=ink.SMALL_BF16_STRIDE, tile_rows=4), True),
      (ink.k_moe_w13, (W,), dict(e_stride=1 << 20, pitch=2 * it + 1, group=8, w_dtype=b8, workers=W, inter_t=it), False),
      (ink.k_moe_w2_conv_res, (W,), dict(e_stride=1 << 20, pitch=73, group=tpm.W2_GROUP, w_dtype=b8, workers=W, norm=0.4,
                                         inter_t=it, tp=2), True),
      (pf.k_q_headnorm_p, (W,), dict(panels=P, pb=8, k0=2304, n=qn * 32, group=8, pitch=qn, w_dtype=bf, workers=W, fid=4, nh=nh), False),
      (pf.k_kv_fused_p, (pf.kv_prefill_grid(nkv, 3)[1],), dict(panels=P, pb=8, k0=2304, group=8, pitch=nk, w_dtype=bf, fid=4, nkv=nkv), False),
      (pf.k_attention_prefill, (W,), dict(panels=P, workers=W, nkv=nkv), False),
      (pf.k_o_conv_res_p, (80,), dict(panels=P, pb=8, k0=1536, n=2304, group=8, pitch=73, w_dtype=bf, norm=0.4, workers=80,
                                      fid=4, tp=2), True),
      (pf.k_moe_w13_prefill, (W,), dict(e_stride=1 << 20, pitch=2 * it + 1, group=8, w_dtype=b8, max_pan=192, workers=W,
                                        inter_t=it), False),
      (pf.k_moe_w2_prefill, (W,), dict(e_stride=1 << 20, pitch=73, group=tpm.W2_GROUP, w_dtype=b8, max_pan=192, workers=W,
                                       inter_t=it), False),
      (pf.k_moe_scatter_conv_res, (ink.DT,), dict(panels=P, max_pan=192, norm=0.4, workers=ink.DT, tp=2), True),
    ]
    for fn, grid, consts, remote in cases:
      with self.subTest(kernel=fn.__name__):
        images, layout = bh.compiler.compile_with_layout(bh.trace(fn, grid=grid, **consts))
        bh.fw.pack_kernel(images, ctrl_bytes=layout.ctrl_bytes)
        self.assertEqual(layout.uses_remote_device, remote)


if __name__ == "__main__":
  unittest.main()
