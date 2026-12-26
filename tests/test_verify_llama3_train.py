"""Formal verification of Llama 3 1B training kernels using tinygrad automatic differentiation (.backward()).

Every backward kernel saves forward intermediates (no recomputation!) and is verified purely against
forward-only `tinybh.Tensor` specs differentiated automatically by `.backward()` — zero hand-written
backward math in any reference!
"""

import unittest

from tinybh import (
  EQUAL,
  PROBED_OK,
  Buffer,
  Row,
  Tensor,
  Tile,
  bf16,
  check,
  cols,
  core,
  dram,
  dst,
  exp,
  f32,
  fold,
  fpu,
  grad_spec,
  jit,
  kernel,
  log,
  noc,
  pack,
  rows,
  rsqrt,
  sfpu,
  sigmoid,
  silu,
  sqrt,
  unpack,
  vjp_spec,
)

# ---- Forward-only Llama 3 Tensor specs (zero backward equations written by hand!) ----

def rmsnorm_spec(x: Tensor, gamma: Tensor, eps: float = 1e-5) -> Tensor:
  return x * ((x * x).mean(-1, keepdim=True) + eps).rsqrt() * gamma


def rope_spec(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
  half = x.shape[-1] // 2
  x0, x1 = x[..., :half], x[..., half:]
  return (x0 * cos - x1 * sin).cat(x0 * sin + x1 * cos, dim=-1)


def swiglu_mlp_spec(x: Tensor, wg: Tensor, wu: Tensor, wd: Tensor) -> Tensor:
  return ((x @ wg).silu() * (x @ wu)) @ wd


def adamw_spec(w: Tensor, g: Tensor, m: Tensor, v: Tensor, lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999,
               wd: float = 0.01, eps: float = 1e-8):
  m_new = b1 * m + (1.0 - b1) * g
  v_new = b2 * v + (1.0 - b2) * (g * g)
  w_new = w * (1.0 - lr * wd) - lr * m_new / (v_new.sqrt() + eps)
  return w_new, m_new, v_new


# ---- Reusable v4 Llama 3 Training Kernels (with saved forward intermediates!) ----

@kernel(cores=1)
def k_linear_fwd(x: Tile[bf16, 2, 4], w: Tile[bf16, 4, 2]):
  return noc.write(pack(fold(4, dst.zeros((2, 2)), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(w[k, :]))))))


@kernel(cores=1)
def k_linear_bwd_dx(dy: Tile[bf16, 2, 2], w: Tile[bf16, 4, 2]):
  # dx[m, k] = sum_n dy[m, n] * w[k, n] -> unpack.a(w[k, n], T=True) transposes each 16x16 face of w!
  return noc.write(pack(fold(2, dst.zeros((2, 4)), lambda n, a: fpu.mvmul(a, unpack.b(noc.read(dy[:, n])), unpack.a(noc.read(w[:, n]), T=True)))))


@kernel(cores=1)
def k_linear_bwd_dw(x: Tile[bf16, 2, 4], dy: Tile[bf16, 2, 2]):
  # dw[k, n] = sum_m x[m, k] * dy[m, n] -> unpack.b needs x^T, so transpose x in L1 via unpack.dst(..., T=True)!
  def step(m, acc):
    xt = pack(unpack.dst(noc.read(x[m, :]), T=True), dtype=bf16)
    return fpu.mvmul(acc, unpack.b(xt), unpack.a(noc.read(dy[m, :])))
  return noc.write(pack(fold(2, dst.zeros((4, 2)), step)))


@kernel(cores=1)
def k_rmsnorm_fwd(x: Tile[f32, 1, 4], gamma: Row[f32, 1, 4]):
  # Forward SAVES rstd (1x16 per-row tile, broadcast across cols) for backward — no recomputation!
  xv = unpack.dst(noc.read(x))
  g = unpack.dst(noc.read(gamma)).bcast(rows)
  ss = fold(4, dst.zeros((1,)), lambda f, a: a + sfpu.row_sum(unpack.dst(noc.read(x[0, f])) * unpack.dst(noc.read(x[0, f]))))
  rstd = rsqrt(ss * (1.0 / 64.0) + 1e-5)
  y = xv * rstd * g
  return noc.write(pack(y)), noc.write(pack(rstd))


@kernel(cores=1)
def k_rmsnorm_bwd(dy: Tile[f32, 1, 4], x: Tile[f32, 1, 4], rstd: Tile[f32, 1], gamma: Row[f32, 1, 4]):
  # Consumes SAVED rstd from forward pass (zero recomputation of rsqrt!)
  dyv = unpack.dst(noc.read(dy))
  xv = unpack.dst(noc.read(x))
  rs = unpack.dst(noc.read(rstd))
  g = unpack.dst(noc.read(gamma)).bcast(rows)
  dyg = dyv * g
  dot = fold(4, dst.zeros((1,)), lambda f, a: a + sfpu.row_sum(
    unpack.dst(noc.read(dy[0, f])) * unpack.dst(noc.read(gamma[0, f])).bcast(rows) * unpack.dst(noc.read(x[0, f]))
  )) * (1.0 / 64.0)
  dx = (dyg - xv * (rs * rs * dot)) * rs
  dg = sfpu.sum(dyv * xv * rs, over=rows)
  return noc.write(pack(dx)), noc.write(pack(dg))


@kernel(cores=1)
def k_rope_fwd(x: Tile[f32, 2], cos: Tile[f32, 1], sin: Tile[f32, 1]):
  x0, x1 = unpack.dst(noc.read(x[0])), unpack.dst(noc.read(x[1]))
  c, s = unpack.dst(noc.read(cos[0])), unpack.dst(noc.read(sin[0]))
  return noc.write(pack(dst.stack((x0 * c - x1 * s, x0 * s + x1 * c))))


@kernel(cores=1)
def k_rope_bwd(dy: Tile[f32, 2], cos: Tile[f32, 1], sin: Tile[f32, 1]):
  # Inverse rotation: (dy0*c + dy1*s, -dy0*s + dy1*c)
  d0, d1 = unpack.dst(noc.read(dy[0])), unpack.dst(noc.read(dy[1]))
  c, s = unpack.dst(noc.read(cos[0])), unpack.dst(noc.read(sin[0]))
  return noc.write(pack(dst.stack((d0 * c + d1 * s, d1 * c - d0 * s))))


@kernel(cores=1)
def k_swiglu_fwd(x: Tile[bf16, 1, 2], wg: Tile[bf16, 2, 2], wu: Tile[bf16, 2, 2], wd: Tile[bf16, 2, 2]):
  # Saves gate, up, and act for backward (no recomputation!)
  g = fold(2, dst.zeros((1, 2)), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(wg[k, :]))))
  u = fold(2, dst.zeros((1, 2)), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(wu[k, :]))))
  act = silu(g) * u
  act_bf16 = pack(act, dtype=bf16)
  out = fold(2, dst.zeros((1, 2)), lambda k, a: fpu.mvmul(a, unpack.b(act_bf16[0, k]), unpack.a(noc.read(wd[k, :]))))
  return noc.write(pack(out)), noc.write(pack(g)), noc.write(pack(u)), noc.write(pack(act))


@kernel(cores=1)
def k_swiglu_bwd_act(dout: Tile[bf16, 1, 2], gate: Tile[f32, 1, 2], up: Tile[f32, 1, 2], wd: Tile[bf16, 2, 2]):
  # Backward through W_down and SwiGLU using SAVED gate and up!
  dact = fold(2, dst.zeros((1, 2)), lambda n, a: fpu.mvmul(a, unpack.b(noc.read(dout[:, n])), unpack.a(noc.read(wd[:, n]), T=True)))
  g = unpack.dst(noc.read(gate))
  u = unpack.dst(noc.read(up))
  sg = sigmoid(g)
  # silu'(g) = sg * (1 + g * (1 - sg))
  dg = dact * u * (sg * (1.0 + g * (1.0 - sg)))
  du = dact * (g * sg)
  return noc.write(pack(dg, dtype=bf16)), noc.write(pack(du, dtype=bf16))


@kernel(cores=1)
def k_swiglu_bwd_proj(x: Tile[bf16, 1, 2], act: Tile[bf16, 1, 2], dout: Tile[bf16, 1, 2],
                      dg: Tile[bf16, 1, 2], du: Tile[bf16, 1, 2], wg: Tile[bf16, 2, 2], wu: Tile[bf16, 2, 2]):
  # dx = dg @ wg.T + du @ wu.T; dwg = x.T @ dg; dwu = x.T @ du; dwd = act.T @ dout
  dx = fold(2, dst.zeros((1, 2)), lambda n, a: fpu.mvmul(
    fpu.mvmul(a, unpack.b(noc.read(dg[:, n])), unpack.a(noc.read(wg[:, n]), T=True)),
    unpack.b(noc.read(du[:, n])), unpack.a(noc.read(wu[:, n]), T=True),
  ))
  xt = pack(unpack.dst(noc.read(x[0, :]), T=True), dtype=bf16)
  at = pack(unpack.dst(noc.read(act[0, :]), T=True), dtype=bf16)
  dwg = fpu.mvmul(dst.zeros((2, 2)), unpack.b(xt), unpack.a(noc.read(dg[0, :])))
  dwu = fpu.mvmul(dst.zeros((2, 2)), unpack.b(xt), unpack.a(noc.read(du[0, :])))
  dwd = fpu.mvmul(dst.zeros((2, 2)), unpack.b(at), unpack.a(noc.read(dout[0, :])))
  return noc.write(pack(dx)), noc.write(pack(dwg)), noc.write(pack(dwu)), noc.write(pack(dwd))


@kernel(cores=1)
def k_ce_loss_bwd(logits: Tile[f32, 1], target: Tile[f32, 1]):
  # Softmax cross-entropy over 16 rows x 16 vocab classes (supports any target distribution via row_sum(tgt)!):
  # loss = mean_r(-sum_v target[r, v] * log_softmax(logits[r])[v]), dlogits = (softmax(logits)*sum(target) - target) / 16
  z = unpack.dst(noc.read(logits))
  tgt = unpack.dst(noc.read(target))
  m = sfpu.row_max(z)
  e = exp(z - m)
  s = sfpu.row_sum(e)
  lsm = (z - m) - log(s)
  loss_per_row = sfpu.row_sum(tgt * (-lsm))
  loss_mean = sfpu.sum(loss_per_row, over=rows) * (1.0 / 16.0)
  dlogits = ((e / s) * sfpu.row_sum(tgt) - tgt) * (1.0 / 16.0)
  return noc.write(pack(loss_mean)), noc.write(pack(dlogits))


@kernel(cores=1)
def k_adamw_step(w: Tile[f32, 2, 2], g: Tile[f32, 2, 2], m: Tile[f32, 2, 2], v: Tile[f32, 2, 2]):
  wv, gv = unpack.dst(noc.read(w)), unpack.dst(noc.read(g))
  mv, vv = unpack.dst(noc.read(m)), unpack.dst(noc.read(v))
  m_new = mv * 0.9 + gv * 0.1
  v_new = vv * 0.999 + (gv * gv) * 0.001
  w_new = wv * (1.0 - 1e-3 * 0.01) - (m_new * 1e-3) / (sqrt(v_new) + 1e-8)
  return noc.write(pack(w_new)), noc.write(pack(m_new)), noc.write(pack(v_new))


class TestLlama3AutodiffVerification(unittest.TestCase):
  def test_linear_fwd_bwd_equal_to_tinygrad_backward(self):
    @jit
    def linear_vjp(dy, x, w):
      return k_linear_fwd(x, w), k_linear_bwd_dx(dy, w), k_linear_bwd_dw(x, dy)

    bdy, bx, bw = Buffer((2, 2), bf16), Buffer((2, 4), bf16), Buffer((4, 2), bf16)
    res = check(
      linear_vjp,
      vjp_spec(lambda x, w: x.cast(f32) @ w.cast(f32), return_out=True),
      bdy, bx, bw, narrow=True, probe=True, samples=4,
    )
    self.assertIn(res.verdict, (EQUAL, PROBED_OK))

    # Buggy backward forgetting T=True on W -> caught immediately!
    @kernel(cores=1)
    def k_linear_bwd_dx_buggy(dy: Tile[bf16, 2, 2], w: Tile[bf16, 4, 2]):
      return noc.write(pack(fold(2, dst.zeros((2, 4)), lambda n, a: fpu.mvmul(a, unpack.b(noc.read(dy[:, n])), unpack.a(noc.read(w[:, n]))))))

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(
        lambda dy, x, w: k_linear_bwd_dx_buggy(dy, w),
        vjp_spec(lambda x, w: x.cast(f32) @ w.cast(f32), wrt=(0,)),
        bdy, bx, bw, probe=True,
      )

  def test_rmsnorm_fwd_bwd_with_saved_rstd_matches_autodiff(self):
    @jit
    def rmsnorm_saved_vjp(dy, x, gamma):
      y, rstd = k_rmsnorm_fwd(x, gamma)
      dx, dg = k_rmsnorm_bwd(dy, x, rstd, gamma)
      return y, dx, dg

    bdy, bx, bg = Buffer((1, 4), f32), Buffer((1, 4), f32), Buffer((1, 4), f32, face=1)
    # Forward-only reference: zero manual RMSNorm backward formula!
    ref = vjp_spec(lambda x, g: rmsnorm_spec(x, g), return_out=True)
    res = check(rmsnorm_saved_vjp, ref, bdy, bx, bg, probe=True, samples=4)
    self.assertEqual(res.verdict, PROBED_OK)
    self.assertEqual(len(res.trace.kernels), 2)

    # Buggy RMSNorm backward dropping the dot-product correction term -> caught!
    @kernel(cores=1)
    def k_rmsnorm_bwd_buggy(dy: Tile[f32, 1, 4], x: Tile[f32, 1, 4], rstd: Tile[f32, 1], gamma: Row[f32, 1, 4]):
      dyv = unpack.dst(noc.read(dy))
      rs = unpack.dst(noc.read(rstd))
      g = unpack.dst(noc.read(gamma)).bcast(rows)
      return noc.write(pack(dyv * g * rs))  # bug: missing -x * rstd^2 * dot!

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(
        lambda dy, x, g: k_rmsnorm_bwd_buggy(dy, x, k_rmsnorm_fwd(x, g)[1], g),
        vjp_spec(lambda x, g: rmsnorm_spec(x, g), wrt=(0,)),
        bdy, bx, bg, probe=True, samples=4,
      )

  def test_rope_fwd_and_bwd_equal_to_autodiff(self):
    def rope_2face(x, c, s):
      # x: (2, 16, 16) -> 2 halves; c, s: (1, 16, 16)
      return rope_spec(x.permute(1, 0, 2).reshape(16, 32), c[0], s[0]).reshape(16, 2, 16).permute(1, 0, 2)

    bx = Buffer((2,), f32)
    bc, bs = Buffer((1,), f32), Buffer((1,), f32)
    res_fwd = check(k_rope_fwd, rope_2face, bx, bc, bs, probe=True, samples=4)
    self.assertIn(res_fwd.verdict, (EQUAL, PROBED_OK))

    # Backward verified purely against .backward() of rope_spec (catches sign-flip bugs!)
    bdy = Buffer((2,), f32)
    res_bwd = check(
      lambda dy, x, c, s: k_rope_bwd(dy, c, s),
      vjp_spec(rope_2face, wrt=(0,)),
      bdy, bx, bc, bs, probe=True, samples=4,
    )
    self.assertEqual(res_bwd.verdict, PROBED_OK)

    # Bug: using forward RoPE instead of inverse RoPE in backward -> caught!
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(
        lambda dy, x, c, s: k_rope_fwd(dy, c, s),
        vjp_spec(rope_2face, wrt=(0,)),
        bdy, bx, bc, bs, probe=True, samples=4,
      )

  def test_swiglu_mlp_fwd_bwd_saved_intermediates_matches_autodiff(self):
    @jit
    def swiglu_saved_vjp(dout, x, wg, wu, wd):
      out, g, u, act = k_swiglu_fwd(x, wg, wu, wd)
      dg, du = k_swiglu_bwd_act(dout, g, u, wd)
      # Convert saved f32 act to bf16 via a tiny pack kernel (or pass directly if bf16)
      dx, dwg, dwu, dwd = k_swiglu_bwd_proj(x, k_f32_to_bf16(act), dout, dg, du, wg, wu)
      return out, dx, dwg, dwu, dwd

    @kernel(cores=1)
    def k_f32_to_bf16(a: Tile[f32, 1, 2]):
      return noc.write(pack(unpack.dst(noc.read(a)), dtype=bf16))

    bdout, bx = Buffer((1, 2), bf16), Buffer((1, 2), bf16)
    bwg, bwu, bwd = Buffer((2, 2), bf16), Buffer((2, 2), bf16), Buffer((2, 2), bf16)
    ref = vjp_spec(lambda x, wg, wu, wd: swiglu_mlp_spec(x.cast(f32), wg.cast(f32), wu.cast(f32), wd.cast(f32)), return_out=True)
    res = check(swiglu_saved_vjp, ref, bdout, bx, bwg, bwu, bwd, narrow=True, probe=True, samples=4)
    self.assertEqual(res.verdict, PROBED_OK)
    self.assertEqual(len(res.trace.kernels), 4)

  def test_cross_entropy_loss_and_grad_matches_autodiff(self):
    def ce_loss_spec(logits: Tensor, target: Tensor) -> Tensor:
      return (-(logits.log_softmax(-1) * target).sum(-1)).mean()

    blogits, btgt = Buffer((1,), f32), Buffer((1,), f32)
    # Verify BOTH scalar loss (broadcast in row 0) AND dlogits against ce_loss_spec.backward()!
    def ref_ce(logits, target):
      logits.requires_grad = True
      loss = ce_loss_spec(logits[0], target[0])
      loss.backward()
      return loss.reshape(1, 1, 1).expand(1, 1, 16), logits.grad

    res = check(k_ce_loss_bwd, ref_ce, blogits, btgt, probe=True, samples=4)
    self.assertEqual(res.verdict, PROBED_OK)

  def test_full_llama3_train_step_with_saved_intermediates_and_adamw(self):
    """End-to-end Llama 3 SwiGLU + CE Loss + Backprop (saved intermediates) + AdamW verified purely by .backward()!"""
    @kernel(cores=1)
    def k_f32_to_bf16_12(a: Tile[f32, 1, 2]):
      return noc.write(pack(unpack.dst(noc.read(a)), dtype=bf16))

    @kernel(cores=1)
    def k_ce_loss_bwd_12(logits: Tile[f32, 1, 2], target: Tile[f32, 1, 2]):
      # 16 rows x 32 vocab classes (2 faces of 16)
      z0, z1 = unpack.dst(noc.read(logits[0, 0])), unpack.dst(noc.read(logits[0, 1]))
      t0, t1 = unpack.dst(noc.read(target[0, 0])), unpack.dst(noc.read(target[0, 1]))
      m = sfpu.maximum(sfpu.row_max(z0), sfpu.row_max(z1))
      e0, e1 = exp(z0 - m), exp(z1 - m)
      s = sfpu.row_sum(e0) + sfpu.row_sum(e1)
      ts = sfpu.row_sum(t0) + sfpu.row_sum(t1)
      ls = log(s)
      l0 = sfpu.row_sum(t0 * (-(z0 - m - ls)))
      l1 = sfpu.row_sum(t1 * (-(z1 - m - ls)))
      loss = sfpu.sum(l0 + l1, over=rows) * (1.0 / 16.0)
      d0 = ((e0 / s) * ts - t0) * (1.0 / 16.0)
      d1 = ((e1 / s) * ts - t1) * (1.0 / 16.0)
      out_d = dram.alloc((1, 2), bf16)
      out_d[0, 0] = pack(d0, dtype=bf16)
      out_d[0, 1] = pack(d1, dtype=bf16)
      return noc.write(pack(loss)), out_d

    @jit
    def llama3_train_step(x, target, wg, wu, wd, m_wd, v_wd, wd_f32):
      # Forward (saves g, u, act in DRAM!)
      logits, g, u, act = k_swiglu_fwd(x, wg, wu, wd)
      # Loss + dlogits
      loss, dlogits = k_ce_loss_bwd_12(logits, target)
      # Backward (consumes saved g, u, act!)
      dg, du = k_swiglu_bwd_act(dlogits, g, u, wd)
      dx, dwg, dwu, dwd = k_swiglu_bwd_proj(x, k_f32_to_bf16_12(act), dlogits, dg, du, wg, wu)
      # AdamW step on W_down master weight!
      wd_new, m_new, v_new = k_adamw_step(wd_f32, dwd, m_wd, v_wd)
      return loss, dx, dwg, dwu, dwd, wd_new, m_new, v_new

    # Pure forward-only spec + tinygrad .backward() + AdamW!
    def ref_train_step(x, target, wg, wu, wd, m_wd, v_wd, wd_f32):
      xf, wgf, wuf, wdf = x.cast(f32), wg.cast(f32), wu.cast(f32), wd.cast(f32)
      for t in (xf, wgf, wuf, wdf):
        t.requires_grad = True
      logits = swiglu_mlp_spec(xf, wgf, wuf, wdf)
      loss = (-(logits.log_softmax(-1) * target).sum(-1)).mean()
      loss.backward()
      wd_new, m_new, v_new = adamw_spec(wd_f32, wdf.grad, m_wd, v_wd)
      return loss.reshape(1, 1, 1).expand(1, 1, 16), xf.grad, wgf.grad, wuf.grad, wdf.grad, wd_new, m_new, v_new

    bx, btgt = Buffer((1, 2), bf16), Buffer((1, 2), f32)
    bwg, bwu, bwd = Buffer((2, 2), bf16), Buffer((2, 2), bf16), Buffer((2, 2), bf16)
    bm, bv, bwf = Buffer((2, 2), f32), Buffer((2, 2), f32), Buffer((2, 2), f32)

    import numpy as np
    rng = np.random.default_rng(42)
    tgt_np = np.zeros((16, 32), dtype=np.float32)
    tgt_np[np.arange(16), rng.integers(0, 32, size=16)] = 1.0
    train_data = (
      rng.standard_normal((16, 32)).astype(np.float32) * 0.5,
      tgt_np,
      rng.standard_normal((32, 32)).astype(np.float32) * 0.3,
      rng.standard_normal((32, 32)).astype(np.float32) * 0.3,
      rng.standard_normal((32, 32)).astype(np.float32) * 0.3,
      rng.standard_normal((32, 32)).astype(np.float32) * 0.1,
      rng.uniform(0.01, 1.0, size=(32, 32)).astype(np.float32),  # AdamW second moment v >= 0
      rng.standard_normal((32, 32)).astype(np.float32) * 0.3,
    )

    res = check(llama3_train_step, ref_train_step, bx, btgt, bwg, bwu, bwd, bm, bv, bwf, narrow=True, probe=True, samples=4, data=train_data)
    self.assertEqual(res.verdict, PROBED_OK)
    self.assertEqual(len(res.trace.kernels), 6)

    # Also verify AdamW kernel separately!
    res_opt = check(k_adamw_step, lambda w, g, m, v: adamw_spec(w, g, m, v), probe=True, data=train_data[4:8])
    self.assertIn(res_opt.verdict, (EQUAL, PROBED_OK))


if __name__ == "__main__":
  unittest.main()
