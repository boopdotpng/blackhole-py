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
  cond,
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
  lane,
  log,
  loop,
  lower_spec,
  noc,
  on,
  pack,
  param,
  rows,
  rsqrt,
  sfpu,
  sigmoid,
  silu,
  sqrt,
  unpack,
  vjp_spec,
  where,
)
from tinygrad import Ops
from examples.models import llama3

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


# ---- Additional v4 Llama 3 Training Kernels (Causal GQA, Batch-Split Gather dW, Full Block) ----

def _row_idx_dst():
  """Exact 16x16 tile row index (0..15) in FP32 Dst via transpose of col = (lane() & 15)."""
  col = sfpu.map(lambda _: (lane() & 15).cast(f32), dst.zeros(()))
  return unpack.dst(pack(col, dtype=bf16), T=True)


GQA_HQ, GQA_HKV, GQA_ST, GQA_HDT = 4, 2, 2, 2
GQA_GRP = GQA_HQ // GQA_HKV
GQA_SCALE = (GQA_HDT * 16) ** -0.5


@kernel(cores=GQA_HQ)
def k_causal_gqa_fwd(
  q: Tile[bf16, GQA_HQ, GQA_ST, GQA_HDT],
  k: Tile[bf16, GQA_HKV, GQA_ST, GQA_HDT],
  v: Tile[bf16, GQA_HKV, GQA_ST, GQA_HDT],
):
  """Multi-tile causal GQA forward with online softmax, saving LSE for backward."""
  out = dram.alloc((GQA_HQ, GQA_ST, GQA_HDT), bf16)
  lse = dram.alloc((GQA_HQ, GQA_ST), f32)
  h = core.id
  hk = h // GQA_GRP
  row_idx = _row_idx_dst()
  for qt in loop(GQA_ST):
    qv = noc.read(q[h, qt])

    def step(kt, m, l, o):
      def active():
        kv = noc.read(k[hk, kt])
        dot = fold(GQA_HDT, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(qv[d]), unpack.a(kv[d], T=True)))
        s = dot * GQA_SCALE
        s_m = cond(kt == qt, lambda: sfpu.map(lambda sv, r: where(r >= (lane() & 15).cast(f32), sv, -1e30), s, row_idx), lambda: s)
        peak = sfpu.maximum(m, sfpu.row_max(s_m))
        alpha = exp(m - peak)
        p_raw = exp(s_m - peak)
        p = cond(kt == qt, lambda: sfpu.map(lambda pv, r: where(r >= (lane() & 15).cast(f32), pv, 0.0), p_raw, row_idx), lambda: p_raw)
        l_next = l * alpha + sfpu.row_sum(p)
        o_next = fpu.mvmul(o * alpha, unpack.b(pack(p, dtype=bf16)), unpack.a(noc.read(v[hk, kt])))
        return peak, l_next, o_next

      return cond(kt <= qt, active, lambda: (m, l, o))

    m, l, o = fold(GQA_ST, (dst.zeros(()) + (-1e30), dst.zeros(()), dst.zeros((GQA_HDT,))), step)
    out[h, qt] = pack(o / l, dtype=bf16)
    lse[h, qt] = pack(m + log(l))
  return out, lse


@kernel(cores=GQA_HQ)
def k_causal_gqa_bwd_dq(
  q: Tile[bf16, GQA_HQ, GQA_ST, GQA_HDT],
  k: Tile[bf16, GQA_HKV, GQA_ST, GQA_HDT],
  v: Tile[bf16, GQA_HKV, GQA_ST, GQA_HDT],
  o: Tile[bf16, GQA_HQ, GQA_ST, GQA_HDT],
  do: Tile[bf16, GQA_HQ, GQA_ST, GQA_HDT],
  lse: Tile[f32, GQA_HQ, GQA_ST],
):
  """Causal GQA backward pass for D = row_sum(dO * O) and dQ using saved O and LSE."""
  dq_out = dram.alloc((GQA_HQ, GQA_ST, GQA_HDT), f32)
  delta_out = dram.alloc((GQA_HQ, GQA_ST), f32)
  h = core.id
  hk = h // GQA_GRP
  row_idx = _row_idx_dst()
  for qt in loop(GQA_ST):
    qv = noc.read(q[h, qt])
    dov = noc.read(do[h, qt])
    ov = noc.read(o[h, qt])
    lv = unpack.dst(noc.read(lse[h, qt]))
    d_row = fold(GQA_HDT, dst.zeros(()), lambda d, a: a + sfpu.row_sum(unpack.dst(dov[d]) * unpack.dst(ov[d])))
    delta_out[h, qt] = pack(d_row)

    def step(kt, dq):
      def active():
        kv = noc.read(k[hk, kt])
        vv = noc.read(v[hk, kt])
        s = fold(GQA_HDT, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(qv[d]), unpack.a(kv[d], T=True))) * GQA_SCALE
        p_raw = exp(s - lv)
        p = cond(kt == qt, lambda: sfpu.map(lambda pv, r: where(r >= (lane() & 15).cast(f32), pv, 0.0), p_raw, row_idx), lambda: p_raw)
        dp = fold(GQA_HDT, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(dov[d]), unpack.a(vv[d], T=True)))
        ds = p * (dp - d_row) * GQA_SCALE
        return fpu.mvmul(dq, unpack.b(pack(ds, dtype=bf16)), unpack.a(kv))

      return cond(kt <= qt, active, lambda: dq)

    dq_out[h, qt] = pack(fold(GQA_ST, dst.zeros((GQA_HDT,)), step))
  return dq_out, delta_out


@kernel(cores=GQA_HKV)
def k_causal_gqa_bwd_dkv(
  q: Tile[bf16, GQA_HQ, GQA_ST, GQA_HDT],
  k: Tile[bf16, GQA_HKV, GQA_ST, GQA_HDT],
  v: Tile[bf16, GQA_HKV, GQA_ST, GQA_HDT],
  do: Tile[bf16, GQA_HQ, GQA_ST, GQA_HDT],
  lse: Tile[f32, GQA_HQ, GQA_ST],
  delta: Tile[f32, GQA_HQ, GQA_ST],
):
  """Causal GQA backward pass accumulating dK and dV across each KV head's query group."""
  dk_out = dram.alloc((GQA_HKV, GQA_ST, GQA_HDT), f32)
  dv_out = dram.alloc((GQA_HKV, GQA_ST, GQA_HDT), f32)
  hk = core.id
  row_idx = _row_idx_dst()
  for kt in loop(GQA_ST):
    kv = noc.read(k[hk, kt])
    vv = noc.read(v[hk, kt])

    def head_step(g, dk, dv):
      h = hk * GQA_GRP + g

      def q_step(qt, dk_i, dv_i):
        def active():
          qv = noc.read(q[h, qt])
          dov = noc.read(do[h, qt])
          lv = unpack.dst(noc.read(lse[h, qt]))
          d_row = unpack.dst(noc.read(delta[h, qt]))
          s = fold(GQA_HDT, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(qv[d]), unpack.a(kv[d], T=True))) * GQA_SCALE
          p_raw = exp(s - lv)
          p = cond(kt == qt, lambda: sfpu.map(lambda pv, r: where(r >= (lane() & 15).cast(f32), pv, 0.0), p_raw, row_idx), lambda: p_raw)
          dp = fold(GQA_HDT, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(dov[d]), unpack.a(vv[d], T=True)))
          ds = p * (dp - d_row) * GQA_SCALE
          pt = pack(unpack.dst(pack(p, dtype=bf16), T=True), dtype=bf16)
          dst_t = pack(unpack.dst(pack(ds, dtype=bf16), T=True), dtype=bf16)
          return fpu.mvmul(dk_i, unpack.b(dst_t), unpack.a(qv)), fpu.mvmul(dv_i, unpack.b(pt), unpack.a(dov))

        return cond(kt <= qt, active, lambda: (dk_i, dv_i))

      return fold(GQA_ST, (dk, dv), q_step)

    dk, dv = fold(GQA_GRP, (dst.zeros((GQA_HDT,)), dst.zeros((GQA_HDT,))), head_step)
    dk_out[hk, kt] = pack(dk)
    dv_out[hk, kt] = pack(dv)
  return dk_out, dv_out


@kernel(cores=40)
def k_batch_split_dw(x: Tile[bf16, 4, 2], dy: Tile[bf16, 4, 10]):
  """40-core batch/seq-split dW = X^T @ dY reduction via noc.gather across 4 batch cores x 10 N-cols."""
  dw = dram.alloc((2, 10), f32)
  xt = pack(unpack.dst(noc.read(x[core.x, :]), T=True), dtype=bf16)
  part = pack(fpu.mvmul(dst.zeros((2,)), unpack.b(xt), unpack.a(noc.read(dy[core.x, core.y]))))
  g = noc.gather(part, root=(0, core.y), at=core.x, count=4)
  with on(core.x == 0):
    for k in loop(2):
      tot = fold(4, dst.zeros(()), lambda b, acc: acc + unpack.dst(g[b, k]))
      noc.write(pack(tot), to=dw[k, core.y])
  return dw


# ---- Full Llama 3 Transformer Block Kernels (T=16, D=64, H=2, KV=1, HD=32, F=64) ----

BLK_SCALE = 32.0 ** -0.5


@kernel(cores=1)
def k_blk_rmsnorm_fwd(x: Tile[f32, 1, 4], gamma: Row[f32, 1, 4]):
  ss = fold(4, dst.zeros((1,)), lambda f, a: a + sfpu.row_sum(unpack.dst(noc.read(x[0, f])) * unpack.dst(noc.read(x[0, f]))))
  rstd = rsqrt(ss * (1.0 / 64.0) + 1e-5)
  xr = pack(unpack.dst(noc.read(x)) * rstd)
  y = unpack.dst(xr) * unpack.dst(noc.read(gamma)).bcast(rows)
  return noc.write(pack(y, dtype=bf16)), noc.write(pack(rstd))


@kernel(cores=1)
def k_blk_rmsnorm_bwd_add(
  dy: Tile[f32, 1, 4], x: Tile[f32, 1, 4], rstd: Tile[f32, 1], gamma: Row[f32, 1, 4], res_grad: Tile[f32, 1, 4],
):
  rs = unpack.dst(noc.read(rstd))
  dot = fold(4, dst.zeros((1,)), lambda f, a: a + sfpu.row_sum(
    unpack.dst(noc.read(dy[0, f])) * unpack.dst(noc.read(gamma[0, f])).bcast(rows) * unpack.dst(noc.read(x[0, f]))
  )) * (1.0 / 64.0)
  dyg_l1 = pack(unpack.dst(noc.read(dy)) * unpack.dst(noc.read(gamma)).bcast(rows))
  corr_l1 = pack(unpack.dst(noc.read(x)) * (rs * rs * dot))
  dx_l1 = pack((unpack.dst(dyg_l1) - unpack.dst(corr_l1)) * rs)
  dx_v = unpack.dst(dx_l1) + unpack.dst(noc.read(res_grad))
  dg = sfpu.sum(unpack.dst(noc.read(dy)) * unpack.dst(noc.read(x)) * rs, over=rows)
  return noc.write(pack(dx_v)), noc.write(pack(dx_v, dtype=bf16)), noc.write(pack(dg))


@kernel(cores=1)
def k_blk_lin_44_fwd(x: Tile[bf16, 1, 4], w: Tile[bf16, 4, 4]):
  return noc.write(pack(fold(4, dst.zeros((1, 4)), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(w[k, :])))), dtype=bf16))


@kernel(cores=1)
def k_blk_lin_44_f32_fwd(x: Tile[bf16, 1, 4], w: Tile[bf16, 4, 4]):
  return noc.write(pack(fold(4, dst.zeros((1, 4)), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(w[k, :]))))))


@kernel(cores=1)
def k_blk_lin_44_res_fwd(x: Tile[bf16, 1, 4], w: Tile[bf16, 4, 4], res: Tile[f32, 1, 4]):
  y = fold(4, dst.zeros((1, 4)), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(w[k, :]))))
  return noc.write(pack(y + unpack.dst(noc.read(res))))


@kernel(cores=1)
def k_blk_lin_42_fwd(x: Tile[bf16, 1, 4], w: Tile[bf16, 4, 2]):
  return noc.write(pack(fold(4, dst.zeros((1, 2)), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(w[k, :])))), dtype=bf16))


@kernel(cores=1)
def k_blk_lin_44_bwd_dx(dy: Tile[bf16, 1, 4], w: Tile[bf16, 4, 4]):
  return noc.write(pack(fold(4, dst.zeros((1, 4)), lambda n, a: fpu.mvmul(a, unpack.b(noc.read(dy[:, n])), unpack.a(noc.read(w[:, n]), T=True))), dtype=bf16))


@kernel(cores=1)
def k_blk_lin_44_bwd_dw(x: Tile[bf16, 1, 4], dy: Tile[bf16, 1, 4]):
  dw = dram.alloc((4, 4), f32)
  dy_l1 = noc.read(dy[0, :])
  for k in loop(4):
    xt = pack(unpack.dst(noc.read(x[0, k]), T=True), dtype=bf16)
    dw[k, :] = pack(fpu.mvmul(dst.zeros((4,)), unpack.b(xt), unpack.a(dy_l1)))
  return dw


@kernel(cores=1)
def k_blk_lin_42_bwd_dw(x: Tile[bf16, 1, 4], dy: Tile[bf16, 1, 2]):
  dw = dram.alloc((4, 2), f32)
  dy_l1 = noc.read(dy[0, :])
  for k in loop(4):
    xt = pack(unpack.dst(noc.read(x[0, k]), T=True), dtype=bf16)
    dw[k, :] = pack(fpu.mvmul(dst.zeros((2,)), unpack.b(xt), unpack.a(dy_l1)))
  return dw


@kernel(cores=1)
def k_blk_lin_sum2_bwd_dx(dg: Tile[bf16, 1, 4], wg: Tile[bf16, 4, 4], du: Tile[bf16, 1, 4], wu: Tile[bf16, 4, 4]):
  dx = fold(4, dst.zeros((1, 4)), lambda n, a: fpu.mvmul(
    fpu.mvmul(a, unpack.b(noc.read(dg[:, n])), unpack.a(noc.read(wg[:, n]), T=True)),
    unpack.b(noc.read(du[:, n])), unpack.a(noc.read(wu[:, n]), T=True),
  ))
  return noc.write(pack(dx))


@kernel(cores=1)
def k_blk_lin_sum3_bwd_dx(
  dq: Tile[bf16, 1, 4], wq: Tile[bf16, 4, 4],
  dk: Tile[bf16, 1, 2], wk: Tile[bf16, 4, 2],
  dv: Tile[bf16, 1, 2], wv: Tile[bf16, 4, 2],
):
  a_q = fold(4, dst.zeros((1, 4)), lambda n, a: fpu.mvmul(a, unpack.b(noc.read(dq[:, n])), unpack.a(noc.read(wq[:, n]), T=True)))
  a_qkv = fold(2, a_q, lambda n, a: fpu.mvmul(
    fpu.mvmul(a, unpack.b(noc.read(dk[:, n])), unpack.a(noc.read(wk[:, n]), T=True)),
    unpack.b(noc.read(dv[:, n])), unpack.a(noc.read(wv[:, n]), T=True),
  ))
  return noc.write(pack(a_qkv))


@kernel(cores=1)
def k_blk_rope_2h_fwd(x: Tile[bf16, 1, 4], cos: Tile[f32, 1], sin: Tile[f32, 1]):
  out = dram.alloc((1, 4), bf16)
  c, s = unpack.dst(noc.read(cos[0])), unpack.dst(noc.read(sin[0]))
  x0, x1 = unpack.dst(noc.read(x[0, 0])), unpack.dst(noc.read(x[0, 1]))
  y0, y1 = pack(x0 * c - x1 * s), pack(x0 * s + x1 * c)
  x2, x3 = unpack.dst(noc.read(x[0, 2])), unpack.dst(noc.read(x[0, 3]))
  y2, y3 = pack(x2 * c - x3 * s), pack(x2 * s + x3 * c)
  out[0, :] = pack(dst.stack((unpack.dst(y0), unpack.dst(y1), unpack.dst(y2), unpack.dst(y3))), dtype=bf16)
  return out


@kernel(cores=1)
def k_blk_rope_2h_bwd(dy: Tile[bf16, 1, 4], cos: Tile[f32, 1], sin: Tile[f32, 1]):
  out = dram.alloc((1, 4), bf16)
  c, s = unpack.dst(noc.read(cos[0])), unpack.dst(noc.read(sin[0]))
  d0, d1 = unpack.dst(noc.read(dy[0, 0])), unpack.dst(noc.read(dy[0, 1]))
  y0, y1 = pack(d0 * c + d1 * s), pack(d1 * c - d0 * s)
  d2, d3 = unpack.dst(noc.read(dy[0, 2])), unpack.dst(noc.read(dy[0, 3]))
  y2, y3 = pack(d2 * c + d3 * s), pack(d3 * c - d2 * s)
  out[0, :] = pack(dst.stack((unpack.dst(y0), unpack.dst(y1), unpack.dst(y2), unpack.dst(y3))), dtype=bf16)
  return out


@kernel(cores=1)
def k_blk_rope_1h_fwd(x: Tile[bf16, 1, 2], cos: Tile[f32, 1], sin: Tile[f32, 1]):
  out = dram.alloc((1, 2), bf16)
  c, s = unpack.dst(noc.read(cos[0])), unpack.dst(noc.read(sin[0]))
  x0, x1 = unpack.dst(noc.read(x[0, 0])), unpack.dst(noc.read(x[0, 1]))
  out[0, :] = pack(dst.stack((x0 * c - x1 * s, x0 * s + x1 * c)), dtype=bf16)
  return out


@kernel(cores=1)
def k_blk_rope_1h_bwd(dy: Tile[bf16, 1, 2], cos: Tile[f32, 1], sin: Tile[f32, 1]):
  out = dram.alloc((1, 2), bf16)
  c, s = unpack.dst(noc.read(cos[0])), unpack.dst(noc.read(sin[0]))
  d0, d1 = unpack.dst(noc.read(dy[0, 0])), unpack.dst(noc.read(dy[0, 1]))
  out[0, :] = pack(dst.stack((d0 * c + d1 * s, d1 * c - d0 * s)), dtype=bf16)
  return out


@kernel(cores=1)
def k_blk_gqa_fwd(q: Tile[bf16, 1, 4], k: Tile[bf16, 1, 2], v: Tile[bf16, 1, 2]):
  """Causal GQA forward for 2 Q heads sharing 1 KV head (HD=32), saving LSE."""
  out = dram.alloc((1, 4), bf16)
  lse = dram.alloc((2,), f32)
  row_idx = _row_idx_dst()
  kv = noc.read(k[0, :])
  vv = noc.read(v[0, :])
  o_heads, lse_heads = [], []
  for h in range(2):
    dot = fold(2, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(noc.read(q[0, h * 2 + d])), unpack.a(kv[d], T=True)))
    s = sfpu.map(lambda sv, r: where(r >= (lane() & 15).cast(f32), sv, -1e30), dot * BLK_SCALE, row_idx)
    m = sfpu.row_max(s)
    p = sfpu.map(lambda pv, r: where(r >= (lane() & 15).cast(f32), pv, 0.0), exp(s - m), row_idx)
    l = sfpu.row_sum(p)
    lse_heads.append(pack(m + log(l)))
    pv = fpu.mvmul(dst.zeros((2,)), unpack.b(pack(p, dtype=bf16)), unpack.a(vv))
    o_heads.append(pack(pv / l))
  out[0, :] = pack(dst.stack((
    unpack.dst(o_heads[0][0]), unpack.dst(o_heads[0][1]),
    unpack.dst(o_heads[1][0]), unpack.dst(o_heads[1][1]),
  )), dtype=bf16)
  lse[:] = pack(dst.stack((unpack.dst(lse_heads[0]), unpack.dst(lse_heads[1]))))
  return out, lse


@kernel(cores=1)
def k_blk_gqa_bwd_dq(
  q: Tile[bf16, 1, 4], k: Tile[bf16, 1, 2], v: Tile[bf16, 1, 2],
  o: Tile[bf16, 1, 4], do: Tile[bf16, 1, 4], lse: Tile[f32, 2],
):
  """Causal GQA backward for dQ and D = row_sum(dO * O) across 2 Q heads."""
  dq_out = dram.alloc((1, 4), bf16)
  delta_out = dram.alloc((2,), f32)
  row_idx = _row_idx_dst()
  kv = noc.read(k[0, :])
  vv = noc.read(v[0, :])
  dq_heads, d_heads = [], []
  for h in range(2):
    q0, q1 = noc.read(q[0, h * 2]), noc.read(q[0, h * 2 + 1])
    do0, do1 = noc.read(do[0, h * 2]), noc.read(do[0, h * 2 + 1])
    o0, o1 = noc.read(o[0, h * 2]), noc.read(o[0, h * 2 + 1])
    lv = unpack.dst(noc.read(lse[h]))
    d_row = sfpu.row_sum(unpack.dst(do0) * unpack.dst(o0) + unpack.dst(do1) * unpack.dst(o1))
    d_heads.append(pack(d_row))
    dot = fpu.mvmul(fpu.mvmul(dst.zeros(()), unpack.b(q0), unpack.a(kv[0], T=True)), unpack.b(q1), unpack.a(kv[1], T=True))
    p = sfpu.map(lambda pv, r: where(r >= (lane() & 15).cast(f32), pv, 0.0), exp(dot * BLK_SCALE - lv), row_idx)
    dp = fpu.mvmul(fpu.mvmul(dst.zeros(()), unpack.b(do0), unpack.a(vv[0], T=True)), unpack.b(do1), unpack.a(vv[1], T=True))
    ds = p * (dp - d_row) * BLK_SCALE
    dq_heads.append(pack(fpu.mvmul(dst.zeros((2,)), unpack.b(pack(ds, dtype=bf16)), unpack.a(kv))))
  dq_out[0, :] = pack(dst.stack((
    unpack.dst(dq_heads[0][0]), unpack.dst(dq_heads[0][1]),
    unpack.dst(dq_heads[1][0]), unpack.dst(dq_heads[1][1]),
  )), dtype=bf16)
  delta_out[:] = pack(dst.stack((unpack.dst(d_heads[0]), unpack.dst(d_heads[1]))))
  return dq_out, delta_out


@kernel(cores=1)
def k_blk_gqa_bwd_dkv(
  q: Tile[bf16, 1, 4], k: Tile[bf16, 1, 2], v: Tile[bf16, 1, 2],
  do: Tile[bf16, 1, 4], lse: Tile[f32, 2], delta: Tile[f32, 2],
):
  """Causal GQA backward accumulating dK and dV across the 2 Q heads into 1 KV head."""
  row_idx = _row_idx_dst()
  kv = noc.read(k[0, :])
  vv = noc.read(v[0, :])

  def head_step(h, dk_acc, dv_acc):
    q0, q1 = noc.read(q[0, h * 2]), noc.read(q[0, h * 2 + 1])
    do0, do1 = noc.read(do[0, h * 2]), noc.read(do[0, h * 2 + 1])
    lv = unpack.dst(noc.read(lse[h]))
    d_row = unpack.dst(noc.read(delta[h]))
    dot = fpu.mvmul(fpu.mvmul(dst.zeros(()), unpack.b(q0), unpack.a(kv[0], T=True)), unpack.b(q1), unpack.a(kv[1], T=True))
    p = sfpu.map(lambda pv, r: where(r >= (lane() & 15).cast(f32), pv, 0.0), exp(dot * BLK_SCALE - lv), row_idx)
    dp = fpu.mvmul(fpu.mvmul(dst.zeros(()), unpack.b(do0), unpack.a(vv[0], T=True)), unpack.b(do1), unpack.a(vv[1], T=True))
    ds = p * (dp - d_row) * BLK_SCALE
    pt = pack(unpack.dst(pack(p, dtype=bf16), T=True), dtype=bf16)
    dst_t = pack(unpack.dst(pack(ds, dtype=bf16), T=True), dtype=bf16)
    dk0 = fpu.mvmul(dk_acc[0], unpack.b(dst_t), unpack.a(q0))
    dk1 = fpu.mvmul(dk_acc[1], unpack.b(dst_t), unpack.a(q1))
    dv0 = fpu.mvmul(dv_acc[0], unpack.b(pt), unpack.a(do0))
    dv1 = fpu.mvmul(dv_acc[1], unpack.b(pt), unpack.a(do1))
    return dst.stack((dk0, dk1)), dst.stack((dv0, dv1))

  dk, dv = fold(2, (dst.zeros((2,)), dst.zeros((2,))), head_step)
  dk_out = dram.alloc((1, 2), bf16)
  dv_out = dram.alloc((1, 2), bf16)
  dk_out[0, :] = pack(dk, dtype=bf16)
  dv_out[0, :] = pack(dv, dtype=bf16)
  return dk_out, dv_out


@kernel(cores=1)
def k_blk_swiglu_act_fwd(gate: Tile[f32, 1, 4], up: Tile[f32, 1, 4]):
  return noc.write(pack(silu(unpack.dst(noc.read(gate))) * unpack.dst(noc.read(up)), dtype=bf16))


@kernel(cores=1)
def k_blk_swiglu_act_bwd(dact: Tile[bf16, 1, 4], gate: Tile[f32, 1, 4], up: Tile[f32, 1, 4]):
  g = unpack.dst(noc.read(gate))
  sg_l1 = pack(sigmoid(g))
  dg_l1 = pack(unpack.dst(noc.read(dact)) * unpack.dst(noc.read(up)) * (unpack.dst(sg_l1) * (1.0 + g * (1.0 - unpack.dst(sg_l1)))), dtype=bf16)
  du_l1 = pack(unpack.dst(noc.read(dact)) * (g * unpack.dst(sg_l1)), dtype=bf16)
  return noc.write(dg_l1), noc.write(du_l1)


@kernel(cores=1)
def k_blk_ce_loss_bwd(logits: Tile[f32, 1, 4], target: Tile[f32, 1, 4]):
  m = fold(4, dst.zeros((1,)) + (-1e30), lambda f, a: sfpu.maximum(a, sfpu.row_max(unpack.dst(noc.read(logits[0, f])))))
  s = fold(4, dst.zeros((1,)), lambda f, a: a + sfpu.row_sum(exp(unpack.dst(noc.read(logits[0, f])) - m)))
  ts = fold(4, dst.zeros((1,)), lambda f, a: a + sfpu.row_sum(unpack.dst(noc.read(target[0, f]))))
  ls = log(s)
  loss_rows = fold(4, dst.zeros((1,)), lambda f, a: a + sfpu.row_sum(
    unpack.dst(noc.read(target[0, f])) * (-(unpack.dst(noc.read(logits[0, f])) - m - ls))
  ))
  loss = sfpu.sum(loss_rows, over=rows) * (1.0 / 16.0)
  p_l1 = pack(exp(unpack.dst(noc.read(logits)) - m) / s)
  d = (unpack.dst(p_l1) * ts - unpack.dst(noc.read(target))) * (1.0 / 16.0)
  return noc.write(pack(loss)), noc.write(pack(d)), noc.write(pack(d, dtype=bf16))


class TestLlama3FullV4Verification(unittest.TestCase):
  def test_llama3_1b_reference_spec_lowering_and_autodiff(self):
    ref = lower_spec(llama3.reference(32))
    self.assertEqual(ref.shapes, ((32, llama3.VOCAB),))
    nodes = ref.outputs[0].toposort()
    self.assertEqual(sum(u.op is Ops.CALL for u in nodes), llama3.LAYERS)
    self.assertLessEqual(len(ref.calls), 2)
    for body in ref.calls.values():
      self.assertFalse(body.calls)
      self.assertFalse({Ops.RESHAPE, Ops.PERMUTE, Ops.EXPAND, Ops.PAD, Ops.SHRINK} & {n.op for n in body.outputs[0].toposort()})
    ref.check(llama3.reference(32))

    ref_loss = lower_spec(llama3.reference(32, with_loss=True))
    self.assertEqual(ref_loss.shapes, ((),))
    self.assertEqual(len(ref_loss.calls), 1)

    # Verify grad_spec / .backward() on a full Llama 3 block + loss lowers cleanly!
    def block_loss(x, n1, wq, wk, wv, wo, n2, wg, wu, wd, cos, sin, tgt):
      return llama3.loss(llama3.layer(x, n1, wq, wk, wv, wo, n2, wg, wu, wd, cos, sin), tgt)

    args = (
      param(0, (16, 64), f32),
      param(1, (64,), f32),
      param(2, (64, 64), f32),
      param(3, (64, 32), f32),
      param(4, (64, 32), f32),
      param(5, (64, 64), f32),
      param(6, (64,), f32),
      param(7, (64, 64), f32),
      param(8, (64, 64), f32),
      param(9, (64, 64), f32),
      param(10, (16, 16), f32),
      param(11, (16, 16), f32),
      param(12, (16, 64), f32),
    )
    sg = lower_spec(grad_spec(block_loss, wrt=tuple(range(10)))(*args))
    self.assertEqual(len(sg.outputs), 11)
    self.assertEqual(sg.shapes[0], ())
    self.assertEqual(sg.shapes[1], (16, 64))

  def test_causal_gqa_attention_fwd_and_bwd_matches_llama3_autodiff(self):
    # (a) Full RV32+Tensix binary emission check for all 3 kernels
    for k in (k_causal_gqa_fwd, k_causal_gqa_bwd_dq, k_causal_gqa_bwd_dkv):
      self.assertGreater(len(k.lower(to="emit").binary.image), 0)

    # (b) Compose fwd + bwd via @jit and verify O, dQ, dK, dV against llama3.causal_gqa .backward()!
    @jit
    def causal_gqa_vjp(do, q, k, v):
      o, lse = k_causal_gqa_fwd(q, k, v)
      dq, delta = k_causal_gqa_bwd_dq(q, k, v, o, do, lse)
      dk, dv = k_causal_gqa_bwd_dkv(q, k, v, do, lse, delta)
      return o, dq, dk, dv

    def ref_gqa_fwd(q, k, v):
      return llama3.causal_gqa(
        q.cast(f32).transpose(0, 1), k.cast(f32).transpose(0, 1), v.cast(f32).transpose(0, 1),
      ).transpose(0, 1)

    bdo = Buffer((GQA_HQ, GQA_ST, GQA_HDT), bf16)
    bq = Buffer((GQA_HQ, GQA_ST, GQA_HDT), bf16)
    bk = Buffer((GQA_HKV, GQA_ST, GQA_HDT), bf16)
    bv = Buffer((GQA_HKV, GQA_ST, GQA_HDT), bf16)
    res = check(
      causal_gqa_vjp, vjp_spec(ref_gqa_fwd, return_out=True), bdo, bq, bk, bv, narrow=True, probe=True, samples=8,
    )
    self.assertEqual(res.verdict, PROBED_OK)
    self.assertEqual(len(res.trace.kernels), 3)

    # Negative check 1: omitting the causal mask in forward -> caught immediately!
    @kernel(cores=GQA_HQ)
    def k_gqa_fwd_no_causal(
      q: Tile[bf16, GQA_HQ, GQA_ST, GQA_HDT],
      k: Tile[bf16, GQA_HKV, GQA_ST, GQA_HDT],
      v: Tile[bf16, GQA_HKV, GQA_ST, GQA_HDT],
    ):
      out = dram.alloc((GQA_HQ, GQA_ST, GQA_HDT), bf16)
      h = core.id
      hk = h // GQA_GRP
      for qt in loop(GQA_ST):
        qv = noc.read(q[h, qt])
        def step(kt, m, l, o):
          kv = noc.read(k[hk, kt])
          s = fold(GQA_HDT, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(qv[d]), unpack.a(kv[d], T=True))) * GQA_SCALE
          peak = sfpu.maximum(m, sfpu.row_max(s))
          alpha, p = exp(m - peak), exp(s - peak)
          return peak, l * alpha + sfpu.row_sum(p), fpu.mvmul(o * alpha, unpack.b(pack(p, dtype=bf16)), unpack.a(noc.read(v[hk, kt])))
        _, l, o = fold(GQA_ST, (dst.zeros(()) + (-1e30), dst.zeros(()), dst.zeros((GQA_HDT,))), step)
        out[h, qt] = pack(o / l, dtype=bf16)
      return out

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(k_gqa_fwd_no_causal, ref_gqa_fwd, bq, bk, bv, narrow=True, probe=True, samples=8)

    # Negative check 2: dropping D = row_sum(dO * O) in attention backward -> caught immediately!
    @kernel(cores=GQA_HQ)
    def k_gqa_bwd_dq_buggy(
      q: Tile[bf16, GQA_HQ, GQA_ST, GQA_HDT],
      k: Tile[bf16, GQA_HKV, GQA_ST, GQA_HDT],
      v: Tile[bf16, GQA_HKV, GQA_ST, GQA_HDT],
      do: Tile[bf16, GQA_HQ, GQA_ST, GQA_HDT],
      lse: Tile[f32, GQA_HQ, GQA_ST],
    ):
      dq_out = dram.alloc((GQA_HQ, GQA_ST, GQA_HDT), f32)
      h = core.id
      hk = h // GQA_GRP
      row_idx = _row_idx_dst()
      for qt in loop(GQA_ST):
        qv, dov = noc.read(q[h, qt]), noc.read(do[h, qt])
        lv = unpack.dst(noc.read(lse[h, qt]))
        def step(kt, dq):
          def active():
            kv, vv = noc.read(k[hk, kt]), noc.read(v[hk, kt])
            s = fold(GQA_HDT, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(qv[d]), unpack.a(kv[d], T=True))) * GQA_SCALE
            p_raw = exp(s - lv)
            p = cond(kt == qt, lambda: sfpu.map(lambda pv, r: where(r >= (lane() & 15).cast(f32), pv, 0.0), p_raw, row_idx), lambda: p_raw)
            dp = fold(GQA_HDT, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(dov[d]), unpack.a(vv[d], T=True)))
            ds = p * dp * GQA_SCALE  # bug: missing - D!
            return fpu.mvmul(dq, unpack.b(pack(ds, dtype=bf16)), unpack.a(kv))
          return cond(kt <= qt, active, lambda: dq)
        dq_out[h, qt] = pack(fold(GQA_ST, dst.zeros((GQA_HDT,)), step))
      return dq_out

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(
        lambda do, q, k, v: k_gqa_bwd_dq_buggy(q, k, v, do, k_causal_gqa_fwd(q, k, v)[1]),
        vjp_spec(ref_gqa_fwd, wrt=(0,)),
        bdo, bq, bk, bv, narrow=True, probe=True, samples=8,
      )

  def test_multicore_batch_split_dw_gather_matches_autodiff(self):
    # (a) Full RV32+Tensix binary emission check
    self.assertGreater(len(k_batch_split_dw.lower(to="emit").binary.image), 0)

    # (b) Exact symbolic EQUAL against .backward() of X @ W wrt W!
    bdy, bx, bw = Buffer((4, 10), bf16), Buffer((4, 2), bf16), Buffer((2, 10), bf16)
    res = check(
      lambda dy, x, w: k_batch_split_dw(x, dy),
      vjp_spec(lambda x, w: x.cast(f32) @ w.cast(f32), wrt=(1,)),
      bdy, bx, bw, narrow=True,
    )
    self.assertEqual(res.verdict, EQUAL)

    # Negative check: dropping batch shard 3 during gather reduction -> caught!
    @kernel(cores=40)
    def k_batch_split_dw_buggy(x: Tile[bf16, 4, 2], dy: Tile[bf16, 4, 10]):
      dw = dram.alloc((2, 10), f32)
      xt = pack(unpack.dst(noc.read(x[core.x, :]), T=True), dtype=bf16)
      part = pack(fpu.mvmul(dst.zeros((2,)), unpack.b(xt), unpack.a(noc.read(dy[core.x, core.y]))))
      g = noc.gather(part, root=(0, core.y), at=core.x, count=4)
      with on(core.x == 0):
        for k in loop(2):
          tot = fold(3, dst.zeros(()), lambda b, acc: acc + unpack.dst(g[b, k]))  # bug: misses shard 3!
          noc.write(pack(tot), to=dw[k, core.y])
      return dw

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(
        lambda dy, x, w: k_batch_split_dw_buggy(x, dy),
        vjp_spec(lambda x, w: x.cast(f32) @ w.cast(f32), wrt=(1,)),
        bdy, bx, bw, narrow=True, probe=True,
      )

  def test_full_llama3_transformer_block_fwd_bwd_matches_llama3_layer_autodiff(self):
    # (a) Verify EVERY kernel in the full Llama 3 block lowers cleanly to RV32+Tensix binary!
    blk_kernels = (
      k_blk_rmsnorm_fwd, k_blk_rmsnorm_bwd_add, k_blk_lin_44_fwd, k_blk_lin_44_f32_fwd,
      k_blk_lin_44_res_fwd, k_blk_lin_42_fwd, k_blk_lin_44_bwd_dx, k_blk_lin_44_bwd_dw,
      k_blk_lin_42_bwd_dw, k_blk_lin_sum2_bwd_dx, k_blk_lin_sum3_bwd_dx,
      k_blk_rope_2h_fwd, k_blk_rope_2h_bwd, k_blk_rope_1h_fwd, k_blk_rope_1h_bwd,
      k_blk_gqa_fwd, k_blk_gqa_bwd_dq, k_blk_gqa_bwd_dkv,
      k_blk_swiglu_act_fwd, k_blk_swiglu_act_bwd, k_blk_ce_loss_bwd,
    )
    for k in blk_kernels:
      self.assertGreater(len(k.lower(to="emit").binary.image), 0, f"{k.__name__} failed emit")

    # (b) Compose full Llama 3 block fwd + CE loss + full bwd via @jit (zero forward recomputation!)
    @jit
    def llama3_block_train_step(x, norm1, wq, wk, wv, wo, norm2, wg, wu, wd, cos, sin, target):
      # Forward (saves intermediates for backward)
      x_n1, rstd1 = k_blk_rmsnorm_fwd(x, norm1)
      q = k_blk_rope_2h_fwd(k_blk_lin_44_fwd(x_n1, wq), cos, sin)
      k = k_blk_rope_1h_fwd(k_blk_lin_42_fwd(x_n1, wk), cos, sin)
      v = k_blk_lin_42_fwd(x_n1, wv)
      attn, lse = k_blk_gqa_fwd(q, k, v)
      mid = k_blk_lin_44_res_fwd(attn, wo, x)
      x_n2, rstd2 = k_blk_rmsnorm_fwd(mid, norm2)
      gate = k_blk_lin_44_f32_fwd(x_n2, wg)
      up = k_blk_lin_44_f32_fwd(x_n2, wu)
      act = k_blk_swiglu_act_fwd(gate, up)
      out = k_blk_lin_44_res_fwd(act, wd, mid)
      # Loss + dOut
      loss_val, dout_f32, dout_bf16 = k_blk_ce_loss_bwd(out, target)
      # MLP backward
      dact = k_blk_lin_44_bwd_dx(dout_bf16, wd)
      dwd = k_blk_lin_44_bwd_dw(act, dout_bf16)
      dgate, dup = k_blk_swiglu_act_bwd(dact, gate, up)
      dwg = k_blk_lin_44_bwd_dw(x_n2, dgate)
      dwu = k_blk_lin_44_bwd_dw(x_n2, dup)
      dx_n2 = k_blk_lin_sum2_bwd_dx(dgate, wg, dup, wu)
      dmid_f32, dmid_bf16, dnorm2 = k_blk_rmsnorm_bwd_add(dx_n2, mid, rstd2, norm2, dout_f32)
      # Attention backward
      dattn = k_blk_lin_44_bwd_dx(dmid_bf16, wo)
      dwo = k_blk_lin_44_bwd_dw(attn, dmid_bf16)
      dq_r, delta = k_blk_gqa_bwd_dq(q, k, v, attn, dattn, lse)
      dk_r, dv = k_blk_gqa_bwd_dkv(q, k, v, dattn, lse, delta)
      dq = k_blk_rope_2h_bwd(dq_r, cos, sin)
      dk = k_blk_rope_1h_bwd(dk_r, cos, sin)
      dwq = k_blk_lin_44_bwd_dw(x_n1, dq)
      dwk = k_blk_lin_42_bwd_dw(x_n1, dk)
      dwv = k_blk_lin_42_bwd_dw(x_n1, dv)
      dx_n1 = k_blk_lin_sum3_bwd_dx(dq, wq, dk, wk, dv, wv)
      dx, _, dnorm1 = k_blk_rmsnorm_bwd_add(dx_n1, x, rstd1, norm1, dmid_f32)
      return loss_val, dx, dnorm1, dwq, dwk, dwv, dwo, dnorm2, dwg, dwu, dwd

    # Pure forward-only reference from examples/models/llama3.py differentiated by .backward()!
    def ref_block_train_step(x, norm1, wq, wk, wv, wo, norm2, wg, wu, wd, cos, sin, target):
      w_f32 = tuple(t.cast(f32) for t in (wq, wk, wv, wo, wg, wu, wd))
      targets = (x, norm1, *w_f32[:4], norm2, *w_f32[4:])
      for t in targets:
        t.requires_grad = True
      out = llama3.layer.__wrapped__(
        x, norm1.reshape(64), w_f32[0], w_f32[1], w_f32[2], w_f32[3],
        norm2.reshape(64), w_f32[4], w_f32[5], w_f32[6], cos[0], sin[0],
      )
      loss_val = llama3.loss(out, target)
      loss_val.backward()
      return (loss_val.reshape(1, 1, 1).expand(1, 1, 16), *(t.grad for t in targets))

    bufs = (
      Buffer((1, 4), f32),           # x
      Buffer((1, 4), f32, face=1),   # norm1
      Buffer((4, 4), bf16),          # wq
      Buffer((4, 2), bf16),          # wk
      Buffer((4, 2), bf16),          # wv
      Buffer((4, 4), bf16),          # wo
      Buffer((1, 4), f32, face=1),   # norm2
      Buffer((4, 4), bf16),          # wg
      Buffer((4, 4), bf16),          # wu
      Buffer((4, 4), bf16),          # wd
      Buffer((1,), f32),             # cos
      Buffer((1,), f32),             # sin
      Buffer((1, 4), f32),           # target
    )

    import numpy as np
    rng = np.random.default_rng(7)
    tgt_np = np.zeros((16, 64), dtype=np.float32)
    tgt_np[np.arange(16), rng.integers(0, 64, size=16)] = 1.0
    angles = rng.uniform(-3.14, 3.14, size=(1, 16, 16)).astype(np.float32)
    block_data = (
      rng.standard_normal((16, 64)).astype(np.float32) * 0.4,
      rng.uniform(0.5, 1.5, size=(1, 64)).astype(np.float32),
      rng.standard_normal((64, 64)).astype(np.float32) * 0.2,
      rng.standard_normal((64, 32)).astype(np.float32) * 0.2,
      rng.standard_normal((64, 32)).astype(np.float32) * 0.2,
      rng.standard_normal((64, 64)).astype(np.float32) * 0.2,
      rng.uniform(0.5, 1.5, size=(1, 64)).astype(np.float32),
      rng.standard_normal((64, 64)).astype(np.float32) * 0.2,
      rng.standard_normal((64, 64)).astype(np.float32) * 0.2,
      rng.standard_normal((64, 64)).astype(np.float32) * 0.2,
      np.cos(angles),
      np.sin(angles),
      tgt_np,
    )

    res = check(
      llama3_block_train_step, ref_block_train_step, *bufs, narrow=True, probe=True, samples=4, data=block_data,
    )
    self.assertEqual(res.verdict, PROBED_OK)
    self.assertEqual(len(res.trace.kernels), 32)


if __name__ == "__main__":
  unittest.main()
