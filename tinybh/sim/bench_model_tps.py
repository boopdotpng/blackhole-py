from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np

import tinybh as b
from tinybh import dtypes
from infserver.models import qwen3_8_27b as q
from .predict import DEFAULT_WEIGHTS, EnsemblePredictor, Predictor, build_library
from ..runtime.abi import WALL_CLOCK_HZ


def qwen38_layer_specs(*, tp: int = 1, pos: int = 256, max_blk: int = 64):
  h_q, h_kv = q.H_Q // tp, q.H_KV // tp
  kh, vh = q.KH // tp, q.VH // tp
  hd_t = q.HD_T
  n_chunks = hd_t // 4
  conv_t = (2 * kh * q.KD + vh * q.VD) // 16
  conv_blk = conv_t // 4
  z_blk = (vh * q.VD) // 64
  qkvz_blk = conv_blk + z_blk
  qkvg_heads = 2 * h_q + 2 * h_kv
  qkvg_blk = qkvg_heads * n_chunks
  inter_blk = (q.INTER // tp) // 64
  inter_t = (q.INTER // tp) // 16
  d_blk = q.D_BLK
  dt = q.DT
  nqk = h_q + h_kv

  k_rms = q.make_centered_rmsnorm(d_blk, 20)
  k_qkvg = q.make_gemv(min(138, qkvg_blk), slab=16, fidelity=2)
  k_qkvz = q.make_gemv(min(138, qkvz_blk), slab=16, fidelity=2)
  k_ba = q.make_ba_proj(dt, k_splits=10, slab=16)
  k_out_res = q.make_gemv_res(d_blk, slab=16, fidelity=2, tp=tp)
  k_gu = q.make_swiglu_gu(min(136, inter_blk), slab=16)
  k_down = q.make_gemv_res(d_blk, slab=16, fidelity=2, tp=tp)
  k_qk_rope = q.make_qk_centered_partial_rope(h_q, h_kv, hd_t, q.ROPE_HALF_T)
  k_kv_upd = q.make_kv_cache_append(h_q, h_kv, hd_t)
  k_attend = q.make_gqa_gated_attend(h_q, h_kv, hd_t, dynamic_blocks=True)
  k_conv = q.make_gdn_conv4_decode(80)
  k_gdn = q.make_gdn_state_decode(kh, vh, q.KD_T, q.VD_T)
  k_gdn_rms = q.make_gdn_gated_rms(vh, q.VD_T, conv_blk)

  # Common MLP block (shared by all 64 layers)
  mlp = [
    ("post_norm", k_rms, [b.Buffer((d_blk, 4, 1, 16), dtypes.f32), b.Buffer((d_blk, 4, 1, 16), dtypes.f32)], {}, {}, False),
    ("swiglu_gu_bfp4", k_gu, [b.Buffer((d_blk, 4, 1, 16), dtypes.bf16), b.Buffer((inter_blk, 2, dt, 4, 16, 16), dtypes.bfp4)], {}, {}, False),
    ("down_proj_res", k_down, [b.Buffer((inter_blk, 4, 1, 16), dtypes.bf16), b.Buffer((d_blk, inter_t, 4, 16, 16), dtypes.bfp8), b.Buffer((d_blk, 4, 1, 16), dtypes.f32)], {}, {}, tp == 2),
  ]

  gdn_layer = [
    ("in_norm", k_rms, [b.Buffer((d_blk, 4, 1, 16), dtypes.f32), b.Buffer((d_blk, 4, 1, 16), dtypes.f32)], {}, {}, False),
    ("qkvz_gemv_bfp8", k_qkvz, [b.Buffer((d_blk, 4, 1, 16), dtypes.bf16), b.Buffer((qkvz_blk, dt, 4, 16, 16), dtypes.bfp8)], {}, {}, False),
    ("ba_proj", k_ba, [b.Buffer((d_blk, 4, 1, 16), dtypes.bf16), b.Buffer((2, dt, 4, 16, 16), dtypes.bf16)], {}, {}, False),
    ("gdn_conv4", k_conv, [b.Buffer((qkvz_blk, 4, 1, 16), dtypes.f32), b.Buffer((3, conv_blk, 4, 1, 16), dtypes.f32), b.Buffer((conv_blk, 4, 4, 1, 16), dtypes.f32)], {}, {}, False),
    ("gdn_state_dec", k_gdn, [
      b.Buffer((vh, q.VD_T, q.KD_T, 16, 16), dtypes.f32), b.Buffer((conv_blk, 4, 1, 16), dtypes.f32), b.Buffer((2, 4, 1, 16), dtypes.f32),
      b.Buffer((4, 1, 16), dtypes.f32), b.Buffer((4, 1, 16), dtypes.f32), b.Buffer((16, 1, 16), dtypes.f32),
    ], {}, {}, False),
    ("gdn_gated_rms", k_gdn_rms, [b.Buffer((vh, q.VD_T, 1, 16), dtypes.f32), b.Buffer((qkvz_blk, 4, 1, 16), dtypes.f32), b.Buffer((q.VD_T, 1, 16), dtypes.f32)], {}, {}, False),
    ("gdn_out_res", k_out_res, [b.Buffer((vh * (q.VD_T // 4), 4, 1, 16), dtypes.bf16), b.Buffer((d_blk, vh * q.VD_T, 4, 16, 16), dtypes.bfp8), b.Buffer((d_blk, 4, 1, 16), dtypes.f32)], {}, {}, tp == 2),
    *mlp,
  ]

  attn_layer = [
    ("in_norm", k_rms, [b.Buffer((d_blk, 4, 1, 16), dtypes.f32), b.Buffer((d_blk, 4, 1, 16), dtypes.f32)], {}, {}, False),
    ("qkvg_gemv_bfp8", k_qkvg, [b.Buffer((d_blk, 4, 1, 16), dtypes.bf16), b.Buffer((qkvg_blk, dt, 4, 16, 16), dtypes.bfp8)], {}, {}, False),
    ("qk_partial_rope", k_qk_rope, [
      b.Buffer((qkvg_blk, 4, 1, 16), dtypes.f32), b.Buffer((hd_t, 1, 16), dtypes.f32), b.Buffer((hd_t, 1, 16), dtypes.f32),
      b.Buffer((max_blk * 16, q.ROPE_HALF_T, 1, 16), dtypes.f32), b.Buffer((max_blk * 16, q.ROPE_HALF_T, 1, 16), dtypes.f32), pos,
    ], {}, {"pos": pos}, False),
    ("kv_cache_append", k_kv_upd, [
      b.Buffer((max_blk, h_kv, n_chunks, 4, 16, 16), dtypes.bf16), b.Buffer((max_blk, h_kv, n_chunks, 4, 16, 16), dtypes.bf16),
      b.Buffer((nqk, n_chunks, 4, 1, 16), dtypes.bf16), b.Buffer((qkvg_blk, 4, 1, 16), dtypes.f32),
      b.Buffer((16, 16, 16), dtypes.f32), pos,
    ], {}, {"pos": pos}, False),
    ("gqa_gated_attend", k_attend, [
      b.Buffer((nqk, n_chunks, 4, 1, 16), dtypes.bf16), b.Buffer((qkvg_blk, 4, 1, 16), dtypes.f32),
      b.Buffer((max_blk, h_kv, n_chunks, 4, 16, 16), dtypes.bf16), b.Buffer((max_blk, h_kv, n_chunks, 4, 16, 16), dtypes.bf16),
      b.Buffer((17, 1, 16), dtypes.f32), pos,
    ], {}, {"pos": pos}, False),
    ("attn_out_res", k_out_res, [b.Buffer((h_q * n_chunks, 4, 1, 16), dtypes.bf16), b.Buffer((d_blk, h_q * hd_t, 4, 16, 16), dtypes.bfp8), b.Buffer((d_blk, 4, 1, 16), dtypes.f32)], {}, {}, tp == 2),
    *mlp,
  ]
  return gdn_layer, attn_layer


def run_benchmark(predictor, *, tp: int = 1, pos: int = 256):
  gdn_specs, attn_specs = qwen38_layer_specs(tp=tp, pos=pos)
  cluster = b.get_cluster()
  c0, c1 = cluster.cards[:2]
  a0 = [c0.alloc_dram((256 if i == 1 else 64) << 20) for i in range(6)]
  a1 = [c1.alloc_dram((256 if i == 1 else 64) << 20) for i in range(6)]
  chunk = np.full(1 << 20, 0.25, dtype=np.float32)
  for ar, card in ((a0, c0), (a1, c1)):
    for x in ar:
      for off in range(0, 16 << 20, 4 << 20):
        card.copy_host(True, x.addr + off, chunk)
  arena_addrs = {x.addr for x in (*a0, *a1)}

  def eval_layer(title, specs):
    print(f"\n--- Qwen 3.8 27B {title} (tp={tp}, pos={pos}) ---")
    print(f"  {'kernel':20s} {'meas_us':>9s} {'pred_us':>9s} {'err%':>8s}")
    tot_meas = 0.0
    tot_pred = 0.0
    pred_cpu_ms = 0.0
    for name, k, args, kw, pdict, is_eth in specs:
      p = k.lower(*args, **kw, to="place")
      t0 = perf_counter()
      pred_us = predictor.cycles(p, params=pdict or None) / WALL_CLOCK_HZ
      pred_cpu_ms += (perf_counter() - t0) * 1000.0
      cg = b.CommandGraph(cluster) if is_eth else b.CommandGraph()
      outs = []
      for ar in ((a0, a1) if is_eth else (a1,)):
        bound = [x.replace(mem=ar[i % 6].view(0, x.nbytes)) if isinstance(x, b.Buffer) else x for i, x in enumerate(args)]
        y = k.enqueue(cg, *bound, **kw, timed=True)
        outs.extend(y if isinstance(y, tuple) else (y,))
      batch = cg.compile()
      ts = []
      for j in range(12):
        batch.run(wait=True)
        if j >= 3:
          ts.append(batch.timings_us()[0][1])
      for o in outs:
        if o.mem is not None and o.mem.addr not in arena_addrs:
          o.free()
      meas_us = float(np.median(ts))
      tot_meas += meas_us
      tot_pred += pred_us
      print(f"  {name:20s} {meas_us:9.1f} {pred_us:9.1f} {100*(pred_us/meas_us-1):+7.1f}%")
    print(f"  {'LAYER TOTAL':20s} {tot_meas:9.1f} {tot_pred:9.1f} {100*(tot_pred/tot_meas-1):+7.1f}%  (CPU eval: {pred_cpu_ms:.2f} ms)")
    return tot_meas, tot_pred

  try:
    gdn_m, gdn_p = eval_layer("GDN Layer (x48)", gdn_specs)
    att_m, att_p = eval_layer("Full Attn Layer (x16)", attn_specs)
  finally:
    for x in (*a0, *a1):
      x.free()

  # Full 64-layer Qwen 3.8 27B body (48 GDN + 16 Full Attention):
  body_m_ms = (48 * gdn_m + 16 * att_m) / 1000.0
  body_p_ms = (48 * gdn_p + 16 * att_p) / 1000.0
  tps_m = 1000.0 / body_m_ms
  tps_p = 1000.0 / body_p_ms
  print(f"\n=== Qwen 3.8 27B 64-Layer Decode (tp={tp}, pos={pos}) ===")
  print(f"  Measured silicon:  {body_m_ms:6.2f} ms/tok  ({tps_m:6.2f} tok/s)")
  print(f"  Predicted CPU C++: {body_p_ms:6.2f} ms/tok  ({tps_p:6.2f} tok/s)  err={100*(tps_p/tps_m-1):+.2f}%")
  return body_m_ms, body_p_ms


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("weights", nargs="*", default=[str(DEFAULT_WEIGHTS)])
  ap.add_argument("--tp", type=int, nargs="+", default=[1, 2])
  ap.add_argument("--pos", type=int, default=256)
  args = ap.parse_args()
  lib = build_library()
  pred = EnsemblePredictor(args.weights, lib) if len(args.weights) > 1 else Predictor(args.weights[0], lib)
  for tp in args.tp:
    run_benchmark(pred, tp=tp, pos=args.pos)
