"""Validate Inkling2Mini layers (0_0, 1_0, 5_0, 6_1) against the 31-token golden npz files on Blackhole."""
import math, time
from pathlib import Path
import numpy as np
from tinybh import Device
from tinybh.renderer.tt import run_kernel
from models.inkling.kernels import copy_row
from models.inkling.model import Inkling2Mini, _tt_f32

GOLDEN_DIR = Path("/home/boop/tenstorrent/weights/inkling-2-mini/golden")

def rel_err(a:np.ndarray, b:np.ndarray) -> float:
  a, b = a.astype(np.float64), b.astype(np.float64)
  denom = np.linalg.norm(b)
  return float(np.linalg.norm(a - b) / (denom if denom > 0 else 1.0))

def check_golden(model:Inkling2Mini, layer_idx:int, pass_idx:int, n_tokens:int=31):
  g = np.load(GOLDEN_DIR / f"{layer_idx}_{pass_idx}_decode.npz")
  streams = g["streams"]  # [N_s, T, D]
  has_msg = "messages" in g.files
  messages = g["messages"] if has_msg else None
  n_s, T, D = streams.shape
  n_blocks = n_s - 1
  T = min(T, n_tokens)

  model.reset()
  s = model.s
  errs: dict[str, list[float]] = {k: [] for k in ("xq", "xk", "xv", "q", "rel", "sink", "gate", "attn", "a", "hn", "logits", "weights", "moe", "out")}
  id_matches = id_total = 0

  t0 = time.perf_counter()
  for pos in range(T):
    for b in range(n_blocks):
      s.streams = run_kernel(copy_row(D, src_row=0, dst_row=b, n_src=1, n_dst=5), _tt_f32(streams[b, pos]), s.streams)[1]
    s.cur_x = _tt_f32(streams[n_blocks, pos])
    s.streams = run_kernel(copy_row(D, src_row=0, dst_row=n_blocks, n_src=1, n_dst=5), s.cur_x, s.streams)[1]
    if has_msg:
      assert messages is not None
      s.messages = _tt_f32(messages[:, pos])

    tau_val = 1.0 + model.cfg["log_scaling_alpha"] * math.log(max((pos + 1) / model.cfg["log_scaling_n_floor"], 1.0))
    tau_t = _tt_f32(np.array([tau_val, *([0.0] * 15)], np.float32))

    cap: dict[str, np.ndarray] = {}
    model.run_layer(layer_idx, n_blocks, model.pos_var.bind(pos), tau_t, p=pass_idx, has_messages=has_msg, capture=cap)

    for k in errs:
      if k == "weights":
        if np.array_equal(cap["ids"], g["ids"][pos]): errs[k].append(rel_err(cap[k], g[k][pos]))
      else:
        errs[k].append(rel_err(cap[k], g[k][pos]))
    id_matches += int(np.sum(np.isin(cap["ids"], g["ids"][pos])))
    id_total += 8

  dt = time.perf_counter() - t0
  print(f"\n=== Golden {layer_idx}_{pass_idx} ({T} tokens in {dt:.2f}s, {dt/T*1000:.1f} ms/tok) ===", flush=True)
  print(f"  expert set overlap: {id_matches}/{id_total} ({100*id_matches/id_total:.1f}%)", flush=True)
  for k, vs in errs.items():
    if vs: print(f"  {k:8s}: mean={np.mean(vs):.4e}  max={np.max(vs):.4e}  pos0={vs[0]:.4e}  last={vs[-1]:.4e}", flush=True)
  for k in ("xq", "xk", "xv", "q", "sink", "gate", "attn", "a", "hn", "logits"):
    assert np.mean(errs[k]) < 1.5e-2, f"Layer {layer_idx}_{pass_idx} stage {k} error too high: {np.mean(errs[k]):.4e}"
  assert np.mean(errs["out"]) < 1.2e-1, f"Layer {layer_idx}_{pass_idx} out error too high: {np.mean(errs['out']):.4e}"

if __name__ == "__main__":
  model = Inkling2Mini(layers_to_load=[0, 1, 5, 6], load_lm_head=False, max_ctx=128)
  for li, pi in ((0, 0), (1, 0), (5, 0), (6, 1)):
    check_golden(model, li, pi, n_tokens=31)
  Device[Device.DEFAULT].synchronize()
  print("\nALL 4 GOLDEN LAYERS (0_0, 1_0, 5_0, 6_1) PASSED ACROSS ALL 31 TOKENS!")
