"""Convert raw/intermediate checkpoints into native Blackhole pre-packed safetensors.

Every saved tensor is already in the exact physical face/byte layout consumed by Blackhole
v4 kernels (`Tile`/`Row` storage shapes), stored with pure NumPy safetensors dtypes:
  - F32: float32 tiled rows/faces
  - U16: raw bfloat16 tiled rows/faces (zero torch dependency at runtime)
  - U8:  raw Blackhole BFP4 / BFP8 4-face or 2-face tiles

Original checkpoints are never modified or overwritten.

Usage:
  python3 -m infserver.models.pack_weights --model inkling
  python3 -m infserver.models.pack_weights --model qwen
  python3 -m infserver.models.pack_weights --model all
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import time
from pathlib import Path
from typing import Callable

import numpy as np

from infserver.models.common import WEIGHTS_DIR

_NP_TO_ST_DTYPE = {
  "F32": (np.float32, 4),
  "U16": (np.uint16, 2),
  "U8": (np.uint8, 1),
}


# =============================================================================
# Offline Packing Primitives (Never Called at Runtime)
# =============================================================================

def faces_bf16(w_nk, n: int = 4) -> np.ndarray:
  """[N, K] torch.Tensor or ndarray -> bf16 uint16 [N/(16*n), K/16, n, 16(k), 16(n)] for x @ W."""
  if hasattr(w_nk, "to"):
    import torch
    a = w_nk.to(torch.bfloat16).view(torch.uint16).numpy()
  else:
    import ml_dtypes
    a = np.asarray(w_nk, dtype=ml_dtypes.bfloat16).view(np.uint16)
  a = np.pad(a, ((0, -a.shape[0] % (16 * n)), (0, 0)))
  return np.ascontiguousarray(a.reshape(-1, n, 16, a.shape[1] // 16, 16).transpose(0, 3, 1, 4, 2))


def rel_faces(w) -> np.ndarray:
  """Inkling relative-bias projection [16, 1024] -> bf16 uint16 [16, 68, 16, 16]."""
  import torch
  dist = torch.arange(16)[:, None, None] + 16 * torch.arange(68)[None, :, None] - torch.arange(16)
  a = torch.nn.functional.pad(w, (0, 1)).T[dist.masked_fill((dist < 0) | (dist >= 1024), 1024)]
  return np.ascontiguousarray(a.transpose(-1, -2).to(torch.bfloat16).view(torch.uint16).numpy())


def repack_kn32_to_n64_k16(arr: np.ndarray) -> np.ndarray:
  """Byte-exact repack of kn_tiles_32x32_v1 [Kt32, Nt32, 64+4*M] -> [Nt32//2, Kt32*2, 64+4*M]."""
  kt32, nt32, bsz = arr.shape
  assert nt32 % 2 == 0, f"expected even Nt32, got {nt32}"
  m = (bsz - 64) // 4
  exps = arr[:, :, :64].reshape(kt32, nt32 // 2, 2, 2, 2, 16)
  mants = arr[:, :, 64:].reshape(kt32, nt32 // 2, 2, 2, 2, m)
  exps = exps.transpose(1, 0, 3, 2, 4, 5).reshape(nt32 // 2, kt32 * 2, 64)
  mants = mants.transpose(1, 0, 3, 2, 4, 5).reshape(nt32 // 2, kt32 * 2, 4 * m)
  return np.ascontiguousarray(np.concatenate([exps, mants], axis=-1))


def bf16_faces_to_bfp8_t(u16: np.ndarray) -> np.ndarray:
  """Bit-exact CPU equivalent of Blackhole `pack(unpack_dst(src, T=True), dtype=bfp8)`.

  Input:  uint16 BF16 faces of shape (..., W, 16, 16) where W is faces-per-tile (e.g. 2 or 4).
  Output: uint8 Blackhole BFP8 tiles of shape (..., W, 17, 16) with all W*16 shared exponents first,
          followed by W*256 signed-magnitude mantissas.
  """
  assert u16.dtype == np.uint16 and u16.ndim >= 3 and u16.shape[-2:] == (16, 16)
  t = u16.swapaxes(-2, -1)
  sign = ((t >> 15) & 1).astype(np.uint8)
  exp = ((t >> 7) & 0xFF).astype(np.int32)
  mant = (t & 0x7F).astype(np.int32)
  is_nz = exp > 0
  eff_exp = np.where(is_nz, exp, 0)
  se = eff_exp.max(axis=-1, keepdims=True)
  shift = np.clip(se - eff_exp, 0, 15)
  sig = np.where(is_nz & (shift <= 7), 128 + mant, 0)
  mag = np.where(sig > 0, (sig + (1 << shift)) >> (shift + 1), 0)
  mag = np.minimum(mag, 127)
  m_byte = np.where(mag == 0, 0, (sign << 7) | mag.astype(np.uint8)).astype(np.uint8)
  se_u8 = se[..., 0].astype(np.uint8)
  prefix = u16.shape[:-3]
  exps = se_u8.reshape(*prefix, -1)
  mants = m_byte.reshape(*prefix, -1)
  return np.ascontiguousarray(np.concatenate([exps, mants], axis=-1).reshape(*u16.shape[:-2], 17, 16))


# =============================================================================
# Streaming Safetensors Writer (Constant RAM, Atomic Rename)
# =============================================================================

TensorSpec = tuple[str, str, tuple[int, ...], Callable[[], np.ndarray]]


def write_safetensors_streaming(
  out_path: Path,
  specs: list[TensorSpec],
  metadata: dict[str, str],
) -> int:
  """Write a valid .safetensors file streaming one tensor at a time to keep host RAM low."""
  out_path.parent.mkdir(parents=True, exist_ok=True)
  header: dict[str, object] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
  offset = 0
  expected_sizes: list[tuple[np.dtype, tuple[int, ...], int]] = []
  for name, dt_str, shape, _ in specs:
    np_dt, itemsize = _NP_TO_ST_DTYPE[dt_str]
    nbytes = int(np.prod(shape, dtype=np.int64)) * itemsize
    header[name] = {"dtype": dt_str, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
    expected_sizes.append((np.dtype(np_dt), shape, nbytes))
    offset += nbytes

  # Check free disk space with 1 GiB safety margin
  free_bytes = shutil.disk_usage(out_path.parent).free
  need_bytes = offset + (1 << 30)
  if free_bytes < need_bytes:
    raise RuntimeError(
      f"Insufficient disk space in {out_path.parent}: need {need_bytes / (1 << 30):.2f} GiB, "
      f"only {free_bytes / (1 << 30):.2f} GiB free"
    )

  hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  pad = (-len(hdr_bytes)) % 8
  if pad:
    hdr_bytes += b" " * pad

  tmp_path = out_path.with_name(out_path.name + ".tmp")
  t0 = time.perf_counter()
  written = 0
  try:
    with open(tmp_path, "wb") as f:
      f.write(struct.pack("<Q", len(hdr_bytes)))
      f.write(hdr_bytes)
      for idx, ((name, _, _, producer), (np_dt, shape, nbytes)) in enumerate(zip(specs, expected_sizes)):
        arr = np.ascontiguousarray(producer())
        if arr.dtype != np_dt or arr.shape != shape or arr.nbytes != nbytes:
          raise ValueError(
            f"Tensor {name}: got dtype={arr.dtype} shape={arr.shape} ({arr.nbytes} B), "
            f"expected dtype={np_dt} shape={shape} ({nbytes} B)"
          )
        f.write(memoryview(arr).cast("B"))
        written += nbytes
        del arr
        if (idx + 1) % 64 == 0 or idx + 1 == len(specs):
          dt = time.perf_counter() - t0
          print(
            f"  [{out_path.name}] {idx + 1}/{len(specs)} tensors "
            f"({written / (1 << 30):.2f} / {offset / (1 << 30):.2f} GiB, {dt:.1f}s)",
            flush=True,
          )
    os.replace(tmp_path, out_path)
  except BaseException:
    if tmp_path.exists():
      tmp_path.unlink()
    raise
  return 8 + len(hdr_bytes) + offset


# =============================================================================
# Inkling 2 Mini Packer
# =============================================================================

def pack_inkling(src_path: Path | None = None, dst_dir: Path | None = None, *, force: bool = False) -> None:
  import torch
  from safetensors import safe_open

  base = WEIGHTS_DIR / "inkling-2-mini"
  src_path = src_path or (base / "tt.safetensors")
  dst_dir = dst_dir or (base / "bh_packed")
  model_out = dst_dir / "model.safetensors"
  bfp8_out = dst_dir / "dense_bfp8.safetensors"

  if not force and model_out.exists() and bfp8_out.exists():
    print(f"Inkling bh_packed already exists at {dst_dir} (use --force to overwrite)", flush=True)
    return

  cfg = json.loads((base / "nvfp4/config.json").read_text())["text_config"]
  n_layers = int(cfg["num_hidden_layers"])
  local_ids = set(cfg["local_layer_ids"])
  loop_range = range(cfg["loop_config"]["core_start"], cfg["loop_config"]["core_end"])
  vocab_size = int(cfg["vocab_size"])
  unpadded_vocab = int(cfg["unpadded_vocab_size"])
  vocab_blk = -(-unpadded_vocab // 64)  # 3126

  print(f"=== Packing Inkling 2 Mini: {src_path} -> {dst_dir} ===", flush=True)
  f_pt = safe_open(str(src_path), framework="pt")
  f_np = safe_open(str(src_path), framework="np")

  def get_pt(name: str):
    return f_pt.get_tensor("model.llm." + name)

  def taps(layer: int, name: str):
    return get_pt(f"layers.{layer}.{name}.weight").float()[:, 0].flip(-1).T

  expert_bits: dict[str, int] = {}
  specs: list[TensorSpec] = []
  bfp8_specs: list[TensorSpec] = []

  # Global norms, queries, embed, unembed
  specs.append(("embed_norm", "F32", (36, 4, 1, 16), lambda: get_pt("embed_norm.weight").float().numpy().reshape(36, 4, 1, 16)))
  specs.append(("norm", "F32", (36, 4, 1, 16), lambda: get_pt("norm.weight").float().numpy().reshape(36, 4, 1, 16)))
  specs.append(("output_query", "F32", (36, 4, 1, 16), lambda: get_pt("attn_res.output_query").float().numpy().reshape(36, 4, 1, 16)))

  def _make_mq():
    q = get_pt("middle_cycle_cross_pass_queries").float().numpy().reshape(-1, 2, 2304)
    kv = get_pt("middle_cycle_cross_pass_kv_queries").float().numpy().reshape(-1, 2, 2304)
    return np.ascontiguousarray(np.concatenate([q[:, :1], kv, q[:, 1:]], axis=1)).reshape(48, 36, 4, 1, 16)

  specs.append(("message_queries", "F32", (48, 36, 4, 1, 16), _make_mq))
  specs.append(("embed", "U16", (vocab_size, 36, 4, 1, 16), lambda: get_pt("embed.weight").view(torch.uint16).numpy().reshape(vocab_size, 36, 4, 1, 16)))

  def _make_unembed_bf16():
    return faces_bf16(get_pt("unembed.weight")[:unpadded_vocab], 4).reshape(vocab_blk, 18, 8, 4, 16, 16)

  specs.append(("unembed", "U16", (vocab_blk, 18, 8, 4, 16, 16), _make_unembed_bf16))
  bfp8_specs.append(("unembed", "U8", (vocab_blk, 18, 8, 4, 17, 16), lambda: bf16_faces_to_bfp8_t(_make_unembed_bf16())))

  for i in range(n_layers):
    full = i not in local_ids
    w13_shape = f_np.get_slice(f"model.llm.layers.{i}.mlp.experts.w13_weight").get_shape()
    bits = 8 if w13_shape[-1] == 1088 else 4
    expert_bits[str(i)] = bits
    bfp_rows = 17 if bits == 8 else 9
    qkv_blk = 271 if full else 269
    tail_blk = 3 if full else 1
    pre = f"layers.{i}."

    def _qkv_bf16(i=i, full=full, qkv_blk=qkv_blk):
      proj = [faces_bf16(get_pt(f"layers.{i}.attn.{n}.weight"), 2) for n in ("wq_du", "gate_attn", "wk_dv", "wv_dv", "wr_du", "attn_sink_proj")]
      if full:
        proj += [faces_bf16(get_pt(f"layers.{i}.attn.{n}_sconv.weight_proj"), 2) for n in "kv"]
      return np.ascontiguousarray(np.concatenate(proj, axis=0)).reshape(qkv_blk, 36, 4, 2, 16, 16)

    def _qkv_tail_tp2_bf16(i=i, full=full, tail_blk=tail_blk):
      sink = get_pt(f"layers.{i}.attn.attn_sink_proj.weight")
      ranks = []
      for r in (0, 1):
        parts = [faces_bf16(sink[r * 12 : (r + 1) * 12], 2)]
        if full:
          for n in "kv":
            wp = get_pt(f"layers.{i}.attn.{n}_sconv.weight_proj")
            parts.append(faces_bf16(wp[r * 16 : (r + 1) * 16], 2))
        ranks.append(np.concatenate(parts, axis=0))
      return np.ascontiguousarray(np.stack(ranks, axis=0)).reshape(2, tail_blk, 36, 4, 2, 16, 16)

    def _o_tp1(i=i):
      wo = get_pt(f"layers.{i}.attn.wo_ud.weight")
      return np.ascontiguousarray(faces_bf16(wo, 3).reshape(16, 3, 8, 24, 3, 16, 16).transpose(0, 2, 1, 3, 4, 5, 6))

    def _o_tp2(i=i):
      wo = get_pt(f"layers.{i}.attn.wo_ud.weight")
      ranks = [
        faces_bf16(wo[:, r * 1536 : (r + 1) * 1536].contiguous(), 3)
          .reshape(16, 3, 8, 12, 3, 16, 16)
          .transpose(0, 2, 1, 3, 4, 5, 6)
        for r in (0, 1)
      ]
      return np.ascontiguousarray(np.stack(ranks, axis=0))

    def _kv_conv(i=i, full=full):
      kv_c = torch.stack([get_pt(f"layers.{i}.attn.{n}_sconv.static_w").float() if full else taps(i, f"attn.{n}_sconv") for n in "kv"], 0)
      return np.ascontiguousarray(kv_c.reshape(2, 4, 8, 128).transpose(1, 2).numpy()).reshape(2, 8, 4, 2, 4, 1, 16)

    def _qkv_norms(i=i, full=full):
      return np.ascontiguousarray(
        torch.stack([get_pt(f"layers.{i}.{n}_input_norm.weight" if full else f"layers.{i}.attn_norm.weight").float() for n in "qkv"]).numpy()
      ).reshape(3, 36, 4, 1, 16)

    specs.extend([
      (pre + "bias", "F32", (1, 8, 1, 16), lambda i=i: get_pt(f"layers.{i}.mlp.gate.bias").float().numpy().reshape(1, 8, 1, 16)),
      (pre + "router", "U16", (8, 16, 9, 1, 16, 16), lambda i=i: faces_bf16(get_pt(f"layers.{i}.mlp.gate.weight"), 1).reshape(8, 16, 9, 1, 16, 16)),
      (pre + "o", "U16", (16, 8, 3, 24, 3, 16, 16), _o_tp1),
      (pre + "o_tp2", "U16", (2, 16, 8, 3, 12, 3, 16, 16), _o_tp2),
      (pre + "qkv", "U16", (qkv_blk, 36, 4, 2, 16, 16), _qkv_bf16),
      (pre + "qkv_tail_tp2", "U16", (2, tail_blk, 36, 4, 2, 16, 16), _qkv_tail_tp2_bf16),
      (pre + "q_scale", "F32", (24, 2, 4, 1, 16), lambda i=i: get_pt(f"layers.{i}.attn.q_l2_clip.scale").float().numpy().reshape(24, 2, 4, 1, 16)),
      (pre + "r_scale", "F32", (24, 1, 16), lambda i=i: get_pt(f"layers.{i}.attn.rel_l2_clip.scale").float().numpy().reshape(24, 1, 16)),
      (pre + "rel", "U16", (16, 68, 16, 16), lambda i=i: rel_faces(get_pt(f"layers.{i}.attn.rel_logits_proj.proj"))),
      (pre + "attn_conv", "F32", (16, 4, 3, 3, 1, 16), lambda i=i: np.ascontiguousarray(taps(i, "attn_sconv").reshape(4, 16, 3, 3, 16).transpose(0, 1).numpy()).reshape(16, 4, 3, 3, 1, 16)),
      (pre + "mlp_conv", "F32", (72, 4, 2, 1, 16), lambda i=i: np.ascontiguousarray(taps(i, "mlp_sconv").reshape(4, 72, 2, 16).transpose(0, 1).numpy()).reshape(72, 4, 2, 1, 16)),
      (pre + "mlp_conv_tp2", "F32", (16, 4, 3, 3, 1, 16), lambda i=i: np.ascontiguousarray(taps(i, "mlp_sconv").reshape(4, 16, 3, 3, 16).transpose(0, 1).numpy()).reshape(16, 4, 3, 3, 1, 16)),
      (pre + "kv_conv", "F32", (2, 8, 4, 2, 4, 1, 16), _kv_conv),
      (pre + "qkv_norms", "F32", (3, 36, 4, 1, 16), _qkv_norms),
      (pre + "mlp_norm", "F32", (1, 36, 4, 1, 16), lambda i=i: get_pt(f"layers.{i}.mlp_norm.weight").float().numpy().reshape(1, 36, 4, 1, 16)),
      (pre + "w13", "U8", (128, 2, 18, 12, 12, 4, bfp_rows, 16), lambda i=i, br=bfp_rows: f_np.get_tensor(f"model.llm.layers.{i}.mlp.experts.w13_weight").reshape(128, 2, 18, 12, 12, 4, br, 16)),
      (pre + "w2", "U8", (128, 36, 6, 12, 4, bfp_rows, 16), lambda i=i, br=bfp_rows: f_np.get_tensor(f"model.llm.layers.{i}.mlp.experts.w2_weight").reshape(128, 36, 6, 12, 4, br, 16)),
      (pre + "mlp_query", "F32", (1, 36, 4, 1, 16), lambda i=i: get_pt(f"attn_res.mlp_queries.{i}").float().numpy().reshape(1, 36, 4, 1, 16)),
    ])
    if i > 0:
      aq_rows = 3 if full else 1
      specs.append((pre + "attn_query", "F32", (aq_rows, 36, 4, 1, 16), lambda i=i, r=aq_rows: get_pt(f"attn_res.attn_queries.{i - 1}").float().numpy().reshape(r, 36, 4, 1, 16)))
    if i in loop_range:
      for who, names in (("akv", ("attn", "k", "v")), ("mlp", ("mlp",))):
        n_ctrl = len(names)
        specs.append((
          pre + who + "_down", "U16", (n_ctrl * 36, 8, 4, 16, 16),
          lambda i=i, names=names: np.ascontiguousarray(
            np.concatenate([faces_bf16(get_pt(f"layers.{i}.controllers.{c}.down_weight"), 4).reshape(36, 8, 4, 16, 16) for c in names], axis=0)
          ),
        ))
        specs.append((
          pre + who + "_fg", "U16", (n_ctrl * 36, 2, 4, 4, 16, 16),
          lambda i=i, names=names: np.ascontiguousarray(
            np.concatenate([np.stack([faces_bf16(get_pt(f"layers.{i}.controllers.{c}.{w}_weight"), 4) for w in ("forget", "gain")], axis=1) for c in names], axis=0)
          ),
        ))

    bfp8_specs.append((pre + "qkv", "U8", (qkv_blk, 36, 4, 2, 17, 16), lambda fn=_qkv_bf16: bf16_faces_to_bfp8_t(fn())))
    bfp8_specs.append((pre + "qkv_tail_tp2", "U8", (2, tail_blk, 36, 4, 2, 17, 16), lambda fn=_qkv_tail_tp2_bf16: bf16_faces_to_bfp8_t(fn())))

  meta = {
    "format": "blackhole_packed_v1",
    "model": "inkling-2-mini",
    "source": src_path.name,
    "expert_bits": json.dumps(expert_bits),
  }
  sz_main = write_safetensors_streaming(model_out, specs, meta)
  sz_bfp8 = write_safetensors_streaming(bfp8_out, bfp8_specs, {**meta, "variant": "dense_bfp8"})
  print(
    f"Inkling 2 Mini packed OK: {model_out} ({sz_main / (1 << 30):.2f} GiB), "
    f"{bfp8_out} ({sz_bfp8 / (1 << 30):.2f} GiB)",
    flush=True,
  )


# =============================================================================
# Qwen 3.8 27B Packer
# =============================================================================

def pack_qwen(src_path: Path | None = None, dst_dir: Path | None = None, *, force: bool = False) -> None:
  import torch
  from safetensors import safe_open

  base = WEIGHTS_DIR / "qwen3.8-27b"
  src_path = src_path or (base / "mixed_bfp4mlp_bfp8down_bfp8attn/model.safetensors")
  dst_dir = dst_dir or (base / "bh_packed")
  model_out = dst_dir / "model.safetensors"

  if not force and model_out.exists():
    print(f"Qwen 3.8 27B bh_packed already exists at {model_out} (use --force to overwrite)", flush=True)
    return

  with open(src_path, "rb") as f:
    hl = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hl))
  bfp_formats: dict[str, str] = json.loads(hdr["__metadata__"]["blackhole.formats"])

  print(f"=== Packing Qwen 3.8 27B: {src_path} -> {model_out} ===", flush=True)
  f_pt = safe_open(str(src_path), framework="pt")
  f_np = safe_open(str(src_path), framework="np")

  specs: list[TensorSpec] = []
  down_dtypes: dict[str, str] = {}

  specs.append(("norm", "F32", (80, 4, 1, 16), lambda: f_pt.get_tensor("model.language_model.norm.weight").float().numpy().reshape(80, 4, 1, 16)))
  specs.append(("embed", "U16", (248320, 80, 4, 1, 16), lambda: f_pt.get_tensor("model.language_model.embed_tokens.weight").view(torch.uint16).numpy().reshape(248320, 80, 4, 1, 16)))
  specs.append(("lm_head", "U16", (3880, 320, 4, 16, 16), lambda: faces_bf16(f_pt.get_tensor("lm_head.weight"), 4)))

  for i in range(64):
    full = (i + 1) % 4 == 0
    src_pre = f"model.language_model.layers.{i}."
    dst_pre = f"layers.{i}."
    down_fmt = bfp_formats.get(src_pre + "mlp.down_proj.weight", "bfp8_b")
    down_is_bfp8 = down_fmt == "bfp8_b"
    down_dtypes[str(i)] = "bfp8" if down_is_bfp8 else "bfp4"
    down_rows = 17 if down_is_bfp8 else 9

    def _w_gu(sp=src_pre):
      wg = repack_kn32_to_n64_k16(f_np.get_tensor(sp + "mlp.gate_proj.weight"))
      wu = repack_kn32_to_n64_k16(f_np.get_tensor(sp + "mlp.up_proj.weight"))
      return np.ascontiguousarray(np.stack([wg, wu], axis=1)).reshape(272, 2, 320, 4, 9, 16)

    def _w_down(sp=src_pre, dr=down_rows):
      return repack_kn32_to_n64_k16(f_np.get_tensor(sp + "mlp.down_proj.weight")).reshape(80, 1088, 4, dr, 16)

    specs.extend([
      (dst_pre + "in_norm", "F32", (80, 4, 1, 16), lambda sp=src_pre: f_pt.get_tensor(sp + "input_layernorm.weight").float().numpy().reshape(80, 4, 1, 16)),
      (dst_pre + "post_norm", "F32", (80, 4, 1, 16), lambda sp=src_pre: f_pt.get_tensor(sp + "post_attention_layernorm.weight").float().numpy().reshape(80, 4, 1, 16)),
      (dst_pre + "w_gu", "U8", (272, 2, 320, 4, 9, 16), _w_gu),
      (dst_pre + "w_down", "U8", (80, 1088, 4, down_rows, 16), _w_down),
    ])

    if full:
      def _w_qkvg(sp=src_pre):
        q_raw = f_np.get_tensor(sp + "self_attn.q_proj.weight").reshape(160, 24, 2, 8, 1088)
        q_only = q_raw[:, :, 0].reshape(160, 192, 1088)
        g_only = q_raw[:, :, 1].reshape(160, 192, 1088)
        k_raw = f_np.get_tensor(sp + "self_attn.k_proj.weight")
        v_raw = f_np.get_tensor(sp + "self_attn.v_proj.weight")
        return np.ascontiguousarray(np.concatenate([
          repack_kn32_to_n64_k16(q_only),
          repack_kn32_to_n64_k16(g_only),
          repack_kn32_to_n64_k16(k_raw),
          repack_kn32_to_n64_k16(v_raw),
        ], axis=0)).reshape(224, 320, 4, 17, 16)

      specs.extend([
        (dst_pre + "w_qkvg", "U8", (224, 320, 4, 17, 16), _w_qkvg),
        (dst_pre + "w_o", "U8", (80, 384, 4, 17, 16), lambda sp=src_pre: repack_kn32_to_n64_k16(f_np.get_tensor(sp + "self_attn.o_proj.weight")).reshape(80, 384, 4, 17, 16)),
        (dst_pre + "q_norm", "F32", (16, 1, 16), lambda sp=src_pre: f_pt.get_tensor(sp + "self_attn.q_norm.weight").float().numpy().reshape(16, 1, 16)),
        (dst_pre + "k_norm", "F32", (16, 1, 16), lambda sp=src_pre: f_pt.get_tensor(sp + "self_attn.k_norm.weight").float().numpy().reshape(16, 1, 16)),
      ])
    else:
      def _w_qkvz(sp=src_pre):
        qkv_raw = f_np.get_tensor(sp + "linear_attn.in_proj_qkv.weight")
        z_raw = f_np.get_tensor(sp + "linear_attn.in_proj_z.weight")
        return np.ascontiguousarray(np.concatenate([
          repack_kn32_to_n64_k16(qkv_raw[:, :64]),
          repack_kn32_to_n64_k16(qkv_raw[:, 64:128]),
          repack_kn32_to_n64_k16(qkv_raw[:, 128:320]),
          repack_kn32_to_n64_k16(z_raw),
        ], axis=0)).reshape(256, 320, 4, 17, 16)

      def _w_ba(sp=src_pre):
        b_pt = f_pt.get_tensor(sp + "linear_attn.in_proj_b.weight")
        a_pt = f_pt.get_tensor(sp + "linear_attn.in_proj_a.weight")
        return np.ascontiguousarray(np.concatenate([faces_bf16(b_pt, 4), faces_bf16(a_pt, 4)], axis=0))

      def _w_ba_tp2(sp=src_pre):
        b_pt = f_pt.get_tensor(sp + "linear_attn.in_proj_b.weight")
        a_pt = f_pt.get_tensor(sp + "linear_attn.in_proj_a.weight")
        return np.ascontiguousarray(np.stack([
          np.concatenate([faces_bf16(b_pt[r * 24 : (r + 1) * 24], 4), faces_bf16(a_pt[r * 24 : (r + 1) * 24], 4)], axis=0)
          for r in (0, 1)
        ], axis=0))

      def _conv_w(sp=src_pre):
        cw = f_pt.get_tensor(sp + "linear_attn.conv1d.weight").float().squeeze(1).numpy()
        return np.ascontiguousarray(cw.reshape(160, 4, 16, 4).transpose(0, 3, 1, 2).reshape(160, 4, 4, 1, 16))

      def _a_neg(sp=src_pre):
        a_log = f_pt.get_tensor(sp + "linear_attn.A_log").float().numpy()
        return np.ascontiguousarray(np.pad(-np.exp(a_log), (0, 16)).reshape(4, 1, 16))

      def _a_neg_tp2(sp=src_pre):
        a_log = f_pt.get_tensor(sp + "linear_attn.A_log").float().numpy()
        return np.ascontiguousarray(np.stack([np.pad(-np.exp(a_log[r * 24 : (r + 1) * 24]), (0, 40)).reshape(4, 1, 16) for r in (0, 1)], axis=0))

      def _dt_bias(sp=src_pre):
        dt_b = f_pt.get_tensor(sp + "linear_attn.dt_bias").float().numpy()
        return np.ascontiguousarray(np.pad(dt_b, (0, 16)).reshape(4, 1, 16))

      def _dt_bias_tp2(sp=src_pre):
        dt_b = f_pt.get_tensor(sp + "linear_attn.dt_bias").float().numpy()
        return np.ascontiguousarray(np.stack([np.pad(dt_b[r * 24 : (r + 1) * 24], (0, 40)).reshape(4, 1, 16) for r in (0, 1)], axis=0))

      specs.extend([
        (dst_pre + "w_qkvz", "U8", (256, 320, 4, 17, 16), _w_qkvz),
        (dst_pre + "w_ba", "U16", (2, 320, 4, 16, 16), _w_ba),
        (dst_pre + "w_ba_tp2", "U16", (2, 2, 320, 4, 16, 16), _w_ba_tp2),
        (dst_pre + "w_out", "U8", (80, 384, 4, 17, 16), lambda sp=src_pre: repack_kn32_to_n64_k16(f_np.get_tensor(sp + "linear_attn.out_proj.weight")).reshape(80, 384, 4, 17, 16)),
        (dst_pre + "conv_w", "F32", (160, 4, 4, 1, 16), _conv_w),
        (dst_pre + "A_neg", "F32", (4, 1, 16), _a_neg),
        (dst_pre + "A_neg_tp2", "F32", (2, 4, 1, 16), _a_neg_tp2),
        (dst_pre + "dt_bias", "F32", (4, 1, 16), _dt_bias),
        (dst_pre + "dt_bias_tp2", "F32", (2, 4, 1, 16), _dt_bias_tp2),
        (dst_pre + "gdn_norm", "F32", (8, 1, 16), lambda sp=src_pre: f_pt.get_tensor(sp + "linear_attn.norm.weight").float().numpy().reshape(8, 1, 16)),
      ])

  meta = {
    "format": "blackhole_packed_v1",
    "model": "qwen3.8-27b",
    "source": str(src_path.relative_to(base)) if src_path.is_relative_to(base) else src_path.name,
    "down_dtypes": json.dumps(down_dtypes),
  }
  sz = write_safetensors_streaming(model_out, specs, meta)
  print(f"Qwen 3.8 27B packed OK: {model_out} ({sz / (1 << 30):.2f} GiB)", flush=True)


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--model", choices=("inkling", "qwen", "all"), default="all")
  ap.add_argument("--src", type=Path, default=None, help="Optional source safetensors path (single-model mode)")
  ap.add_argument("--dst", type=Path, default=None, help="Optional destination directory (single-model mode)")
  ap.add_argument("--force", action="store_true", help="Overwrite existing bh_packed outputs")
  args = ap.parse_args()

  if args.model in ("inkling", "all"):
    pack_inkling(args.src if args.model == "inkling" else None, args.dst if args.model == "inkling" else None, force=args.force)
  if args.model in ("qwen", "all"):
    pack_qwen(args.src if args.model == "qwen" else None, args.dst if args.model == "qwen" else None, force=args.force)


if __name__ == "__main__":
  main()
