"""Qwen 3.8 27B v4 model driver (TP=1 & TP=2, live & offline), PyTorch reference layer, and verification."""
from __future__ import annotations
import json
import struct
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tinybh import Buffer, CommandGraph, Param, dtypes, get_card, get_cluster
from infserver.backend import SamplingParams
from infserver.models.common import OfflineGraph, enqueue_op, read_block_slices, upload_buffer, zero_tiles
from infserver.models.qwen3_8_27b.kernels import (
  CONV_DIM,
  D,
  D_BLK,
  DEFAULT_WEIGHTS,
  DT,
  EPS,
  GDN_REP,
  GQA,
  H_KV,
  H_Q,
  HALF_VOCAB,
  HALF_VOCAB_BLK,
  HD,
  HD_T,
  INTER,
  KD,
  KD_T,
  KH,
  MAX_MODEL_CTX,
  N_LAYERS,
  ROPE_DIM,
  ROPE_HALF_T,
  VD,
  VD_T,
  VH,
  VOCAB,
  WEIGHTS_ROOT,
  causal_mask_table,
  dequant_n64_k16,
  is_full_attn,
  lane_select_table,
  make_ba_proj,
  make_centered_rmsnorm,
  make_embed_token,
  make_gdn_conv4_decode,
  make_gdn_gated_rms,
  make_gdn_state_decode,
  make_gemv,
  make_gemv_res,
  make_gqa_gated_attend,
  make_kv_cache_append,
  make_qk_centered_partial_rope,
  make_swiglu_gu,
  rope_tables,
  row_select_table,
)
from infserver.sampler import make_rng, sample_token


class Qwen3_8_27B:
  """Qwen 3.8 27B v4 runtime driver (TP=1 and TP=2 Ethernet, plus offline graph lowering)."""

  def __init__(
    self,
    *,
    tp: int = 1,
    max_ctx: int = 4096,
    weights_name: str = DEFAULT_WEIGHTS,
    layers: list[int] | None = None,
    head: bool = True,
    offline: bool = False,
  ):
    assert tp in (1, 2), "tp must be 1 or 2"
    assert max_ctx % 16 == 0 and 16 <= max_ctx <= MAX_MODEL_CTX
    self.tp = tp
    self.max_ctx = max_ctx
    self.max_blk = max_ctx // 16
    self.offline = offline
    self.h_q, self.h_kv = H_Q // tp, H_KV // tp
    self.kh, self.vh = KH // tp, VH // tp
    self.conv_t = (2 * self.kh * KD + self.vh * VD) // 16
    self.conv_blk = self.conv_t // 4
    self.z_t = (self.vh * VD) // 16
    self.z_blk = self.z_t // 4
    self.qkvz_blk = self.conv_blk + self.z_blk
    self.qkvg_heads = 2 * self.h_q + 2 * self.h_kv
    self.qkvg_blk = self.qkvg_heads * (HD_T // 4)
    self.inter_blk = (INTER // tp) // 64
    self.inter_t = (INTER // tp) // 16
    self.layer_ids = list(range(N_LAYERS) if layers is None else layers)

    self.weights_dir = WEIGHTS_ROOT / weights_name
    self.safetensors_path = self.weights_dir / "model.safetensors"
    self.down_dtypes: dict[int, str] = {}
    if self.safetensors_path.exists():
      with open(self.safetensors_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
      meta = hdr.get("__metadata__", {})
      if not offline and meta.get("format") != "blackhole_packed_v1":
        raise ValueError(
          f"Expected blackhole_packed_v1 weights at {self.safetensors_path}, got {meta.get('format')!r}. "
          "Run `python3 -m infserver.models.pack_weights --model qwen`."
        )
      if "down_dtypes" in meta:
        self.down_dtypes = {int(k): str(v) for k, v in json.loads(meta["down_dtypes"]).items()}
    elif not offline:
      raise FileNotFoundError(
        f"Pre-packed Qwen 3.8 27B weights not found: {self.safetensors_path}. "
        "Run `python3 -m infserver.models.pack_weights --model qwen`."
      )

    t0 = time.perf_counter()
    if offline:
      self.cluster = None
      self.devices = list(range(tp))
    elif tp == 2:
      self.cluster = get_cluster()
      self.devices = list(self.cluster.cards[:2])
    else:
      self.cluster = None
      self.devices = [get_card(0)]

    self.ranks = [self._init_rank(r, head=head) for r in range(tp)]
    if not offline:
      print(
        f"Loaded Qwen3.8-27B ({weights_name}, tp={tp}, max_ctx={max_ctx}, "
        f"{len(self.layer_ids)} layers) in {time.perf_counter() - t0:.2f}s",
        flush=True,
      )

  def _down_dtype(self, i: int):
    return dtypes.bfp8 if self.down_dtypes.get(i, "bfp8") == "bfp8" else dtypes.bfp4

  def _init_rank(self, rank: int, *, head: bool) -> SimpleNamespace:
    dev = self.devices[rank]
    cl = self.cluster
    tp = self.tp

    if self.offline:
      desc = lambda shp, dt=dtypes.f32, fc=16, nm="": Buffer((*shp, fc, 16), dt, name=f"r{rank}.{nm}")
      cos_t = desc((self.max_ctx, ROPE_HALF_T), dtypes.f32, 1, "cos")
      sin_t = desc((self.max_ctx, ROPE_HALF_T), dtypes.f32, 1, "sin")
      mask_t = desc((17,), dtypes.f32, 1, "mask_tab")
      row_mask_t = desc((16,), dtypes.f32, 16, "row_mask_tab")
      lane_mask_t = desc((16,), dtypes.f32, 1, "lane_mask_tab")
      final_norm = desc((D_BLK, 4), dtypes.f32, 1, "norm")
      if head:
        embed_lo = desc((HALF_VOCAB, D_BLK, 4), dtypes.bf16, 1, "embed_lo")
        embed_hi = desc((HALF_VOCAB, D_BLK, 4), dtypes.bf16, 1, "embed_hi")
        lm_head = (
          (desc((HALF_VOCAB_BLK, DT, 4), dtypes.bf16, 16, "lm_head"),)
          if tp == 2
          else (
            desc((HALF_VOCAB_BLK, DT, 4), dtypes.bf16, 16, "lm_head_0"),
            desc((HALF_VOCAB_BLK, DT, 4), dtypes.bf16, 16, "lm_head_1"),
          )
        )
      else:
        embed_lo = embed_hi = lm_head = None
      layers = {i: self._abstract_layer(i, desc) for i in self.layer_ids}
      h = desc((D_BLK, 4), dtypes.f32, 1, "h")
      caches = {}
      for i in self.layer_ids:
        if is_full_attn(i):
          caches[i] = SimpleNamespace(
            k=desc((self.max_blk, self.h_kv, HD_T // 4, 4), dtypes.bf16, 16, f"l{i}.k"),
            v=desc((self.max_blk, self.h_kv, HD_T // 4, 4), dtypes.bf16, 16, f"l{i}.v"),
          )
        else:
          caches[i] = SimpleNamespace(
            conv=desc((3, self.conv_blk, 4), dtypes.f32, 1, f"l{i}.conv"),
            S=desc((self.vh, VD_T, KD_T), dtypes.f32, 16, f"l{i}.S"),
          )
      return SimpleNamespace(
        rank=rank, dev=dev, cos=cos_t, sin=sin_t, mask_tab=mask_t, row_mask_tab=row_mask_t,
        lane_mask_tab=lane_mask_t, embed_lo=embed_lo, embed_hi=embed_hi, norm=final_norm,
        lm_head=lm_head, layers=layers, h=h, caches=caches,
      )

    from safetensors import safe_open

    up = lambda arr, **kw: upload_buffer(arr, device=dev, cluster=cl, **kw)
    cos_np, sin_np = rope_tables(self.max_ctx)
    cos_t = up(cos_np, shape=(self.max_ctx, ROPE_HALF_T, 1, 16))
    sin_t = up(sin_np, shape=(self.max_ctx, ROPE_HALF_T, 1, 16))
    mask_t = up(causal_mask_table(), shape=(17, 1, 16))
    row_mask_t = up(row_select_table(), shape=(16, 16, 16))
    lane_mask_t = up(lane_select_table(), shape=(16, 1, 16))

    f = safe_open(str(self.safetensors_path), framework="np")
    final_norm = up(f.get_tensor("norm"), shape=(D_BLK, 4, 1, 16))
    if head:
      emb_sl = f.get_slice("embed")
      embed_lo = up(emb_sl[:HALF_VOCAB], dtype=dtypes.bf16, shape=(HALF_VOCAB, D_BLK, 4, 1, 16))
      embed_hi = up(emb_sl[HALF_VOCAB:], dtype=dtypes.bf16, shape=(HALF_VOCAB, D_BLK, 4, 1, 16))
      lm_sl = f.get_slice("lm_head")
      if tp == 2:
        lm_head = (
          up(lm_sl[rank * HALF_VOCAB_BLK : (rank + 1) * HALF_VOCAB_BLK], dtype=dtypes.bf16, shape=(HALF_VOCAB_BLK, DT, 4, 16, 16)),
        )
      else:
        lm_head = (
          up(lm_sl[:HALF_VOCAB_BLK], dtype=dtypes.bf16, shape=(HALF_VOCAB_BLK, DT, 4, 16, 16)),
          up(lm_sl[HALF_VOCAB_BLK:], dtype=dtypes.bf16, shape=(HALF_VOCAB_BLK, DT, 4, 16, 16)),
        )
    else:
      embed_lo = embed_hi = lm_head = None

    layers = {i: self._load_layer(i, rank, f, dev, cl) for i in self.layer_ids}
    h = Buffer.zeros((D_BLK, 4, 1, 16), dtypes.f32, device=dev)

    caches = {}
    for i in self.layer_ids:
      if is_full_attn(i):
        caches[i] = SimpleNamespace(
          k=Buffer.zeros((self.max_blk, self.h_kv, HD_T // 4, 4, 16, 16), dtypes.bf16, device=dev),
          v=Buffer.zeros((self.max_blk, self.h_kv, HD_T // 4, 4, 16, 16), dtypes.bf16, device=dev),
        )
      else:
        caches[i] = SimpleNamespace(
          conv=Buffer.zeros((3, self.conv_blk, 4, 1, 16), dtypes.f32, device=dev),
          S=Buffer.zeros((self.vh, VD_T, KD_T, 16, 16), dtypes.f32, device=dev),
        )

    return SimpleNamespace(
      rank=rank, dev=dev, cos=cos_t, sin=sin_t, mask_tab=mask_t, row_mask_tab=row_mask_t,
      lane_mask_tab=lane_mask_t, embed_lo=embed_lo, embed_hi=embed_hi, norm=final_norm,
      lm_head=lm_head, layers=layers, h=h, caches=caches,
    )

  def _abstract_layer(self, i: int, desc) -> SimpleNamespace:
    down_dt = self._down_dtype(i)
    base = dict(
      full=is_full_attn(i),
      down_fid=2 if down_dt is dtypes.bfp8 else 1,
      in_norm=desc((D_BLK, 4), dtypes.f32, 1, f"l{i}.in_norm"),
      post_norm=desc((D_BLK, 4), dtypes.f32, 1, f"l{i}.post_norm"),
      w_gu=desc((self.inter_blk, 2, DT, 4), dtypes.bfp4, 16, f"l{i}.w_gu"),
      w_down=desc((D_BLK, self.inter_t, 4), down_dt, 16, f"l{i}.w_down"),
    )
    if is_full_attn(i):
      base |= dict(
        w_qkvg=desc((self.qkvg_blk, DT, 4), dtypes.bfp8, 16, f"l{i}.w_qkvg"),
        w_o=desc((D_BLK, self.h_q * HD_T, 4), dtypes.bfp8, 16, f"l{i}.w_o"),
        q_norm=desc((HD_T,), dtypes.f32, 1, f"l{i}.q_norm"),
        k_norm=desc((HD_T,), dtypes.f32, 1, f"l{i}.k_norm"),
      )
    else:
      base |= dict(
        w_qkvz=desc((self.qkvz_blk, DT, 4), dtypes.bfp8, 16, f"l{i}.w_qkvz"),
        w_ba=desc((2, DT, 4), dtypes.bf16, 16, f"l{i}.w_ba"),
        w_out=desc((D_BLK, self.z_t, 4), dtypes.bfp8, 16, f"l{i}.w_out"),
        conv_w=desc((self.conv_blk, 4, 4), dtypes.f32, 1, f"l{i}.conv_w"),
        A_neg=desc((4,), dtypes.f32, 1, f"l{i}.A_neg"),
        dt_bias=desc((4,), dtypes.f32, 1, f"l{i}.dt_bias"),
        gdn_norm=desc((VD_T,), dtypes.f32, 1, f"l{i}.gdn_norm"),
      )
    return SimpleNamespace(**base)

  def _load_layer(self, i: int, rank: int, f, dev, cl) -> SimpleNamespace:
    tp = self.tp
    pre = f"layers.{i}."
    up = lambda arr, **kw: upload_buffer(arr, device=dev, cluster=cl, **kw)

    w_gu = f.get_tensor(pre + "w_gu") if tp == 1 else f.get_slice(pre + "w_gu")[rank * self.inter_blk : (rank + 1) * self.inter_blk]
    w_down = f.get_tensor(pre + "w_down") if tp == 1 else f.get_slice(pre + "w_down")[:, rank * self.inter_t : (rank + 1) * self.inter_t]
    down_dt = self._down_dtype(i)

    base = dict(
      full=is_full_attn(i),
      down_fid=2 if down_dt is dtypes.bfp8 else 1,
      in_norm=up(f.get_tensor(pre + "in_norm"), shape=(D_BLK, 4, 1, 16)),
      post_norm=up(f.get_tensor(pre + "post_norm"), shape=(D_BLK, 4, 1, 16)),
      w_gu=up(w_gu, dtype=dtypes.bfp4, shape=(self.inter_blk, 2, DT, 4, 16, 16)),
      w_down=up(w_down, dtype=down_dt, shape=(D_BLK, self.inter_t, 4, 16, 16)),
    )

    if is_full_attn(i):
      if tp == 1:
        w_qkvg = f.get_tensor(pre + "w_qkvg")
        w_o = f.get_tensor(pre + "w_o")
      else:
        w_qkvg = read_block_slices(
          f,
          pre + "w_qkvg",
          (
            (rank * 48, (rank + 1) * 48),
            (96 + rank * 48, 96 + (rank + 1) * 48),
            (192 + rank * 8, 192 + (rank + 1) * 8),
            (208 + rank * 8, 208 + (rank + 1) * 8),
          ),
        )
        o_k = self.h_q * HD_T
        w_o = f.get_slice(pre + "w_o")[:, rank * o_k : (rank + 1) * o_k]
      base |= dict(
        w_qkvg=up(w_qkvg, dtype=dtypes.bfp8, shape=(self.qkvg_blk, DT, 4, 16, 16)),
        w_o=up(w_o, dtype=dtypes.bfp8, shape=(D_BLK, self.h_q * HD_T, 4, 16, 16)),
        q_norm=up(f.get_tensor(pre + "q_norm"), shape=(HD_T, 1, 16)),
        k_norm=up(f.get_tensor(pre + "k_norm"), shape=(HD_T, 1, 16)),
      )
    else:
      if tp == 1:
        w_qkvz = f.get_tensor(pre + "w_qkvz")
        w_ba = f.get_tensor(pre + "w_ba")
        w_out = f.get_tensor(pre + "w_out")
        conv_w = f.get_tensor(pre + "conv_w")
        a_neg = f.get_tensor(pre + "A_neg")
        dt_bias = f.get_tensor(pre + "dt_bias")
      else:
        w_qkvz = read_block_slices(
          f,
          pre + "w_qkvz",
          (
            (rank * 16, (rank + 1) * 16),
            (32 + rank * 16, 32 + (rank + 1) * 16),
            (64 + rank * 48, 64 + (rank + 1) * 48),
            (160 + rank * 48, 160 + (rank + 1) * 48),
          ),
        )
        w_ba = f.get_slice(pre + "w_ba_tp2")[rank]
        w_out = f.get_slice(pre + "w_out")[:, rank * self.z_t : (rank + 1) * self.z_t]
        conv_w = read_block_slices(
          f,
          pre + "conv_w",
          (
            (rank * 16, (rank + 1) * 16),
            (32 + rank * 16, 32 + (rank + 1) * 16),
            (64 + rank * 48, 64 + (rank + 1) * 48),
          ),
        )
        a_neg = f.get_slice(pre + "A_neg_tp2")[rank]
        dt_bias = f.get_slice(pre + "dt_bias_tp2")[rank]

      base |= dict(
        w_qkvz=up(w_qkvz, dtype=dtypes.bfp8, shape=(self.qkvz_blk, DT, 4, 16, 16)),
        w_ba=up(w_ba, dtype=dtypes.bf16, shape=(2, DT, 4, 16, 16)),
        w_out=up(w_out, dtype=dtypes.bfp8, shape=(D_BLK, self.z_t, 4, 16, 16)),
        conv_w=up(conv_w, shape=(self.conv_blk, 4, 4, 1, 16)),
        A_neg=up(a_neg, shape=(4, 1, 16)),
        dt_bias=up(dt_bias, shape=(4, 1, 16)),
        gdn_norm=up(f.get_tensor(pre + "gdn_norm"), shape=(VD_T, 1, 16)),
      )
    return SimpleNamespace(**base)

  def build_reset_caches(self, g):
    """Enqueue on-device zeroing of all KV, GDN S, and GDN conv state buffers."""
    for r in self.ranks:
      for i, c in r.caches.items():
        if is_full_attn(i):
          enqueue_op(g, zero_tiles, c.k.view(-1, 16, 16))
          enqueue_op(g, zero_tiles, c.v.view(-1, 16, 16))
        else:
          enqueue_op(g, zero_tiles, c.conv.view(-1, 16, 16))
          enqueue_op(g, zero_tiles, c.S.view(-1, 16, 16))

  def reset_caches(self):
    g = CommandGraph(self.cluster)
    self.build_reset_caches(g)
    g.compile().run(wait=True)

  def enqueue_layer(self, g, i: int, pos: int | Param, scratch: list[Buffer]):
    """Append one decode layer across all TP ranks into `g` (CommandGraph or OfflineGraph)."""
    k_rms = make_centered_rmsnorm(D_BLK, 20)
    k_qkvg = make_gemv(112, slab=16, fidelity=2)
    k_qkvz = make_gemv(128, slab=16, fidelity=2)
    k_ba = make_ba_proj(DT, k_splits=10, slab=16)
    k_out_res = make_gemv_res(D_BLK, slab=16, fidelity=2, tp=self.tp)
    k_gu = make_swiglu_gu(136, slab=16)
    k_qk_rope = make_qk_centered_partial_rope(self.h_q, self.h_kv, HD_T, ROPE_HALF_T)
    k_kv_upd = make_kv_cache_append(self.h_q, self.h_kv, HD_T)
    k_attend = make_gqa_gated_attend(self.h_q, self.h_kv, HD_T, dynamic_blocks=True)
    k_conv = make_gdn_conv4_decode(80)
    k_gdn = make_gdn_state_decode(self.kh, self.vh, KD_T, VD_T)
    k_gdn_rms = make_gdn_gated_rms(self.vh, VD_T, self.conv_blk)

    for r in self.ranks:
      l, c = r.layers[i], r.caches[i]
      xn = enqueue_op(g, k_rms, r.h, l.in_norm)
      scratch.append(xn)
      if l.full:
        qkvg = enqueue_op(g, k_qkvg, xn, l.w_qkvg)
        qk_rot = enqueue_op(g, k_qk_rope, qkvg, l.q_norm, l.k_norm, r.cos, r.sin, pos)
        enqueue_op(g, k_kv_upd, c.k, c.v, qk_rot, qkvg, r.row_mask_tab, pos)
        attn_out = enqueue_op(g, k_attend, qk_rot, qkvg, c.k, c.v, r.mask_tab, pos)
        enqueue_op(g, k_out_res, attn_out, l.w_o, r.h)
        scratch.extend((qkvg, qk_rot, attn_out))
      else:
        qkvz = enqueue_op(g, k_qkvz, xn, l.w_qkvz)
        ba = enqueue_op(g, k_ba, xn, l.w_ba)
        qkv_conv, _ = enqueue_op(g, k_conv, qkvz, c.conv, l.conv_w)
        _, o_raw = enqueue_op(g, k_gdn, c.S, qkv_conv, ba, l.A_neg, l.dt_bias, r.lane_mask_tab)
        gdn_out = enqueue_op(g, k_gdn_rms, o_raw, qkvz, l.gdn_norm)
        enqueue_op(g, k_out_res, gdn_out, l.w_out, r.h)
        scratch.extend((qkvz, ba, qkv_conv, o_raw, gdn_out))

      xn2 = enqueue_op(g, k_rms, r.h, l.post_norm)
      act = enqueue_op(g, k_gu, xn2, l.w_gu)
      k_down = make_gemv_res(D_BLK, slab=16, fidelity=l.down_fid, tp=self.tp)
      enqueue_op(g, k_down, act, l.w_down, r.h)
      scratch.extend((xn2, act))

  def build_decode_body(self, g, tok: Param, pos: Param) -> list[Buffer]:
    scratch: list[Buffer] = []
    k_emb = make_embed_token(HALF_VOCAB, D_BLK, 20)
    for r in self.ranks:
      enqueue_op(g, k_emb, r.embed_lo, r.embed_hi, r.h, tok)
    for i in self.layer_ids:
      self.enqueue_layer(g, i, pos, scratch)
    return scratch

  def build_head(self, g) -> tuple[list[Buffer], list[Buffer]]:
    k_rms = make_centered_rmsnorm(D_BLK, 20)
    k_lm = make_gemv(97, slab=16, fidelity=None)
    scratch: list[Buffer] = []
    logit_bufs: list[Buffer] = []
    for r in self.ranks:
      xn = enqueue_op(g, k_rms, r.h, r.norm)
      scratch.append(xn)
      for w_part in r.lm_head:
        lg = enqueue_op(g, k_lm, xn, w_part)
        logit_bufs.append(lg)
    return logit_bufs, scratch

  def read_logits(self, logit_bufs: list[Buffer]) -> np.ndarray:
    parts = [b.numpy(raw=True).reshape(-1) for b in logit_bufs]
    return np.concatenate(parts, axis=0)

  def generate(
    self,
    prompt_ids: list[int],
    max_new_tokens: int,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    seed: int | None = None,
  ) -> tuple[list[int], dict]:
    """Run prompt prefill + autoregressive decode using compiled zero-reallocation v4 CommandGraphs."""
    assert len(prompt_ids) > 0 and len(prompt_ids) + max_new_tokens <= self.max_ctx
    self.reset_caches()
    params = SamplingParams(
      max_tokens=max(1, max_new_tokens),
      temperature=temperature,
      top_k=top_k,
      top_p=top_p,
      min_p=min_p,
      repetition_penalty=repetition_penalty,
      seed=seed,
    )
    rng = make_rng(seed)

    tok_p = Param("tok", "i", bounds=(0, VOCAB - 1))
    pos_p = Param("pos", "i", bounds=(0, self.max_ctx - 1))

    body_g = CommandGraph(self.cluster)
    body_scratch = self.build_decode_body(body_g, tok_p, pos_p)
    body_run = body_g.compile()

    head_g = CommandGraph(self.cluster)
    logit_bufs, head_scratch = self.build_head(head_g)
    head_run = head_g.compile(outputs=logit_bufs)

    try:
      t_pre0 = time.perf_counter()
      for p, tid in enumerate(prompt_ids):
        body_run.run({"tok": int(tid), "pos": p}, wait=True)
      if max_new_tokens <= 0:
        t_pre = time.perf_counter() - t_pre0
        return [], dict(prefill_tokens=len(prompt_ids), prefill_s=t_pre, prefill_tok_s=len(prompt_ids) / max(t_pre, 1e-9), decode_ms=0.0)
      head_run.run(wait=True)
      t_pre = time.perf_counter() - t_pre0

      seen = list(prompt_ids)
      nxt = sample_token(self.read_logits(logit_bufs), params, seen, rng)
      generated = [nxt]
      seen.append(nxt)

      step_times: list[float] = []
      for step in range(max_new_tokens - 1):
        p = len(prompt_ids) + step
        t0 = time.perf_counter()
        body_run.run({"tok": int(nxt), "pos": p}, wait=True)
        head_run.run(wait=True)
        nxt = sample_token(self.read_logits(logit_bufs), params, seen, rng)
        step_times.append(time.perf_counter() - t0)
        generated.append(nxt)
        seen.append(nxt)
    finally:
      for b in (*body_scratch, *head_scratch, *logit_bufs):
        b.free()

    stats = dict(
      prefill_tokens=len(prompt_ids),
      prefill_s=t_pre,
      prefill_tok_s=len(prompt_ids) / max(t_pre, 1e-9),
      decode_ms=float(np.median(step_times[1:] or step_times)) * 1e3 if step_times else 0.0,
    )
    return generated, stats


# =============================================================================
# PyTorch Reference Layer & Verification (`--verify`, `--check`)
# =============================================================================

class RefLayer:
  """Exact PyTorch FP32 reference for one Qwen 3.8 27B layer using pre-packed checkpoint weights."""

  def __init__(self, safetensors_path: Path, down_dtypes: dict[int, str], i: int):
    import torch
    from safetensors import safe_open

    self.i, self.full = i, is_full_attn(i)
    f = safe_open(str(safetensors_path), framework="np")
    pre = f"layers.{i}."
    self.in_norm = 1.0 + torch.from_numpy(f.get_tensor(pre + "in_norm").reshape(D))
    self.post_norm = 1.0 + torch.from_numpy(f.get_tensor(pre + "post_norm").reshape(D))
    w_gu = f.get_tensor(pre + "w_gu")
    self.w_gate = torch.from_numpy(dequant_n64_k16(w_gu[:, 0], "bfp4"))
    self.w_up = torch.from_numpy(dequant_n64_k16(w_gu[:, 1], "bfp4"))
    self.w_down = torch.from_numpy(dequant_n64_k16(f.get_tensor(pre + "w_down"), down_dtypes.get(i, "bfp8")))
    if self.full:
      w_qkvg = f.get_tensor(pre + "w_qkvg")
      wq = torch.from_numpy(dequant_n64_k16(w_qkvg[:96], "bfp8")).reshape(D, H_Q, HD)
      wg = torch.from_numpy(dequant_n64_k16(w_qkvg[96:192], "bfp8")).reshape(D, H_Q, HD)
      self.w_q = torch.stack([wq, wg], dim=2).reshape(D, 2 * H_Q * HD)
      self.w_k = torch.from_numpy(dequant_n64_k16(w_qkvg[192:208], "bfp8"))
      self.w_v = torch.from_numpy(dequant_n64_k16(w_qkvg[208:224], "bfp8"))
      self.w_o = torch.from_numpy(dequant_n64_k16(f.get_tensor(pre + "w_o"), "bfp8"))
      self.q_norm = 1.0 + torch.from_numpy(f.get_tensor(pre + "q_norm").reshape(HD))
      self.k_norm = 1.0 + torch.from_numpy(f.get_tensor(pre + "k_norm").reshape(HD))
    else:
      w_qkvz = f.get_tensor(pre + "w_qkvz")
      self.w_qkv = torch.from_numpy(dequant_n64_k16(w_qkvz[:160], "bfp8"))
      self.w_z = torch.from_numpy(dequant_n64_k16(w_qkvz[160:], "bfp8"))
      w_ba = f.get_tensor(pre + "w_ba")
      unpack_ba = lambda u16: torch.from_numpy(
        ((u16.astype(np.uint32) << 16).view(np.float32)).transpose(0, 2, 1, 3).reshape(D, 64)[:, :VH].copy()
      )
      self.w_b = unpack_ba(w_ba[0])
      self.w_a = unpack_ba(w_ba[1])
      self.w_out = torch.from_numpy(dequant_n64_k16(f.get_tensor(pre + "w_out"), "bfp8"))
      cw = f.get_tensor(pre + "conv_w").reshape(160, 4, 4, 16).transpose(0, 2, 3, 1).reshape(CONV_DIM, 4)
      self.conv_w = torch.from_numpy(np.ascontiguousarray(cw))
      self.A_neg = torch.from_numpy(f.get_tensor(pre + "A_neg").reshape(64)[:VH].copy())
      self.dt_bias = torch.from_numpy(f.get_tensor(pre + "dt_bias").reshape(64)[:VH].copy())
      self.gdn_norm = torch.from_numpy(f.get_tensor(pre + "gdn_norm").reshape(VD).copy())

  def forward(self, x, pos: int, state: dict, cos_np: np.ndarray, sin_np: np.ndarray):
    import torch

    def rms_bf16(v, w):
      vf = v.float()
      return (vf * torch.rsqrt(vf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(torch.bfloat16).float()

    def rope(v):
      c = torch.from_numpy(cos_np.reshape(-1, ROPE_DIM // 2)[pos]).view(1, ROPE_DIM // 2)
      s = torch.from_numpy(sin_np.reshape(-1, ROPE_DIM // 2)[pos]).view(1, ROPE_DIM // 2)
      x0, x1, xp = v[..., :32], v[..., 32:64], v[..., 64:]
      return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s, xp], dim=-1)

    xn = rms_bf16(x, self.in_norm)
    if self.full:
      qg = (xn @ self.w_q).view(H_Q, 2, HD)
      q, gate = qg[:, 0], qg[:, 1]
      k = (xn @ self.w_k).view(H_KV, HD)
      v = (xn @ self.w_v).view(H_KV, HD).to(torch.bfloat16).float()
      q = rope(rms_bf16(q, self.q_norm)).to(torch.bfloat16).float()
      k = rope(rms_bf16(k, self.k_norm)).to(torch.bfloat16).float()
      if "k" not in state:
        state["k"] = torch.zeros(H_KV, pos + 64, HD)
        state["v"] = torch.zeros(H_KV, pos + 64, HD)
      state["k"][:, pos] = k
      state["v"][:, pos] = v
      kb = state["k"][:, : pos + 1].repeat_interleave(GQA, dim=0)
      vb = state["v"][:, : pos + 1].repeat_interleave(GQA, dim=0)
      scores = torch.einsum("hd,hld->hl", q * (HD ** -0.5), kb)
      probs = torch.softmax(scores, dim=-1)
      o = (torch.einsum("hl,hld->hd", probs, vb) * torch.sigmoid(gate)).reshape(1, -1).to(torch.bfloat16).float()
      x = x + o @ self.w_o
    else:
      qkv = xn @ self.w_qkv
      z = (xn @ self.w_z).view(VH, VD)
      b_in = (xn @ self.w_b).view(VH)
      a_in = (xn @ self.w_a).view(VH)
      if "conv" not in state:
        state["conv"] = torch.zeros(3, CONV_DIM)
        state["S"] = torch.zeros(VH, VD, KD)
      full_seq = torch.cat([state["conv"], qkv], dim=0)
      state["conv"] = full_seq[-3:].clone()
      conv_y = torch.nn.functional.silu(sum(full_seq[k : k + 1] * self.conv_w[:, k] for k in range(4)))[0]
      q_c = conv_y[: KH * KD].view(KH, KD).repeat_interleave(GDN_REP, dim=0)
      k_c = conv_y[KH * KD : 2 * KH * KD].view(KH, KD).repeat_interleave(GDN_REP, dim=0)
      v_c = conv_y[2 * KH * KD :].view(VH, VD)
      q_c = q_c * torch.rsqrt((q_c * q_c).sum(-1, keepdim=True) + EPS) * (KD ** -0.5)
      k_c = k_c * torch.rsqrt((k_c * k_c).sum(-1, keepdim=True) + EPS)
      beta = torch.sigmoid(b_in)
      dec = torch.exp(self.A_neg * torch.nn.functional.softplus(a_in + self.dt_bias))
      S = state["S"] * dec[:, None, None]
      v_pred = (S * k_c[:, None, :]).sum(-1)
      delta = beta[:, None] * (v_c - v_pred)
      S = S + delta[:, :, None] * k_c[:, None, :]
      state["S"] = S
      o = (S * q_c[:, None, :]).sum(-1)
      o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS) * self.gdn_norm * torch.nn.functional.silu(z)
      x = x + o.reshape(1, -1).to(torch.bfloat16).float() @ self.w_out

    xn2 = rms_bf16(x, self.post_norm)
    act = (torch.nn.functional.silu(xn2 @ self.w_gate) * (xn2 @ self.w_up)).to(torch.bfloat16).float()
    return x + act @ self.w_down


def verify_layers(*, tp: int = 1, weights_name: str = DEFAULT_WEIGHTS):
  """Verify Layer 0 (GDN) and Layer 3 (Full Attn) on live Blackhole hardware against PyTorch FP32 reference."""
  import torch

  print(f"\n=== Verifying Qwen 3.8 27B v4 (tp={tp}, weights={weights_name}) ===", flush=True)
  max_ctx = 2048
  model = Qwen3_8_27B(tp=tp, max_ctx=max_ctx, weights_name=weights_name, layers=[0, 3], head=False)
  cos_np, sin_np = rope_tables(max_ctx)
  refs = {i: RefLayer(model.safetensors_path, model.down_dtypes, i) for i in (0, 3)}
  rng = np.random.default_rng(1234)

  model.reset_caches()
  g = CommandGraph(model.cluster)
  pos_p = Param("pos", "i", bounds=(0, max_ctx - 1))
  scratch: list[Buffer] = []
  for i in (0, 3):
    model.enqueue_layer(g, i, pos_p, scratch)
  run = g.compile()

  ref_states = {0: {}, 3: {}}
  try:
    for step in range(4):
      x_in = rng.standard_normal((1, D)).astype(np.float32) * 0.5
      x_tiled = np.ascontiguousarray(x_in.reshape(D_BLK, 4, 1, 16))
      for r in model.ranks:
        r.dev.copy_host(True, r.h.mem.addr, x_tiled)
      run.run({"pos": step}, wait=True)
      got0 = model.ranks[0].h.numpy(raw=True).reshape(1, D)
      if tp == 2:
        got1 = model.ranks[1].h.numpy(raw=True).reshape(1, D)
        tp_diff = float(np.max(np.abs(got0 - got1)))
        assert tp_diff < 1e-5, f"TP rank mismatch: {tp_diff}"
      x_ref = torch.from_numpy(x_in)
      for i in (0, 3):
        x_ref = refs[i].forward(x_ref, step, ref_states[i], cos_np, sin_np)
      want = x_ref.numpy()
      rel = float(np.linalg.norm(got0 - want) / np.linalg.norm(want))
      print(f"  decode step {step}: rel_L2={rel:.4e}" + (f" (tp_diff={tp_diff:.2e})" if tp == 2 else ""), flush=True)
      assert rel < 2.5e-2, f"decode step {step} rel error too high: {rel}"
  finally:
    for b in scratch:
      b.free()
  print(f"\nALL LIVE SILICON VERIFICATION CHECKS PASSED (tp={tp})!", flush=True)


def run_offline_check(tps: tuple[int, ...] = (1, 2), max_ctx: int = 4096):
  """100% offline: emit-lower and verify every Qwen 3.8 27B v4 kernel across `tps`."""
  t0 = time.perf_counter()
  print("=== Offline RV32+Tensix Emission (`to='emit'`) ===", flush=True)
  for tp in tps:
    m = Qwen3_8_27B(tp=tp, max_ctx=max_ctx, layers=[0, 3], head=True, offline=True)
    tok_p = Param("tok", "i", bounds=(0, VOCAB - 1))
    pos_p = Param("pos", "i", bounds=(0, max_ctx - 1))
    bg = OfflineGraph()
    m.build_decode_body(bg, tok_p, pos_p)
    hg = OfflineGraph()
    m.build_head(hg)
    cg = OfflineGraph()
    m.build_reset_caches(cg)
    all_l = bg.launches + hg.launches + cg.launches
    uniq = {p.binary.pid: p for _, p in all_l}
    peak_l1 = max(p.binary.l1_end for p in uniq.values())
    max_bin = max(len(p.binary.image) for p in uniq.values())
    print(
      f"  TP={tp}: {len(uniq)} unique kernels ({len(all_l)} launches) emitted & checked OK "
      f"(max binary {max_bin} B, peak L1 {peak_l1 / 1024:.1f} KiB)",
      flush=True,
    )
  print(f"\nALL OFFLINE CHECKS PASSED in {time.perf_counter() - t0:.2f}s!", flush=True)
