"""Inkling 2 Mini looped MoE transformer on blackhole-py (standalone TT renderer + firmware)."""
from __future__ import annotations
import json, math, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from tinybh import Device, Tensor, TinyJit, Variable, dtypes
from tinybh.renderer.tt import run_kernel
from models.inkling.kernels import (
  QKV_BLOCKS_FULL, QKV_BLOCKS_SWA, QKV_LEN_FULL, QKV_LEN_SWA, QKV_SINK_ROW,
  attend, attn_res_mix, attn_sconv_res, copy_row, gemv, kv_sconv_cache,
  moe_down, moe_reduce_sconv_add, moe_topk8, moe_up, msg_gate_apply,
  q_prep, r_prep_rel, rms_concat2_multi, rms_norm,
)

DEFAULT_WEIGHTS = Path("/home/boop/tenstorrent/weights/inkling-2-mini/tt.safetensors")
DEFAULT_CONFIG = Path("/home/boop/tenstorrent/weights/inkling-2-mini/nvfp4/config.json")

def _tt_f32(arr:np.ndarray) -> Tensor: return Tensor(np.ascontiguousarray(arr, np.float32).ravel(), device="TT").realize()
def _tt_i32(arr:np.ndarray) -> Tensor: return Tensor(np.ascontiguousarray(arr, np.int32).ravel(), device="TT").realize()
def _tt_u16(arr:np.ndarray) -> Tensor: return Tensor(np.ascontiguousarray(arr, np.uint16).ravel(), device="TT").realize()
def _tt_u8(arr:np.ndarray) -> Tensor: return Tensor(np.ascontiguousarray(arr).view(np.uint8).ravel(), device="TT").realize()
def _zeros_f32(n:int) -> Tensor: return _tt_f32(np.zeros(n, np.float32))
def _zeros_i32(n:int) -> Tensor: return _tt_i32(np.zeros(n, np.int32))
def _zeros_u16(n:int) -> Tensor: return _tt_u16(np.zeros(n, np.uint16))

def _bf16_u16(t:torch.Tensor) -> np.ndarray:
  return (t if t.dtype is torch.bfloat16 else t.to(torch.bfloat16)).view(torch.uint16).numpy()
def _f32_np(t:torch.Tensor) -> np.ndarray: return t.float().numpy()
def _bf16_to_f32(t:Tensor) -> np.ndarray:
  return (t.numpy().view(np.uint16).astype(np.uint32) << 16).view(np.float32)

def repack_bf16(w_u16:np.ndarray, faces:int=4) -> np.ndarray:
  """[N, K] bf16 (uint16) -> [N_pad // (16*faces), K//16, faces, 16(k), 16(n)] uint16."""
  n, k = w_u16.shape
  assert k % 16 == 0
  pad = (-n) % (16 * faces)
  if pad: w_u16 = np.pad(w_u16, ((0, pad), (0, 0)))
  return np.ascontiguousarray(w_u16.reshape(-1, faces, 16, k // 16, 16).transpose(0, 3, 1, 4, 2))

def _repack_rel_proj(proj_u16:np.ndarray) -> np.ndarray:
  """[16, 1024] bf16 -> [16(nb), 4(faces), 16(k), 16(n)] uint16."""
  assert proj_u16.shape == (16, 1024)
  return np.ascontiguousarray(proj_u16.reshape(16, 16, 4, 16).transpose(1, 2, 0, 3))

@dataclass
class LayerCache:
  k: Tensor     # [8, max_ctx, 128] f32
  v: Tensor     # [8, max_ctx, 128] f32
  kc: Tensor    # [4, 1024] f32
  vc: Tensor    # [4, 1024] f32
  ac: Tensor    # [4, 2304] f32
  mc: Tensor    # [4, 2304] f32
  max_ctx: int

@dataclass
class Scratch:
  streams: Tensor       # [5, 2304] f32
  pre_streams: Tensor   # [2, 2304] f32
  prev_streams: Tensor  # [2, 2304] f32
  cur_x: Tensor         # [2304] f32
  mixed_qkv: Tensor     # [3, 2304] f32
  messages: Tensor      # [4, 2304] f32
  mixed_mlp: Tensor     # [2304] f32
  x_single_bf16: Tensor # [2304] bf16 (u16)
  x_qkv_bf16: Tensor    # [3, 2304] bf16 (u16)
  hn_bf16: Tensor       # [2304] bf16 (u16)
  ctrl_hm3: Tensor      # [3, 4608] bf16 (u16)
  ctrl_g3: Tensor       # [3, 64] bf16 (u16)
  ctrl_f3: Tensor       # [3, 2304] f32
  ctrl_gn3: Tensor      # [3, 2304] f32
  ctrl_out3: Tensor     # [3, 2304] f32
  ctrl_hm1: Tensor      # [4608] bf16 (u16)
  ctrl_g1: Tensor       # [64] bf16 (u16)
  ctrl_f1: Tensor       # [2304] f32
  ctrl_gn1: Tensor      # [2304] f32
  ctrl_out1: Tensor     # [2304] f32
  qkv_out_swa: Tensor   # [QKV_LEN_SWA] f32
  qkv_out: Tensor       # [QKV_LEN_FULL] f32
  q_ready: Tensor       # [3072] f32
  rel: Tensor           # [24, 1024] f32
  attn_bf16: Tensor     # [3072] bf16 (u16)
  o_raw: Tensor         # [2304] f32
  a_conv: Tensor        # [2304] f32
  residual: Tensor      # [2304] f32
  router_logits: Tensor # [128] f32
  expert_ids: Tensor    # [16] i32 (first 8 valid)
  expert_wts: Tensor    # [16] f32 (first 8 valid)
  moe_act: Tensor       # [8, 1152] bf16 (u16)
  moe_parts: Tensor     # [3, 2304] f32
  moe_raw: Tensor       # [2304] f32
  final_h: Tensor       # [2304] bf16 (u16)
  logits: Tensor        # [200064] f32

  @staticmethod
  def alloc() -> "Scratch":
    return Scratch(
      streams=_zeros_f32(5 * 2304), pre_streams=_zeros_f32(2 * 2304), prev_streams=_zeros_f32(2 * 2304),
      cur_x=_zeros_f32(2304), mixed_qkv=_zeros_f32(3 * 2304), messages=_zeros_f32(4 * 2304),
      mixed_mlp=_zeros_f32(2304), x_single_bf16=_zeros_u16(2304), x_qkv_bf16=_zeros_u16(3 * 2304), hn_bf16=_zeros_u16(2304),
      ctrl_hm3=_zeros_u16(3 * 4608), ctrl_g3=_zeros_u16(3 * 64), ctrl_f3=_zeros_f32(3 * 2304),
      ctrl_gn3=_zeros_f32(3 * 2304), ctrl_out3=_zeros_f32(3 * 2304),
      ctrl_hm1=_zeros_u16(4608), ctrl_g1=_zeros_u16(64), ctrl_f1=_zeros_f32(2304),
      ctrl_gn1=_zeros_f32(2304), ctrl_out1=_zeros_f32(2304),
      qkv_out_swa=_zeros_f32(QKV_LEN_SWA), qkv_out=_zeros_f32(QKV_LEN_FULL), q_ready=_zeros_f32(3072), rel=_zeros_f32(24 * 1024),
      attn_bf16=_zeros_u16(3072), o_raw=_zeros_f32(2304), a_conv=_zeros_f32(2304),
      residual=_zeros_f32(2304), router_logits=_zeros_f32(128), expert_ids=_zeros_i32(16),
      expert_wts=_zeros_f32(16), moe_act=_zeros_u16(8 * 1152), moe_parts=_zeros_f32(3 * 2304),
      moe_raw=_zeros_f32(2304), final_h=_zeros_u16(2304), logits=_zeros_f32(200064),
    )

class Inkling2Mini:
  def __init__(self, weights_path:Path=DEFAULT_WEIGHTS, config_path:Path=DEFAULT_CONFIG,
               max_ctx:int=2048, layers_to_load:list[int]|None=None, load_lm_head:bool=True):
    self.cfg = json.loads(config_path.read_text())["text_config"]
    self.D = self.cfg["hidden_size"]
    self.H = self.cfg["num_attention_heads"]
    self.KV = self.cfg["num_key_value_heads"]
    self.HD = self.cfg["head_dim"]
    self.n_layers = self.cfg["num_hidden_layers"]
    lc = self.cfg["loop_config"]
    self.loop = range(lc["core_start"], lc["core_end"])
    self.passes = lc["num_passes"]
    self.block = self.cfg["n_layers_per_attn_res_block"]
    self.sliding = [i in self.cfg["local_layer_ids"] for i in range(self.n_layers)]
    self.window = self.cfg["sliding_window_size"]
    self.unpadded_vocab = self.cfg["unpadded_vocab_size"]
    self.max_ctx = max_ctx
    self.pos_var = Variable("pos", 0, max_ctx - 1)

    layer_ids = list(range(self.n_layers)) if layers_to_load is None else list(layers_to_load)
    t0 = time.perf_counter()
    self._f = safe_open(str(weights_path), framework="pt")
    self.embed_slice = self._f.get_slice("model.llm.embed.weight")
    self.embed_norm = _tt_f32(_f32_np(self._f.get_tensor("model.llm.embed_norm.weight")))
    self.norm = _tt_f32(_f32_np(self._f.get_tensor("model.llm.norm.weight")))
    self.output_query = _tt_f32(_f32_np(self._f.get_tensor("model.llm.attn_res.output_query")))

    q_cp = _f32_np(self._f.get_tensor("model.llm.middle_cycle_cross_pass_queries")).reshape(-1, 2, self.D)
    kv_cp = _f32_np(self._f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries")).reshape(-1, 2, self.D)
    msg_q = np.concatenate([q_cp[:, :1], kv_cp, q_cp[:, 1:]], axis=1)  # [12, 4, D]
    self.message_queries = [_tt_f32(msg_q[j]) for j in range(msg_q.shape[0])]

    if load_lm_head:
      unembed = _bf16_u16(self._f.get_tensor("model.llm.unembed.weight")[:self.unpadded_vocab])
      self.unembed = _tt_u16(repack_bf16(unembed, faces=4))
    else:
      self.unembed = None

    self.layers: dict[int, dict] = {i: self._load_layer(i) for i in layer_ids}
    self.s = Scratch.alloc()
    self.caches: dict[tuple[int, int], LayerCache] = {}
    self._step_jit = TinyJit(self._step_impl)
    self.reset()
    print(f"Loaded {len(layer_ids)} layers (+head={load_lm_head}) to TT DRAM in {time.perf_counter() - t0:.2f}s", flush=True)

  def _load_layer(self, i:int) -> dict:
    p = f"model.llm.layers.{i}."
    get = self._f.get_tensor
    L: dict = {}
    wq = _bf16_u16(get(p + "attn.wq_du.weight"))
    gate = _bf16_u16(get(p + "attn.gate_attn.weight"))
    wr = _bf16_u16(get(p + "attn.wr_du.weight"))
    sink = _bf16_u16(get(p + "attn.attn_sink_proj.weight"))
    wk = _bf16_u16(get(p + "attn.wk_dv.weight"))
    wv = _bf16_u16(get(p + "attn.wv_dv.weight"))
    wo = _bf16_u16(get(p + "attn.wo_ud.weight"))

    # Pad sink to 2 blocks (128 f32) so K and V start at exact rows=8 tile boundaries (52 and 60)
    sink_pad = np.zeros((1, self.D // 16, 4, 16, 16), np.uint16)
    qkv_parts = [repack_bf16(wq, 4), repack_bf16(gate, 4), repack_bf16(wr, 4),
                 repack_bf16(sink, 4), sink_pad, repack_bf16(wk, 4), repack_bf16(wv, 4)]
    L["wo"] = _tt_u16(repack_bf16(wo, faces=2))  # 72 blocks (2 faces/block) -> 72 cores!
    L["q_scale"] = _tt_f32(_f32_np(get(p + "attn.q_l2_clip.scale")))
    L["r_scale"] = _tt_f32(_f32_np(get(p + "attn.rel_l2_clip.scale")))
    L["rel_proj"] = _tt_u16(_repack_rel_proj(_bf16_u16(get(p + "attn.rel_logits_proj.proj"))))

    L["attn_conv"] = _tt_f32(_f32_np(get(p + "attn_sconv.weight"))[:, 0, ::-1].T)
    L["mlp_conv"] = _tt_f32(_f32_np(get(p + "mlp_sconv.weight"))[:, 0, ::-1].T)
    L["mlp_norm"] = _tt_f32(_f32_np(get(p + "mlp_norm.weight")))
    L["router_w"] = _tt_u16(repack_bf16(_bf16_u16(get(p + "mlp.gate.weight")), faces=1))
    L["router_b"] = _tt_f32(_f32_np(get(p + "mlp.gate.bias")))

    w13 = get(p + "mlp.experts.w13_weight").numpy()
    w2 = get(p + "mlp.experts.w2_weight").numpy()
    L["bits"] = 8 if w13.shape[-1] == 1088 else 4
    L["w13"], L["w2"] = _tt_u8(w13), _tt_u8(w2)

    if self.sliding[i]:
      an = _f32_np(get(p + "attn_norm.weight"))
      L["attn_norm"] = _tt_f32(an)
      L["qkv_norms"] = _tt_f32(np.stack([an, an, an], axis=0))
      L["k_conv"] = _tt_f32(_f32_np(get(p + "attn.k_sconv.weight"))[:, 0, ::-1].T)
      L["v_conv"] = _tt_f32(_f32_np(get(p + "attn.v_sconv.weight"))[:, 0, ::-1].T)
    else:
      qkv_n = [_f32_np(get(p + f"{n}_input_norm.weight")) for n in "qkv"]
      L["qkv_norms"] = _tt_f32(np.stack(qkv_n, axis=0))
      for n in "kv":
        L[n + "_conv"] = _tt_f32(_f32_np(get(p + f"attn.{n}_sconv.static_w")))
        qkv_parts.append(repack_bf16(_bf16_u16(get(p + f"attn.{n}_sconv.weight_proj")), 4))
    L["w_qkv"] = _tt_u16(np.concatenate(qkv_parts, axis=0))

    if i > 0: L["attn_query"] = _tt_f32(_f32_np(get(f"model.llm.attn_res.attn_queries.{i - 1}")))
    L["mlp_query"] = _tt_f32(_f32_np(get(f"model.llm.attn_res.mlp_queries.{i}")))

    if i in self.loop:
      dw_akv, fw_akv, gw_akv = [], [], []
      for n in ("attn", "k", "v", "mlp"):
        dw = repack_bf16(_bf16_u16(get(p + f"controllers.{n}.down_weight")), faces=1)
        fw = repack_bf16(_bf16_u16(get(p + f"controllers.{n}.forget_weight")), faces=4)
        gw = repack_bf16(_bf16_u16(get(p + f"controllers.{n}.gain_weight")), faces=4)
        if n == "mlp":
          L["ctrl_mlp_down"], L["ctrl_mlp_f"], L["ctrl_mlp_g"] = _tt_u16(dw), _tt_u16(fw), _tt_u16(gw)
        else:
          dw_akv.append(dw); fw_akv.append(fw); gw_akv.append(gw)
      L["ctrl_akv_down"] = _tt_u16(np.concatenate(dw_akv, axis=0))
      L["ctrl_akv_f"] = _tt_u16(np.concatenate(fw_akv, axis=0))
      L["ctrl_akv_g"] = _tt_u16(np.concatenate(gw_akv, axis=0))
    return L

  def reset(self):
    self.caches.clear()
    self._step_jit.reset()
    if len(self.layers) == self.n_layers:
      for i in range(self.n_layers):
        for p in (range(self.passes) if i in self.loop else (0,)): self.get_cache(i, p)

  def get_cache(self, i:int, p:int) -> LayerCache:
    key = (i, p)
    if key not in self.caches:
      mc = self.window if self.sliding[i] else self.max_ctx
      self.caches[key] = LayerCache(
        k=_zeros_f32(self.KV * mc * self.HD), v=_zeros_f32(self.KV * mc * self.HD),
        kc=_zeros_f32(4 * self.KV * self.HD), vc=_zeros_f32(4 * self.KV * self.HD),
        ac=_zeros_f32(4 * self.D), mc=_zeros_f32(4 * self.D), max_ctx=mc,
      )
    return self.caches[key]

  def _apply_ctrl_akv(self, L:dict, sliding:bool):
    s = self.s
    h_rows = (0, 0, 0) if sliding else (0, 1, 2)
    s.ctrl_hm3 = run_kernel(rms_concat2_multi(h_rows, (0, 1, 2), n_h=3, n_m=4, dim=self.D), s.mixed_qkv, s.messages, s.ctrl_hm3)[2]
    s.ctrl_g3 = run_kernel(gemv(12, 4608, faces=1, chunk=36, out=dtypes.bfloat16, x_map=((0, 0), (4, 1), (8, 2))),
                           s.ctrl_hm3, L["ctrl_akv_down"], s.ctrl_g3)[2]
    s.ctrl_f3 = run_kernel(gemv(108, 64, faces=4, chunk=4, x_map=((0, 0), (36, 1), (72, 2))), s.ctrl_g3, L["ctrl_akv_f"], s.ctrl_f3)[2]
    s.ctrl_gn3 = run_kernel(gemv(108, 64, faces=4, chunk=4, x_map=((0, 0), (36, 1), (72, 2))), s.ctrl_g3, L["ctrl_akv_g"], s.ctrl_gn3)[2]
    s.ctrl_out3 = run_kernel(msg_gate_apply(h_rows, (0, 1, 2), n_h=3, n_m=4, dim=self.D),
                             s.mixed_qkv, s.messages, s.ctrl_f3, s.ctrl_gn3, s.ctrl_out3)[4]
    s.x_qkv_bf16 = run_kernel(rms_norm(self.D, out_bf16=True, n_rows=3), s.ctrl_out3, L["qkv_norms"], s.x_qkv_bf16)[2]

  def _apply_ctrl_mlp(self, L:dict):
    s = self.s
    s.ctrl_hm1 = run_kernel(rms_concat2_multi((0,), (3,), n_h=1, n_m=4, dim=self.D), s.mixed_mlp, s.messages, s.ctrl_hm1)[2]
    s.ctrl_g1 = run_kernel(gemv(4, 4608, faces=1, chunk=36, out=dtypes.bfloat16), s.ctrl_hm1, L["ctrl_mlp_down"], s.ctrl_g1)[2]
    s.ctrl_f1 = run_kernel(gemv(36, 64, faces=4, chunk=4), s.ctrl_g1, L["ctrl_mlp_f"], s.ctrl_f1)[2]
    s.ctrl_gn1 = run_kernel(gemv(36, 64, faces=4, chunk=4), s.ctrl_g1, L["ctrl_mlp_g"], s.ctrl_gn1)[2]
    s.ctrl_out1 = run_kernel(msg_gate_apply((0,), (3,), n_h=1, n_m=4, dim=self.D),
                             s.mixed_mlp, s.messages, s.ctrl_f1, s.ctrl_gn1, s.ctrl_out1)[4]
    s.hn_bf16 = run_kernel(rms_norm(self.D, out_bf16=True, n_rows=1), s.ctrl_out1, L["mlp_norm"], s.hn_bf16)[2]

  def run_layer(self, i:int, n_blocks:int, pos_v:UOp, tau_t:Tensor, p:int=0, has_messages:bool=False,
                capture:dict[str, np.ndarray]|None=None) -> int:
    L, c, s = self.layers[i], self.get_cache(i, p), self.s
    sliding, full, is_boundary = self.sliding[i], not self.sliding[i], (i % self.block == 0)
    n_s = n_blocks + 1

    # 1. Attention mix + optional controllers + RMSNorm -> x_single_bf16 or x_qkv_bf16
    if sliding:
      if not has_messages:
        if i > 0:
          s.x_single_bf16 = run_kernel(attn_res_mix(n_s, 1, self.D, out_bf16=True), s.streams, L["attn_query"], L["attn_norm"], s.x_single_bf16)[3]
        else:
          s.x_single_bf16 = run_kernel(rms_norm(self.D, out_bf16=True, n_rows=1), s.cur_x, L["attn_norm"], s.x_single_bf16)[2]
        x_map: tuple[tuple[int, int], ...] = ((0, 0),)
      else:
        s.mixed_qkv = run_kernel(attn_res_mix(n_s, 1, self.D, out_bf16=False, n_out=3), s.streams, L["attn_query"], s.mixed_qkv)[2]
        self._apply_ctrl_akv(L, sliding=True)
        x_map = ((0, 0), (104, 1), (120, 2))
    else:
      if not has_messages:
        s.x_qkv_bf16 = run_kernel(attn_res_mix(n_s, 3, self.D, out_bf16=True), s.streams, L["attn_query"], L["qkv_norms"], s.x_qkv_bf16)[3]
      else:
        s.mixed_qkv = run_kernel(attn_res_mix(n_s, 3, self.D, out_bf16=False), s.streams, L["attn_query"], s.mixed_qkv)[2]
        self._apply_ctrl_akv(L, sliding=False)
      x_map = ((0, 0), (104, 1), (120, 2), (136, 1), (137, 2))

    # 2. Single-launch 136/138-core Q/Gate/R/Sink/K/V/(K_dyn/V_dyn) projection
    qkv_blocks = QKV_BLOCKS_FULL if full else QKV_BLOCKS_SWA
    qkv_in = s.x_single_bf16 if len(x_map) == 1 else s.x_qkv_bf16
    if full:
      s.qkv_out = run_kernel(gemv(qkv_blocks, self.D, faces=4, chunk=36, x_map=x_map), qkv_in, L["w_qkv"], s.qkv_out)[2]
      qkv_dst = s.qkv_out
    else:
      s.qkv_out_swa = run_kernel(gemv(qkv_blocks, self.D, faces=4, chunk=36, x_map=x_map), qkv_in, L["w_qkv"], s.qkv_out_swa)[2]
      qkv_dst = s.qkv_out_swa

    # 3. Q prep, fused K/V sconv+cache write, R prep + rel_proj
    s.q_ready = run_kernel(q_prep(full), qkv_dst, L["q_scale"], tau_t, s.q_ready)[3]
    c.kc, c.k = run_kernel(kv_sconv_cache(c.max_ctx, sliding, is_v=False), qkv_dst, c.kc, L["k_conv"], c.k, pos_v)[1:4:2]
    c.vc, c.v = run_kernel(kv_sconv_cache(c.max_ctx, sliding, is_v=True), qkv_dst, c.vc, L["v_conv"], c.v, pos_v)[1:4:2]
    s.rel = run_kernel(r_prep_rel(full), qkv_dst, L["r_scale"], tau_t, L["rel_proj"], s.rel)[4]

    # 4. Online-softmax attention
    s.attn_bf16 = run_kernel(attend(c.max_ctx, sliding), s.q_ready, c.k, c.v, s.rel, qkv_dst, s.attn_bf16, pos_v)[5]

    # 5. O-projection (72 cores) + post-attention sconv + residual + stream write
    s.o_raw = run_kernel(gemv(72, 3072, faces=2, chunk=32), s.attn_bf16, L["wo"], s.o_raw)[2]
    new_n_blocks = n_blocks + 1 if is_boundary else n_blocks
    out_a = run_kernel(attn_sconv_res(is_boundary, new_n_blocks, self.D),
                       s.o_raw, c.ac, L["attn_conv"], s.cur_x, s.a_conv, s.residual, s.streams, pos_v)
    c.ac, s.a_conv, s.residual, s.streams = out_a[1], out_a[4], out_a[5], out_a[6]

    if capture is not None:
      Tensor.realize(qkv_in, qkv_dst, s.q_ready, s.rel, s.attn_bf16, s.a_conv, c.k, c.v, c.kc, c.vc, c.ac)
      Device[Device.DEFAULT].synchronize()
      if len(x_map) == 1:
        x0 = _bf16_to_f32(s.x_single_bf16)
        capture["xq"] = capture["xk"] = capture["xv"] = x0
      else:
        x_all = _bf16_to_f32(s.x_qkv_bf16).reshape(3, self.D)
        capture["xq"], capture["xk"], capture["xv"] = x_all[0], x_all[1], x_all[2]
      qkv_np = qkv_dst.numpy()
      capture["q"] = s.q_ready.numpy().reshape(24, 128)
      capture["rel"] = s.rel.numpy().reshape(24, 1024)
      capture["sink"] = qkv_np[QKV_SINK_ROW * 16 : QKV_SINK_ROW * 16 + 24]
      capture["gate"] = 1.0 / (1.0 + np.exp(-qkv_np[3072:6144]))
      capture["attn"] = _bf16_to_f32(s.attn_bf16)
      capture["a"] = s.a_conv.numpy()

    # 6. MLP mix + optional controller + RMSNorm -> hn_bf16
    if not has_messages:
      s.hn_bf16 = run_kernel(attn_res_mix(new_n_blocks + 1, 1, self.D, out_bf16=True), s.streams, L["mlp_query"], L["mlp_norm"], s.hn_bf16)[3]
    else:
      s.mixed_mlp = run_kernel(attn_res_mix(new_n_blocks + 1, 1, self.D, out_bf16=False), s.streams, L["mlp_query"], s.mixed_mlp)[2]
      self._apply_ctrl_mlp(L)

    # 7. MoE: router -> top-8 -> BFP4/8 up -> 3-way BFP4/8 down -> fused reduce+sconv+residual+stream
    s.router_logits = run_kernel(gemv(8, self.D, faces=1, chunk=36), s.hn_bf16, L["router_w"], s.router_logits)[2]
    _, _, s.expert_ids, s.expert_wts = run_kernel(moe_topk8(self.cfg["route_scale"]),
                                                  s.router_logits, L["router_b"], s.expert_ids, s.expert_wts)
    s.moe_act = run_kernel(moe_up(L["bits"]), s.hn_bf16, L["w13"], s.expert_ids, s.expert_wts, s.moe_act)[4]
    s.moe_parts = run_kernel(moe_down(L["bits"]), s.moe_act, L["w2"], s.expert_ids, s.moe_parts)[3]
    out_m = run_kernel(moe_reduce_sconv_add(new_n_blocks, self.D),
                       s.moe_parts, c.mc, L["mlp_conv"], s.residual, s.moe_raw, s.cur_x, s.streams, pos_v)
    c.mc, s.moe_raw, s.cur_x, s.streams = out_m[1], out_m[4], out_m[5], out_m[6]

    Tensor.realize(
      s.cur_x, s.streams, c.k, c.v, c.kc, c.vc, c.ac, c.mc, s.x_qkv_bf16, s.mixed_qkv, s.mixed_mlp,
      qkv_dst, s.q_ready, s.rel, s.attn_bf16, s.o_raw, s.a_conv, s.residual, s.hn_bf16, s.router_logits,
      s.expert_ids, s.expert_wts, s.moe_act, s.moe_parts, s.moe_raw,
      s.ctrl_hm3, s.ctrl_g3, s.ctrl_f3, s.ctrl_gn3, s.ctrl_out3, s.ctrl_hm1, s.ctrl_g1, s.ctrl_f1, s.ctrl_gn1, s.ctrl_out1,
    )
    if capture is not None:
      Device[Device.DEFAULT].synchronize()
      capture["hn"] = _bf16_to_f32(s.hn_bf16)
      capture["logits"] = s.router_logits.numpy()
      capture["ids"] = s.expert_ids.numpy()[:8]
      capture["weights"] = s.expert_wts.numpy()[:8]
      capture["moe"] = s.moe_raw.numpy()
      capture["out"] = s.cur_x.numpy()
    return new_n_blocks

  def _step_impl(self, emb_t:Tensor, pos_v:UOp, tau_t:Tensor) -> Tensor:
    s = self.s
    s.cur_x = run_kernel(rms_norm(self.D, out_bf16=False, n_rows=1), emb_t, self.embed_norm, s.cur_x)[2]
    s.streams = run_kernel(copy_row(self.D, src_row=0, dst_row=0, n_src=1, n_dst=5), s.cur_x, s.streams)[1]
    n_blocks = 0

    for i in range(self.loop.start):
      n_blocks = self.run_layer(i, n_blocks, pos_v, tau_t, p=0, has_messages=False)

    assert n_blocks == 1
    pre_n_blocks = n_blocks
    s.pre_streams = run_kernel(copy_row(self.D, src_row=0, dst_row=0, n_src=5, n_dst=2), s.streams, s.pre_streams)[1]
    s.pre_streams = run_kernel(copy_row(self.D, src_row=0, dst_row=1, n_src=1, n_dst=2), s.cur_x, s.pre_streams)[1]
    Tensor.realize(s.pre_streams)

    for i in self.loop:
      n_blocks = self.run_layer(i, n_blocks, pos_v, tau_t, p=0, has_messages=False)

    for p in range(1, self.passes):
      assert n_blocks == 3
      s.prev_streams = run_kernel(copy_row(self.D, src_row=2, dst_row=0, n_src=5, n_dst=2), s.streams, s.prev_streams)[1]
      s.prev_streams = run_kernel(copy_row(self.D, src_row=0, dst_row=1, n_src=1, n_dst=2), s.cur_x, s.prev_streams)[1]
      Tensor.realize(s.prev_streams)
      n_blocks = pre_n_blocks
      s.streams = run_kernel(copy_row(self.D, src_row=0, dst_row=0, n_src=2, n_dst=5), s.pre_streams, s.streams)[1]
      s.cur_x = run_kernel(copy_row(self.D, src_row=1, dst_row=0, n_src=2, n_dst=1), s.pre_streams, s.cur_x)[1]
      s.streams = run_kernel(copy_row(self.D, src_row=1, dst_row=1, n_src=2, n_dst=5), s.pre_streams, s.streams)[1]

      for j, i in enumerate(self.loop):
        s.messages = run_kernel(attn_res_mix(2, 4, self.D, out_bf16=False, n_streams=2),
                                s.prev_streams, self.message_queries[j], s.messages)[2]
        n_blocks = self.run_layer(i, n_blocks, pos_v, tau_t, p=p, has_messages=True)

    for i in range(self.loop.stop, self.n_layers):
      n_blocks = self.run_layer(i, n_blocks, pos_v, tau_t, p=0, has_messages=False)

    assert n_blocks == 4
    s.final_h = run_kernel(attn_res_mix(n_blocks + 1, 1, self.D, out_bf16=True), s.streams, self.output_query, self.norm, s.final_h)[3]
    assert self.unembed is not None
    cap = self.cfg["final_logit_softcapping"]
    s.logits = run_kernel(gemv(200064 // 64, self.D, faces=4, chunk=36, softcap=cap), s.final_h, self.unembed, s.logits)[2]
    return s.logits.realize()

  def step(self, token_id:int, pos:int, use_jit:bool=True) -> np.ndarray:
    emb_t = _tt_f32(_f32_np(self.embed_slice[token_id : token_id + 1][0]))
    tau_val = 1.0 + self.cfg["log_scaling_alpha"] * math.log(max((pos + 1) / self.cfg["log_scaling_n_floor"], 1.0))
    tau_t = _tt_f32(np.array([tau_val, *([0.0] * 15)], np.float32))
    pos_v = self.pos_var.bind(pos)
    logits_t = self._step_jit(emb_t, pos_v, tau_t) if use_jit else self._step_impl(emb_t, pos_v, tau_t)
    Device[Device.DEFAULT].synchronize()
    return logits_t.numpy()[:self.unpadded_vocab]
