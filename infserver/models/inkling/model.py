"""Inkling 2 Mini v4 runtime driver (TP=1 & TP=2, live & offline), golden verification, and tokenizer."""
from __future__ import annotations
import base64
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator
import numpy as np
from tinybh import Buffer, dtypes
from tinygrad.dtype import AddrSpace
from tinybh.runtime import Param, Queue, get_card, get_cluster
from tinybh.helpers import round_up
from tinybh.runtime.abi import L1_END
from infserver.backend import SamplingParams
from infserver.models.common import read_block_slices, upload_buffer, zero_tiles
from infserver.models.inkling.kernels import (
  CORES,
  N_CHUNKS,
  NT,
  WEIGHTS,
  WIDTH,
  attn_ar_residual,
  attn_out_kernel,
  controller,
  copy_rows,
  embed,
  kv_append_kernel,
  kv_attend_kernel,
  mix_messages,
  moe_add,
  moe_add_tp2,
  moe_down,
  moe_up,
  next_token,
  qkv_layout,
  qkv_project,
  route_topk8_kernel,
  unembed,
)
from infserver.sampler import make_rng, sample_token

_DEFAULT_CFG = {
  "num_hidden_layers": 24,
  "vocab_size": 201024,
  "unpadded_vocab_size": 200058,
  "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
  "sliding_window_size": 1024,
  "n_layers_per_attn_res_block": 3,
  "route_scale": 8.0,
  "log_scaling_n_floor": 128,
  "log_scaling_alpha": 0.1,
  "final_logit_softcapping": 30.0,
  "eos_token_id": 200006,
  "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
}


def bf16_np(buf: Buffer) -> np.ndarray:
  return (buf.numpy(raw=True).ravel().astype(np.uint32) << 16).view(np.float32)


class Inkling2Mini:
  """Inkling 2 Mini v4 runtime driver (TP=1 and TP=2 Ethernet, plus offline graph lowering)."""

  def __init__(
    self,
    max_ctx: int = 2048,
    layers: list[int] | None = None,
    head: bool = True,
    offline: bool = False,
    tp: int = 1,
    bfp8_dense: bool = False,
  ):
    assert tp in (1, 2), f"tp must be 1 or 2, got {tp}"
    t0, self.offline, self.tp, self.bfp8_dense = time.perf_counter(), offline, tp, bfp8_dense
    cfg_path = WEIGHTS / "nvfp4/config.json"
    if cfg_path.exists():
      self.cfg = json.loads(cfg_path.read_text())["text_config"]
    elif offline:
      self.cfg = dict(_DEFAULT_CFG)
    else:
      raise FileNotFoundError(f"Inkling config not found: {cfg_path}")

    cfg, lc = self.cfg, self.cfg["loop_config"]
    self.loop = range(lc["core_start"], lc["core_end"])
    self.passes, self.n_layers, self.max_ctx = lc["num_passes"], cfg["num_hidden_layers"], max_ctx
    self.ql = qkv_layout(tp)
    self.hq, self.hkv = self.ql.hq, self.ql.hkv
    self.inter_blk, self.inter_t = 18 // tp, 72 // tp
    self.inter_slabs = self.inter_t // 12
    self.vocab_blk = 3126 // tp
    self.attn_splits = 8 if tp == 2 else 5
    self.layer_ids = list(range(self.n_layers) if layers is None else layers)

    self.packed_dir = WEIGHTS / "bh_packed"
    self.expert_bits = {i: (8 if i >= 20 else 4) for i in range(self.n_layers)}
    if offline:
      self.cluster = None
      self.devices = list(range(tp))
      self.f = None
      self.f_bfp8 = None
    else:
      from safetensors import safe_open
      model_st = self.packed_dir / "model.safetensors"
      if not model_st.exists():
        raise FileNotFoundError(
          f"Pre-packed Inkling weights not found: {model_st}. "
          "Run `python3 -m infserver.models.pack_weights --model inkling`."
        )
      self.f = safe_open(str(model_st), framework="np")
      meta = self.f.metadata() or {}
      if meta.get("format") != "blackhole_packed_v1":
        raise ValueError(f"Expected blackhole_packed_v1 format in {model_st}, got {meta.get('format')!r}")
      if "expert_bits" in meta:
        self.expert_bits = {int(k): int(v) for k, v in json.loads(meta["expert_bits"]).items()}
      if bfp8_dense:
        bfp8_st = self.packed_dir / "dense_bfp8.safetensors"
        if not bfp8_st.exists():
          raise FileNotFoundError(
            f"Pre-packed Inkling BFP8 dense weights not found: {bfp8_st}. "
            "Run `python3 -m infserver.models.pack_weights --model inkling`."
          )
        self.f_bfp8 = safe_open(str(bfp8_st), framework="np")
      else:
        self.f_bfp8 = None
      if tp == 2:
        self.cluster = get_cluster()
        self.devices = list(self.cluster.cards[:2])
      else:
        self.cluster = None
        self.devices = [get_card(0)]

    self.ranks = [self._init_rank(r, head=head) for r in range(tp)]
    self.l1_floor = min(r.l1_floor for r in self.ranks)
    r0 = self.ranks[0]
    self.embed_norm, self.norm, self.output_query = r0.embed_norm, r0.norm, r0.output_query
    self.message_queries, self.tau, self.s, self.layers = r0.message_queries, r0.tau, r0.s, r0.layers
    if head:
      self.embed, self.unembed = r0.embed, r0.unembed
    self.reset([])
    if not offline:
      print(f"Loaded {len(self.layer_ids)} layers (tp={tp}, bfp8={bfp8_dense}) in {time.perf_counter() - t0:.2f}s", flush=True)

  def _l1_policy(self, i: int) -> tuple[bool, bool]:
    """(o_in_l1, r_in_l1): keep hot loop layers in worker L1 with comfortable scratch headroom."""
    if self.tp == 2:
      return i < self.loop.stop, True
    return i in range(self.loop.start, self.loop.stop - 2), i in self.loop

  def _init_rank(self, rank: int, *, head: bool) -> SimpleNamespace:
    cfg, dev, cl, ql = self.cfg, self.devices[rank], self.cluster, self.ql
    floor = [L1_END]

    def _desc_l1(spec: Buffer, cores: int = CORES, name: str = "") -> Buffer:
      floor[0] -= round_up(max(64, spec.nbytes), 64)
      return spec.replace(space=AddrSpace.LOCAL, cores=cores, name=f"r{rank}.{name}")

    def _desc(spec: Buffer, name: str = "") -> Buffer:
      return spec.replace(name=f"r{rank}.{name}")

    def _up(a, spec: Buffer) -> Buffer:
      return upload_buffer(a, dtype=spec.dtype, shape=spec, device=dev, cluster=cl)

    mk = (lambda spec, k="": _desc(spec, k)) if self.offline else (lambda spec, k="": Buffer.zeros(spec, device=dev))
    dense_dt = dtypes.bfp8 if self.bfp8_dense else dtypes.bf16

    if self.offline:
      embed_norm = _desc(Buffer((N_CHUNKS, 4, 1, 16), dtypes.f32), "embed_norm")
      norm = _desc(Buffer((N_CHUNKS, 4, 1, 16), dtypes.f32), "norm")
      output_query = _desc(Buffer((N_CHUNKS, 4, 1, 16), dtypes.f32), "output_query")
      message_queries = _desc(Buffer((48, N_CHUNKS, 4, 1, 16), dtypes.f32), "message_queries")
      embed_w = _desc(Buffer((cfg["vocab_size"], N_CHUNKS, 4, 1, 16), dtypes.bf16), "embed") if head else None
      unembed_w = _desc(Buffer((self.vocab_blk, 18, 8, 4, 16, 16), dense_dt), "unembed") if head else None
      layers = {i: self._abstract_layer(i, _desc_l1, _desc) for i in self.layer_ids}
    else:
      embed_norm = _up(self.f.get_tensor("embed_norm"), Buffer((N_CHUNKS, 4, 1, 16), dtypes.f32))
      norm = _up(self.f.get_tensor("norm"), Buffer((N_CHUNKS, 4, 1, 16), dtypes.f32))
      output_query = _up(self.f.get_tensor("output_query"), Buffer((N_CHUNKS, 4, 1, 16), dtypes.f32))
      message_queries = _up(self.f.get_tensor("message_queries"), Buffer((48, N_CHUNKS, 4, 1, 16), dtypes.f32))
      if head:
        embed_w = _up(self.f.get_tensor("embed"), Buffer((cfg["vocab_size"], N_CHUNKS, 4, 1, 16), dtypes.bf16))
        u_src = self.f_bfp8 if self.bfp8_dense else self.f
        u_arr = (
          u_src.get_tensor("unembed")
          if self.tp == 1
          else u_src.get_slice("unembed")[rank * self.vocab_blk : (rank + 1) * self.vocab_blk]
        )
        unembed_w = _up(u_arr, Buffer((self.vocab_blk, 18, 8, 4, 16, 16), dense_dt))
      else:
        embed_w, unembed_w = None, None
      layers = {i: self.load_layer(i, rank, dev, cl) for i in self.layer_ids}

    # Reuse the normalized hidden vector in L1 between the router and the selected MoE projections.
    hidden = Buffer((1, NT, 16, 16), dtypes.bf16)
    s = SimpleNamespace(
      hidden=_desc_l1(hidden, name="hidden") if self.offline else Buffer.l1(hidden, device=dev, cores=CORES),
      streams=mk(Buffer((9, N_CHUNKS, 4, 1, 16), dtypes.f32), "streams"),
      messages=mk(Buffer((48, N_CHUNKS, 4, 1, 16), dtypes.f32), "messages"),
      gated=mk(Buffer((3, N_CHUNKS, 4, 1, 16), dtypes.f32), "gated"),
      qkv=mk(Buffer((ql.buf_blocks, 2, 1, 16), dtypes.f32), "qkv"),
      attn=mk(Buffer((self.hq, 2, 4, 1, 16), dtypes.bf16), "attn"),
      hn=mk(Buffer((N_CHUNKS, 4, 1, 16), dtypes.bf16), "hn"),
      router=mk(Buffer((8, 1, 16), dtypes.f32), "router"),
      ids=mk(Buffer((1, 1, 16), dtypes.i32), "ids"),
      wts=mk(Buffer((1, 1, 16), dtypes.f32), "wts"),
      act=mk(Buffer((8, self.inter_blk, 4, 1, 16), dtypes.bf16), "act"),
      parts=mk(Buffer((8, 36, 4, 1, 16), dtypes.f32), "parts"),
      logits=mk(Buffer((self.vocab_blk, 4, 1, 16), dtypes.f32), "logits"),
      best_v=mk(Buffer((CORES, 4, 1, 16), dtypes.f32), "best_v"),
      best_i=mk(Buffer((CORES, 4, 1, 16), dtypes.i32), "best_i"),
      out=mk(Buffer((1, 1, 16), dtypes.i32), "out"),
    )
    scale = np.maximum(np.arange(1, -(-self.max_ctx // 16) * 16 + 1) / cfg["log_scaling_n_floor"], 1.0)
    tau_spec = Buffer((len(scale) // 16, 1, 16), dtypes.f32)
    tau = _desc(tau_spec, "tau") if self.offline else _up(1.0 + cfg["log_scaling_alpha"] * np.log(scale), tau_spec)
    return SimpleNamespace(
      rank=rank, dev=dev, l1_floor=floor[0], vocab_offset=rank * self.vocab_blk * 64,
      embed_norm=embed_norm, norm=norm, output_query=output_query, message_queries=message_queries,
      embed=embed_w, unembed=unembed_w, layers=layers, s=s, tau=tau, caches={},
    )

  def _abstract_layer(self, i: int, _l1, _desc) -> SimpleNamespace:
    full, bits = i not in self.cfg["local_layer_ids"], (8 if i >= 20 else 4)
    wdt = dtypes.bfp8 if bits == 8 else dtypes.bfp4
    dense_dt = dtypes.bfp8 if self.bfp8_dense else dtypes.bf16
    o_in_l1, r_in_l1 = self._l1_policy(i)
    k_per = 24 // self.tp
    mlp_conv_spec = Buffer((16, 4, 3, 3, 1, 16), dtypes.f32) if self.tp == 2 else Buffer((72, 4, 2, 1, 16), dtypes.f32)
    l: dict[str, Buffer] = dict(
      bias=_l1(Buffer((8, 1, 16), dtypes.f32), CORES, f"l{i}.bias"),
      router=(_l1(Buffer((9, 1, 16, 16), dtypes.bf16), CORES, f"l{i}.router_l1") if r_in_l1
              else _desc(Buffer((8, 16, 9, 1, 16, 16), dtypes.bf16), f"l{i}.router")),
      o=(_l1(Buffer((3, k_per, 3, 16, 16), dtypes.bf16), 128, f"l{i}.o_l1") if o_in_l1
         else _desc(Buffer((16, 8, 3, k_per, 3, 16, 16), dtypes.bf16), f"l{i}.o")),
      qkv=_desc(Buffer((self.ql.blocks[full], N_CHUNKS, 4, 2, 16, 16), dense_dt), f"l{i}.qkv"),
      q_scale=_desc(Buffer((self.hq, 2, 4, 1, 16), dtypes.f32), f"l{i}.q_scale"),
      r_scale=_desc(Buffer((self.hq, 1, 16), dtypes.f32), f"l{i}.r_scale"),
      rel=_desc(Buffer((16, 68, 16, 16), dtypes.bf16), f"l{i}.rel"),
      attn_conv=_desc(Buffer((16, 4, 3, 3, 1, 16), dtypes.f32), f"l{i}.attn_conv"),
      mlp_conv=_desc(mlp_conv_spec, f"l{i}.mlp_conv"),
      kv_conv=_desc(Buffer((2, self.hkv, 4, 2, 4, 1, 16), dtypes.f32), f"l{i}.kv_conv"),
      qkv_norms=_desc(Buffer((3, N_CHUNKS, 4, 1, 16), dtypes.f32), f"l{i}.qkv_norms"),
      mlp_norm=_desc(Buffer((1, N_CHUNKS, 4, 1, 16), dtypes.f32), f"l{i}.mlp_norm"),
      w13=_desc(Buffer((128, 2, self.inter_blk, 12, 12, 4, 16, 16), wdt), f"l{i}.w13"),
      w2=_desc(Buffer((128, 36, self.inter_slabs, 12, 4, 16, 16), wdt), f"l{i}.w2"),
      mlp_query=_desc(Buffer((1, N_CHUNKS, 4, 1, 16), dtypes.f32), f"l{i}.mlp_query"),
    )
    if i:
      l["attn_query"] = _desc(Buffer((3 if full else 1, N_CHUNKS, 4, 1, 16), dtypes.f32), f"l{i}.attn_query")
    if i in self.loop:
      for who, n in (("akv", 3), ("mlp", 1)):
        l[who + "_down"] = _desc(Buffer((n * 36, 8, 4, 16, 16), dtypes.bf16), f"l{i}.{who}_down")
        l[who + "_fg"] = _desc(Buffer((n * 36, 2, 4, 4, 16, 16), dtypes.bf16), f"l{i}.{who}_fg")
    return SimpleNamespace(full=full, bits=bits, o_l1=o_in_l1, r_l1=r_in_l1, **l)

  def load_layer(self, i: int, rank: int, dev, cl) -> SimpleNamespace:
    f = self.f
    f_dense = self.f_bfp8 if self.bfp8_dense else self.f
    pre = f"layers.{i}."

    def _up(a, spec: Buffer) -> Buffer:
      return upload_buffer(a, dtype=spec.dtype, shape=spec, device=dev, cluster=cl)

    full = i not in self.cfg["local_layer_ids"]
    bits = self.expert_bits[i]
    wdt = dtypes.bfp8 if bits == 8 else dtypes.bfp4
    dense_dt = dtypes.bfp8 if self.bfp8_dense else dtypes.bf16
    o_in_l1, r_in_l1 = self._l1_policy(i)
    k_per = 24 // self.tp

    bias_src = _up(f.get_tensor(pre + "bias"), Buffer((1, 8, 1, 16), dtypes.f32))
    (bias,) = Buffer.shard_l1(bias_src, (dev,), lambda _r, _x, _y: 0)
    bias_src.free()

    l1_weights: dict[str, Buffer] = dict(bias=bias)
    router_src = _up(f.get_tensor(pre + "router"), Buffer((8, 16, 9, 1, 16, 16), dtypes.bf16))
    if r_in_l1:
      (router_l1,) = Buffer.shard_l1(router_src, (dev,), lambda _r, x, y: ((x * 10 + y) % 8, ((x * 10 + y) // 8) % 16))
      router_src.free()
      l1_weights["router"] = router_l1
    else:
      l1_weights["router"] = router_src

    o_arr = f.get_tensor(pre + "o") if self.tp == 1 else f.get_slice(pre + "o_tp2")[rank]
    o_src = _up(o_arr, Buffer((16, 8, 3, k_per, 3, 16, 16), dtypes.bf16))
    if o_in_l1:
      (o_l1,) = Buffer.shard_l1(
        o_src, (dev,), lambda _r, x, y: ((x * 10 + y) % 16, (x * 10 + y) // 16) if x * 10 + y < 128 else None
      )
      o_src.free()
      l1_weights["o"] = o_l1
    else:
      l1_weights["o"] = o_src

    if self.tp == 1:
      qkv_arr = f_dense.get_tensor(pre + "qkv")
      q_scale_arr = f.get_tensor(pre + "q_scale")
      r_scale_arr = f.get_tensor(pre + "r_scale")
      mc_arr, mc_spec = f.get_tensor(pre + "mlp_conv"), Buffer((72, 4, 2, 1, 16), dtypes.f32)
      kv_conv_arr = f.get_tensor(pre + "kv_conv")
      w13_arr = f.get_tensor(pre + "w13")
      w2_arr = f.get_tensor(pre + "w2")
    else:
      qkv_arr = read_block_slices(
        f_dense,
        pre + "qkv",
        (
          (rank * 48, (rank + 1) * 48),
          (96 + rank * 48, 96 + (rank + 1) * 48),
          (192 + rank * 16, 192 + (rank + 1) * 16),
          (224 + rank * 16, 224 + (rank + 1) * 16),
          (256 + rank * 6, 256 + (rank + 1) * 6),
        ),
        extra=f_dense.get_slice(pre + "qkv_tail_tp2")[rank],
      )
      q_scale_arr = f.get_slice(pre + "q_scale")[rank * self.hq : (rank + 1) * self.hq]
      r_scale_arr = f.get_slice(pre + "r_scale")[rank * self.hq : (rank + 1) * self.hq]
      mc_arr, mc_spec = f.get_tensor(pre + "mlp_conv_tp2"), Buffer((16, 4, 3, 3, 1, 16), dtypes.f32)
      kv_conv_arr = f.get_slice(pre + "kv_conv")[:, rank * self.hkv : (rank + 1) * self.hkv]
      w13_arr = f.get_slice(pre + "w13")[:, :, rank * self.inter_blk : (rank + 1) * self.inter_blk]
      w2_arr = f.get_slice(pre + "w2")[:, :, rank * self.inter_slabs : (rank + 1) * self.inter_slabs]

    l: dict[str, Buffer] = dict(
      qkv=_up(qkv_arr, Buffer((self.ql.blocks[full], N_CHUNKS, 4, 2, 16, 16), dense_dt)),
      q_scale=_up(q_scale_arr, Buffer((self.hq, 2, 4, 1, 16), dtypes.f32)),
      r_scale=_up(r_scale_arr, Buffer((self.hq, 1, 16), dtypes.f32)),
      rel=_up(f.get_tensor(pre + "rel"), Buffer((16, 68, 16, 16), dtypes.bf16)),
      attn_conv=_up(f.get_tensor(pre + "attn_conv"), Buffer((16, 4, 3, 3, 1, 16), dtypes.f32)),
      mlp_conv=_up(mc_arr, mc_spec),
      kv_conv=_up(kv_conv_arr, Buffer((2, self.hkv, 4, 2, 4, 1, 16), dtypes.f32)),
      qkv_norms=_up(f.get_tensor(pre + "qkv_norms"), Buffer((3, N_CHUNKS, 4, 1, 16), dtypes.f32)),
      mlp_norm=_up(f.get_tensor(pre + "mlp_norm"), Buffer((1, N_CHUNKS, 4, 1, 16), dtypes.f32)),
      w13=_up(w13_arr, Buffer((128, 2, self.inter_blk, 12, 12, 4, 16, 16), wdt)),
      w2=_up(w2_arr, Buffer((128, 36, self.inter_slabs, 12, 4, 16, 16), wdt)),
      mlp_query=_up(f.get_tensor(pre + "mlp_query"), Buffer((1, N_CHUNKS, 4, 1, 16), dtypes.f32)),
    )
    if i:
      l["attn_query"] = _up(f.get_tensor(pre + "attn_query"), Buffer((3 if full else 1, N_CHUNKS, 4, 1, 16), dtypes.f32))
    if i in self.loop:
      for who, n in (("akv", 3), ("mlp", 1)):
        l[who + "_down"] = _up(f.get_tensor(pre + who + "_down"), Buffer((n * 36, 8, 4, 16, 16), dtypes.bf16))
        l[who + "_fg"] = _up(f.get_tensor(pre + who + "_fg"), Buffer((n * 36, 2, 4, 4, 16, 16), dtypes.bf16))
    return SimpleNamespace(full=full, bits=bits, o_l1=o_in_l1, r_l1=r_in_l1, **l1_weights, **l)

  def reset(self, prompt: list[int]):
    t_spec = Buffer((self.max_ctx + 1, 1, 16), dtypes.i32)
    arr = None if self.offline else np.array([[t] * 16 for t in prompt + [0] * (self.max_ctx + 1 - len(prompt))], np.int32)
    for r in self.ranks:
      r.caches = {}
      if self.offline:
        r.s.tokens = t_spec.replace(name=f"r{r.rank}.tokens")
      else:
        r.s.tokens = upload_buffer(arr, dtype=dtypes.i32, shape=t_spec, device=r.dev)
      if len(r.layers) == self.n_layers:
        for i in r.layers:
          for p in range(self.passes if i in self.loop else 1):
            self.cache(i, p, r)
    self.caches = self.ranks[0].caches

  def cache(self, i: int, p: int, r: SimpleNamespace | None = None) -> SimpleNamespace:
    if r is None:
      r = self.ranks[0]
    if (i, p) not in r.caches:
      ctx = self.max_ctx if r.layers[i].full else min(self.max_ctx, self.cfg["sliding_window_size"] + 512)
      mk = (lambda spec, nm: spec.replace(name=f"r{r.rank}.l{i}_p{p}.{nm}")) if self.offline else (lambda spec, nm: Buffer.zeros(spec, device=r.dev))
      mr_spec = Buffer((4, 16, 3, 3, 1, 16), dtypes.f32) if self.tp == 2 else Buffer((4, 72, 2, 1, 16), dtypes.f32)
      r.caches[i, p] = SimpleNamespace(
        ctx=ctx,
        kv=mk(Buffer((self.hkv, -(-ctx // 16), 2, 8, 16, 16), dtypes.bf16), "kv"),
        kv_ring=mk(Buffer((4, 2, self.hkv, 2, 4, 1, 16), dtypes.f32), "kv_ring"),
        attn_ring=mk(Buffer((4, 16, 3, 3, 1, 16), dtypes.f32), "attn_ring"),
        mlp_ring=mk(mr_spec, "mlp_ring"),
      )
    return r.caches[i, p]

  def build_reset_caches(self, g):
    """Enqueue on-device zeroing of all KV caches and 4-tap conv rings across all stages and ranks."""
    for r in self.ranks:
      for p, i in self.stages():
        if (i, p) not in r.caches: continue
        c = r.caches[i, p]
        zero_tiles.enqueue(g, c.kv.view(-1, 16, 16))
        zero_tiles.enqueue(g, c.kv_ring.view(-1, 16, 16))
        zero_tiles.enqueue(g, c.attn_ring.view(-1, 16, 16))
        zero_tiles.enqueue(g, c.mlp_ring.view(-1, 16, 16))

  def control(self, graph, r: SimpleNamespace, l: SimpleNamespace, who: str, query: Buffer, n: int, first: int, n_s: int):
    s = r.s
    controller(n).specialize(first=first, n_s=n_s).enqueue(graph, s.streams, query, s.messages,
               getattr(l, f"{who}_down"), getattr(l, f"{who}_fg"), s.gated)

  def attention(self, graph, i: int, row: int, pos: int | Param, p: int = 0) -> int:
    ql = self.ql
    boundary = i % self.cfg["n_layers_per_attn_res_block"] == 0
    next_row = row + boundary
    for r in self.ranks:
      s, l, c = r.s, r.layers[i], self.cache(i, p, r)
      if p:
        self.control(graph, r, l, "akv", l.attn_query, 3, 4 * (i - self.loop.start), row + 1)
      x_map = ql.inputs if l.full else ql.inputs[:4 if p else 1]
      qkv = qkv_project.specialize(n_s=3 if p else row + 1, x_map=x_map)
      qkv.enqueue(graph, s.gated if p else s.streams, l.qkv_norms, l.qkv, s.qkv, l.attn_query if i and not p else None)
      qkv_t8 = s.qkv.view(-1, 2, 4, 1, 16)
      append = kv_append_kernel(self.hkv).specialize(full=l.full, k_t8=ql.k_t8, dyn_row=ql.dyn_row)
      append.enqueue(graph, qkv_t8, c.kv_ring, l.kv_conv, c.kv.view(self.hkv, -1, 2, 8, 16, 1, 16), pos=pos)
      attend = kv_attend_kernel(self.hq, self.attn_splits).specialize(global_attn=l.full, r_row=ql.r_row, sink_row=ql.sink_row)
      attend.enqueue(graph, qkv_t8, l.q_scale, l.r_scale, l.rel, r.tau, c.kv, s.attn, pos=pos)
      attn_k = s.attn.view(8, 24 // self.tp, 1, 16)
      streams_16 = s.streams.view(9, 16, 3, 3, 1, 16)
      project = attn_out_kernel(l.o_l1, self.tp)
      if self.tp == 1:
        op, inputs = project, (attn_k, l.o)
      else:
        op, inputs = attn_ar_residual, (project.enqueue(graph, attn_k, l.o),)
      op.specialize(boundary=boundary).enqueue(graph, *inputs, c.attn_ring, l.attn_conv, streams_16, pos=pos, row=next_row)
    return next_row

  def mlp(self, graph, i: int, row: int, pos: int | Param, p: int = 0):
    for r in self.ranks:
      s, l, c = r.s, r.layers[i], self.cache(i, p, r)
      if p:
        self.control(graph, r, l, "mlp", l.mlp_query, 1, 4 * (i - self.loop.start) + 3, row + 1)
      route = route_topk8_kernel(l.r_l1).specialize(n_s=1 if p else row + 1, scale=self.cfg["route_scale"])
      ids_l1, wts_l1 = route.enqueue(
        graph, s.gated if p else s.streams, l.mlp_norm, l.router, l.bias, s.hn, s.router, s.ids, s.wts, s.hidden, None if p else l.mlp_query,
      )
      moe_up.enqueue(graph, s.hidden.view(12, 12, 1, 16), l.w13, ids_l1, wts_l1, s.act.view(8 * self.inter_blk, 4, 1, 16))
      moe_down.enqueue(graph, s.act.view(8, self.inter_slabs, 12, 1, 16), l.w2, ids_l1, s.parts.view(288, 4, 1, 16))
      add, shape = (moe_add_tp2, (16, 3, 3, 1, 16)) if self.tp == 2 else (moe_add, (72, 2, 1, 16))
      add.enqueue(graph, s.parts.view(8, *shape), c.mlp_ring, l.mlp_conv, s.streams.view(9, *shape), pos=pos, row=row)

  def stages(self):
    yield from ((0, i) for i in range(self.loop.stop))
    yield from ((p, i) for p in range(1, self.passes) for i in self.loop)
    yield from ((0, i) for i in range(self.loop.stop, self.n_layers))

  def body(self, graph, pos: int | Param):
    row = 0
    for r in self.ranks:
      embed.enqueue(graph, r.embed, r.s.tokens, r.embed_norm, r.s.streams, pos=pos)
    for p, i in self.stages():
      if i == self.loop.start:
        for r in self.ranks:
          moves = ((2, 5), (3, 6), (7, 0), (8, 1)) if p else ((0, 7), (1, 8))
          copy_rows.specialize(moves=moves).enqueue(graph, r.s.streams.view(9, NT, 16, 16))
          if p:
            mix_messages.specialize(row=5).enqueue(graph, r.s.streams, r.message_queries, r.s.messages)
        row = 1
      row = self.attention(graph, i, row, pos, p)
      self.mlp(graph, i, row, pos, p)

  def head(self, graph, pos: int | Param):
    for r in self.ranks:
      s = r.s
      unembed.specialize(cap=self.cfg["final_logit_softcapping"]).enqueue(
        graph, s.streams, r.norm.view(1, N_CHUNKS, 4, 1, 16), r.output_query.view(1, N_CHUNKS, 4, 1, 16),
        r.unembed, s.logits, s.best_v, s.best_i,
      )
      pick = next_token.specialize(vocab_offset=r.vocab_offset, tp=self.tp)
      pick.enqueue(graph, s.best_v, s.best_i, s.tokens, s.out, pos=pos)

  @classmethod
  def trace_offline(cls, max_ctx: int = 1024, tp: int = 1, bfp8_dense: bool = False) -> tuple[Queue, Queue, Inkling2Mini]:
    m = cls(max_ctx=max_ctx, offline=True, tp=tp, bfp8_dense=bfp8_dense)
    pos = Param("pos", "i", bounds=(0, max_ctx - 1))
    body_g = Queue(stage="emit", l1_floor=m.l1_floor)
    m.body(body_g, pos)
    head_g = Queue(stage="emit", l1_floor=body_g.l1_floor)
    m.head(head_g, pos)
    m.l1_floor = head_g.l1_floor
    return body_g, head_g, m

  def write_tokens_at(self, base: int, token_ids) -> None:
    arr = np.repeat(np.asarray(token_ids, dtype=np.int32)[:, None], 16, axis=1)
    raw = arr.tobytes()
    off = base * 64
    for r in self.ranks:
      r.dev.copy_host(True, r.s.tokens.mem.addr + off, raw, len(raw))

  def generate(
    self,
    prompt: list[int],
    n: int,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    seed: int | None = None,
  ) -> Iterator[int]:
    self.reset(prompt)
    if not prompt or len(prompt) + n - 1 > self.max_ctx:
      raise ValueError("invalid prompt or context length")
    from tinybh.x280 import X280Sampler

    pos_p = Param("pos", "i", bounds=(0, self.max_ctx - 1))
    unpadded_v = int(self.cfg["unpadded_vocab_size"])
    logit_shards = [r.s.logits for r in self.ranks]
    sampler = X280Sampler(self.ranks[0].dev)

    body_g = Queue(self.cluster)
    self.body(body_g, pos_p)
    body = body_g.compile()

    head_g = Queue(self.cluster)
    self.head(head_g, pos_p)
    sampler.enqueue(head_g, logit_shards, vocab_size=unpadded_v)
    head = head_g.compile()

    decode_g = Queue(self.cluster)
    self.body(decode_g, pos_p)
    self.head(decode_g, pos_p)
    sampler.enqueue(decode_g, logit_shards, vocab_size=unpadded_v)
    decode = decode_g.compile()

    params = SamplingParams(
      max_tokens=max(1, n),
      temperature=temperature,
      top_k=top_k,
      top_p=top_p,
      min_p=min_p,
      repetition_penalty=repetition_penalty,
      seed=seed,
    )
    rng = make_rng(seed) if not params.is_greedy else None
    history = list(prompt)

    try:
      for i in range(len(prompt) - 1):
        body.run({"pos": i}, wait=True)
      # Final prompt token + all decode steps run in one fused graph (body + head + X280 sample).
      for i in range(len(prompt) - 1, len(prompt) + n - 1):
        decode.run({"pos": i, **sampler.patches(params, history, rng)}, wait=True)
        tok = sampler.token()
        if not params.is_greedy:
          self.write_tokens_at(i + 1, (tok,))
        history.append(tok)
        yield tok
    finally:
      sampler.close()


def check_golden(model: Inkling2Mini, layer: int, p: int, n_tokens: int):
  g = np.load(WEIGHTS / f"golden/{layer}_{p}_decode.npz")
  streams, ql, errs, hits = g["streams"], model.ql, dict[str, list[float]](), 0
  n_tokens, t0 = min(n_tokens, streams.shape[1]), time.perf_counter()
  model.reset([])
  for i in range(n_tokens):
    pos, was = i, np.pad(streams[:, i], ((0, 9 - len(streams)), (0, 0)))
    msg_arr = np.pad(g["messages"][:, i], ((first := 4 * (layer - model.loop.start), 44 - first), (0, 0))) if p else None
    for r in model.ranks:
      r.s.streams = upload_buffer(was, shape=Buffer((9, N_CHUNKS, 4, 1, 16), dtypes.f32), device=r.dev)
      if p:
        r.s.messages = upload_buffer(msg_arr, shape=Buffer((48, N_CHUNKS, 4, 1, 16), dtypes.f32), device=r.dev)
    graph = Queue(model.cluster)
    row = model.attention(graph, layer, len(streams) - 1, pos, p)
    graph.compile().run(wait=True)
    qkvs = [r.s.qkv.numpy(raw=True).ravel() for r in model.ranks]
    res = model.ranks[0].s.streams.numpy(raw=True).reshape(9, WIDTH)[row]
    if model.tp == 2:
      res1 = model.ranks[1].s.streams.numpy(raw=True).reshape(9, WIDTH)[row]
      assert np.allclose(res, res1, atol=1e-4, rtol=1e-4), f"TP=2 rank mismatch after attention at tok {i}"
    graph = Queue(model.cluster)
    model.mlp(graph, layer, row, pos, p)
    graph.compile().run(wait=True)
    out = model.ranks[0].s.streams.numpy(raw=True).reshape(9, WIDTH)[row]
    if model.tp == 2:
      out1 = model.ranks[1].s.streams.numpy(raw=True).reshape(9, WIDTH)[row]
      assert np.allclose(out, out1, atol=1e-4, rtol=1e-4), f"TP=2 rank mismatch after mlp at tok {i}"
    sink = np.concatenate([q[ql.sink_row * 16 :][: ql.hq] for q in qkvs])
    gate_raw = np.concatenate([q[ql.b_gate * 32 : ql.b_gate * 32 + ql.hq * 128] for q in qkvs])
    attn_cat = np.concatenate([bf16_np(r.s.attn) for r in model.ranks])
    moe_sum = sum(r.s.parts.numpy(raw=True).reshape(8, WIDTH).sum(0) for r in model.ranks)
    s0 = model.ranks[0].s
    got = dict(
      sink=sink, gate=1 / (1 + np.exp(-gate_raw)), attn=attn_cat, a=res - was[row], hn=bf16_np(s0.hn),
      logits=s0.router.numpy(raw=True).ravel(), weights=s0.wts.numpy(raw=True).ravel()[:8], moe=moe_sum, out=out,
    )
    ids = s0.ids.numpy(raw=True).ravel()[:8]
    hits += np.isin(ids, g["ids"][i]).sum()
    for k, v in got.items():
      want = g[k][i].astype(np.float64)
      if k != "weights" or np.array_equal(ids, g["ids"][i]):
        errs.setdefault(k, []).append(np.linalg.norm(v - want) / np.linalg.norm(want))
  print(f"\n=== Golden {layer}_{p} (tp={model.tp}): {n_tokens} tokens in {time.perf_counter() - t0:.2f}s, {hits}/{8 * n_tokens} experts the same ===")
  for k, v in errs.items():
    print(f"  {k:8s} mean={np.mean(v):.4e} max={np.max(v):.4e}", flush=True)
    assert np.mean(v) < 1.5e-2, f"layer {layer}_{p}: {k} is off by {np.mean(v):.4e}"


def load_tokenizer(tokenizer_path: str | Path | None = None):
  """Load Inkling tokenizer: prefers HF `tokenizer.json`, falls back to tiktoken."""
  tok_json = Path(tokenizer_path) if tokenizer_path else (WEIGHTS / "nvfp4/tokenizer.json")
  if tok_json.exists():
    from tokenizers import Tokenizer
    return ("hf", Tokenizer.from_file(str(tok_json)))
  import tiktoken
  lines = (WEIGHTS / "nvfp4/tiktoken/tokenizer.model").read_text().split()
  special = json.loads((WEIGHTS / "nvfp4/tokenizer_config.json").read_text())["added_tokens_decoder"]
  pat = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
  enc = tiktoken.Encoding(
    name="inkling2",
    pat_str=pat,
    mergeable_ranks={base64.b64decode(t): int(r) for t, r in zip(lines[::2], lines[1::2])},
    special_tokens={v["content"]: int(k) for k, v in special.items()},
  )
  return ("tiktoken", enc)
