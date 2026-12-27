"""PyTorch reference & speculative verification harness for Inkling 2 Mini's DSpark / MTP drafter.

Architecture (verified against official vLLM/SGLang Inkling 2 DSpark and real Blackhole silicon):
  - 3-layer dense GQA transformer (24 Q / 8 KV heads, head_dim=128, SwiGLU intermediate=9216,
    local sliding-window layers [0, 2] with window=1024, global layer [1], NeoX RoPE theta=1e6).
  - DFlare layer-wise feature fusion: fuse_alpha = softmax(fuse_weight, dim=-1) [4, 4] mixes
    4 tapped target hidden states (target_layer_ids=[5, 23, 41, 48] -> 1-indexed after stages
    4, 22, 40 and post-final-norm stage 47) per draft layer + Markov head, followed by RMSNorm
    (dflare_norm) and context KV projection (k_proj_ctx, k_norm_ctx, RoPE, v_proj_ctx).
  - Draft input block of size 8: slot 0 = embed_norm(embed(anchor_token)), slots 1..7 = mask_embed.
    Bidirectional attention within the 8-token block + full/windowed attention to prefix context KV.
  - Sequential recurrent Markov head (markov_head_type="rnn_hidden", rank=256) over the 7 draft
    slots (out[:, 1:]):
      raw = rnn_proj([state, markov_w1[prev_tok], draft_hidden_step, f_rnn])  # [B, 768] in fp32
      g, c, o = raw.chunk(3, dim=-1)
      state  = sigmoid(g) * state + (1 - sigmoid(g)) * tanh(c)
      latent = tanh(o)
      logits = softcap(base_logits_step + latent @ (lm_head @ hidden_out.W).T + lm_head @ hidden_out.b, 30.0)

Offline self-check:
  python3 -m examples.inkling_dspark --check
Verify against dumped Blackhole traces:
  python3 -m examples.inkling_dspark --verify-traces /path/to/inkling_chat_traces.pt
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "weights/inkling-2-mini"


# =============================================================================
# Configuration
# =============================================================================


@dataclass(frozen=True)
class DSparkConfig:
    hidden_size: int = 2304
    num_hidden_layers: int = 3
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9216
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    local_layer_ids: tuple[int, ...] = (0, 2)
    sliding_window_size: int = 1024
    block_size: int = 8
    markov_rank: int = 256
    markov_head_type: str = "rnn_hidden"
    target_layer_ids: tuple[int, ...] = (5, 23, 41, 48)
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    final_logit_softcapping: float = 30.0

    @property
    def gamma(self) -> int:
        """Number of speculative draft tokens proposed per block (block_size - 1)."""
        return self.block_size - 1

    @property
    def num_context_features(self) -> int:
        return len(self.target_layer_ids)

    @property
    def gqa_groups(self) -> int:
        assert self.num_attention_heads % self.num_key_value_heads == 0
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_model_config(cls, config_path: Path | str) -> DSparkConfig:
        raw = json.loads(Path(config_path).read_text())
        tc = raw["text_config"]
        mc = raw["mtp_config"]
        return cls(
            hidden_size=int(mc["hidden_size"]),
            num_hidden_layers=int(mc["num_hidden_layers"]),
            num_attention_heads=int(mc["num_attention_heads"]),
            num_key_value_heads=int(mc["num_key_value_heads"]),
            head_dim=int(mc["head_dim"]),
            intermediate_size=int(mc["intermediate_size"]),
            max_position_embeddings=int(mc["max_position_embeddings"]),
            rms_norm_eps=float(mc["rms_norm_eps"]),
            rope_theta=float(mc["rope_theta"]),
            local_layer_ids=tuple(int(i) for i in mc["local_layer_ids"]),
            sliding_window_size=int(mc["sliding_window_size"]),
            block_size=int(mc["block_size"]),
            markov_rank=int(mc["markov_rank"]),
            markov_head_type=str(mc["markov_head_type"]),
            target_layer_ids=tuple(int(i) for i in mc["target_layer_ids"]),
            vocab_size=int(tc["vocab_size"]),
            unpadded_vocab_size=int(tc["unpadded_vocab_size"]),
            final_logit_softcapping=float(tc["final_logit_softcapping"]),
        )


# =============================================================================
# Core Verified Primitives
# =============================================================================


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Standard RMSNorm computed in fp32 and cast back to input dtype."""
    xf = x.float()
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float()).to(x.dtype)


def mix_rmsnorm(
    targets: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """DFlare layer-wise target feature fusion + RMSNorm.

    Args:
      targets: [..., num_taps, hidden_size] raw tapped target hidden states.
      alpha:   [num_taps] softmax-normalized row of fuse_weight.
      weight:  [hidden_size] dflare_norm.weight.
    """
    mixed = torch.einsum("...fd,f->...d", targets.float(), alpha.float())
    inv_rms = torch.rsqrt((mixed * mixed).mean(dim=-1, keepdim=True) + eps)
    return (mixed * inv_rms * weight.float()).to(targets.dtype)


def rope_cos_sin(
    max_pos: int, head_dim: int = 128, theta: float = 1000000.0, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute fp32 NeoX RoPE cos/sin tables of shape [max_pos, head_dim // 2]."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope_neox(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply NeoX (rotate-half) rotary embeddings to x of shape [..., T, H, D]."""
    c = cos[positions].unsqueeze(-2)  # [..., T, 1, D//2]
    s = sin[positions].unsqueeze(-2)
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    return out.to(x.dtype)


def markov_gate(raw: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Inkling 2 DSpark Markov RNN cell (rnn_hidden).

    Splits raw [..., 3 * r] into (g_raw, c_raw, o_raw):
      g         = sigmoid(g_raw)
      c         = tanh(c_raw)
      latent    = tanh(o_raw)
      new_state = g * state + (1 - g) * c
    """
    r = state.shape[-1]
    g = torch.sigmoid(raw[..., :r].float())
    c = torch.tanh(raw[..., r : 2 * r].float())
    latent = torch.tanh(raw[..., 2 * r : 3 * r].float())
    new_state = g * state.float() + (1.0 - g) * c
    return new_state.to(state.dtype), latent.to(state.dtype)


def softcap_logits(logits: torch.Tensor, cap: float = 30.0) -> torch.Tensor:
    """Apply Gemma/Inkling tanh logit softcapping in fp32."""
    if cap <= 0.0:
        return logits.float()
    return cap * torch.tanh(logits.float() / cap)


def filtered_probs(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    history: Sequence[int] = (),
) -> torch.Tensor:
    """Compute exact float64 sampling probabilities with repetition penalty, temperature, top-k, min-p, and top-p.

    Shared identically by both DSpark drafting and target rejection sampling so speculative verification
    remains 100% lossless and avoids prose tail-token acceptance collapse.
    """
    x = logits.double().clone()
    vocab = x.shape[-1]

    if repetition_penalty != 1.0 and history:
        ids = sorted({int(t) for t in history if 0 <= int(t) < vocab})
        if ids:
            idx_t = torch.tensor(ids, dtype=torch.long, device=x.device)
            vals = x.index_select(-1, idx_t)
            rp = float(repetition_penalty)
            penalized = torch.where(vals > 0.0, vals / rp, vals * rp)
            x.index_copy_(-1, idx_t, penalized)

    if temperature <= 0.0:
        out = torch.zeros_like(x)
        out.scatter_(-1, x.argmax(dim=-1, keepdim=True), 1.0)
        return out

    x = x / float(temperature)

    if 0 < top_k < vocab:
        top_vals, _ = torch.topk(x, int(top_k), dim=-1)
        thresh = top_vals[..., -1:]
        x = torch.where(x >= thresh, x, torch.full_like(x, float("-inf")))

    probs = torch.softmax(x, dim=-1)

    if 0.0 < min_p < 1.0:
        p_max = probs.max(dim=-1, keepdim=True).values
        keep = probs >= (float(min_p) * p_max)
        # Always keep at least the argmax token
        argmax_idx = probs.argmax(dim=-1, keepdim=True)
        keep.scatter_(-1, argmax_idx, True)
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        csum = torch.cumsum(sorted_p, dim=-1)
        shifted = torch.zeros_like(csum)
        shifted[..., 1:] = csum[..., :-1]
        keep_sorted = shifted < float(top_p)
        keep_sorted[..., 0] = True
        sorted_p = torch.where(keep_sorted, sorted_p, torch.zeros_like(sorted_p))
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_p)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    return probs


def attn_res_mix(rows: torch.Tensor, query: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact AttnRes depth-attention mix matching examples/inkling.py mix(rows, query).

    Used to compute Inkling 2 Mini's final pre-norm hidden state from streams[:5] and output_query.
    rows: [..., N, D], query: [D] -> returns [..., D] in fp32.
    """
    rf = rows.float()
    qf = query.float()
    inv = torch.rsqrt((rf * rf).mean(dim=-1, keepdim=True) + eps)
    scores = (rf * qf).sum(dim=-1) * inv.squeeze(-1) / math.sqrt(rf.shape[-1])
    weights = torch.softmax(scores, dim=-1).unsqueeze(-1) * inv
    return (rf * weights).sum(dim=-2)


# =============================================================================
# Draft KV Cache (Prefix Context K/V + Last Committed f_rnn)
# =============================================================================


class DSparkKVCache:
    """Incremental context KV cache for the 3-layer DSpark draft model.

    Stores precomputed context keys & values projected from committed target hidden states,
    plus the staged `f_rnn` vector from the last committed token's target features.
    Temporary draft-block KV pairs are never committed here; only verified target tokens are.
    """

    def __init__(
        self,
        cfg: DSparkConfig,
        max_ctx: int = 2048,
        batch_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        self.cfg = cfg
        self.max_ctx = max_ctx
        self.batch_size = batch_size
        self.dtype = dtype
        self.device = torch.device(device)
        self.k = torch.zeros(
            (cfg.num_hidden_layers, batch_size, max_ctx, cfg.num_key_value_heads, cfg.head_dim),
            dtype=dtype,
            device=self.device,
        )
        self.v = torch.zeros_like(self.k)
        self.f_rnn = torch.zeros((batch_size, cfg.hidden_size), dtype=dtype, device=self.device)
        self.seq_len = 0

    def reset(self) -> None:
        self.seq_len = 0
        self.f_rnn.zero_()

    def rollback(self, new_len: int) -> None:
        """Roll back logical cache length (e.g. if speculative pre-commits are ever used)."""
        if not (0 <= new_len <= self.seq_len):
            raise ValueError(f"Invalid rollback length {new_len} for seq_len={self.seq_len}")
        self.seq_len = new_len

    def append(
        self,
        k_layers: list[torch.Tensor],
        v_layers: list[torch.Tensor],
        f_rnn_last: torch.Tensor,
    ) -> None:
        """Append T_new committed context tokens ([B, T_new, H_kv, D] per layer) and update f_rnn."""
        t_new = k_layers[0].shape[1]
        end = self.seq_len + t_new
        if end > self.max_ctx:
            raise ValueError(f"DSparkKVCache overflow: {end} > max_ctx={self.max_ctx}")
        for i in range(self.cfg.num_hidden_layers):
            self.k[i, :, self.seq_len : end].copy_(k_layers[i])
            self.v[i, :, self.seq_len : end].copy_(v_layers[i])
        self.f_rnn.copy_(f_rnn_last)
        self.seq_len = end

    def get_context(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (k_ctx, v_ctx) of shape [B, T_win, H_kv, D] respecting sliding window on local layers."""
        end = self.seq_len
        if layer_idx in self.cfg.local_layer_ids and end > self.cfg.sliding_window_size:
            start = end - self.cfg.sliding_window_size
        else:
            start = 0
        return self.k[layer_idx, :, start:end], self.v[layer_idx, :, start:end]

    def get_context_start(self, layer_idx: int) -> int:
        """Return absolute start position of the context window returned by `get_context(layer_idx)`."""
        end = self.seq_len
        if layer_idx in self.cfg.local_layer_ids and end > self.cfg.sliding_window_size:
            return end - self.cfg.sliding_window_size
        return 0


# =============================================================================
# DSpark Draft Modules (Exact PyTorch Reference)
# =============================================================================


class DSparkSelfAttention(nn.Module):
    """Bidirectional block self-attention over prefix context K/V and the 8-token draft block."""

    def __init__(self, cfg: DSparkConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.is_local = layer_idx in cfg.local_layer_ids
        h = cfg.hidden_size
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim

        self.q_proj = nn.Linear(h, q_dim, bias=False)
        self.k_proj = nn.Linear(h, kv_dim, bias=False)
        self.v_proj = nn.Linear(h, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, h, bias=False)

        self.k_proj_ctx = nn.Linear(h, kv_dim, bias=False)
        self.v_proj_ctx = nn.Linear(h, kv_dim, bias=False)

        self.q_norm = nn.Parameter(torch.ones(cfg.head_dim))
        self.k_norm = nn.Parameter(torch.ones(cfg.head_dim))
        self.k_norm_ctx = nn.Parameter(torch.ones(cfg.head_dim))

    def project_context_kv(
        self,
        ctx_normed: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project DFlare-mixed, RMSNormed context features [B, T, H] -> (k_ctx, v_ctx) [B, T, H_kv, D]."""
        bs, t, _ = ctx_normed.shape
        k = self.k_proj_ctx(ctx_normed).view(bs, t, self.cfg.num_key_value_heads, self.cfg.head_dim)
        v = self.v_proj_ctx(ctx_normed).view(bs, t, self.cfg.num_key_value_heads, self.cfg.head_dim)
        k = rmsnorm(k, self.k_norm_ctx, self.cfg.rms_norm_eps)
        k = apply_rope_neox(k, positions, cos, sin)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        ctx_start: int = 0,
    ) -> torch.Tensor:
        """Bidirectional attention for block x [B, block_size, H] attending to [ctx, block].
        On local layers, enforces exact per-query sliding window `(q_pos - k_pos) < sliding_window_size`."""
        bs, blk, _ = x.shape
        q = self.q_proj(x).view(bs, blk, self.cfg.num_attention_heads, self.cfg.head_dim)
        k = self.k_proj(x).view(bs, blk, self.cfg.num_key_value_heads, self.cfg.head_dim)
        v = self.v_proj(x).view(bs, blk, self.cfg.num_key_value_heads, self.cfg.head_dim)

        q = apply_rope_neox(rmsnorm(q, self.q_norm, self.cfg.rms_norm_eps), positions, cos, sin)
        k = apply_rope_neox(rmsnorm(k, self.k_norm, self.cfg.rms_norm_eps), positions, cos, sin)

        k_all = torch.cat([k_ctx, k], dim=1)  # [B, T_ctx + blk, H_kv, D]
        v_all = torch.cat([v_ctx, v], dim=1)

        # GQA expansion (3 query heads per KV head)
        g = self.cfg.gqa_groups
        k_rep = k_all.repeat_interleave(g, dim=2)
        v_rep = v_all.repeat_interleave(g, dim=2)

        scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k_rep.float()) * (self.cfg.head_dim ** -0.5)
        if self.is_local and k_ctx.shape[1] > 0:
            t_ctx = k_ctx.shape[1]
            k_ctx_pos = torch.arange(ctx_start, ctx_start + t_ctx, device=positions.device, dtype=positions.dtype)
            k_pos = torch.cat([k_ctx_pos, positions], dim=0)
            # Enforce exact per-query sliding window against prefix keys (block keys remain bidirectional)
            in_window = (positions[:, None] - k_pos[None, :]) < self.cfg.sliding_window_size
            scores = scores.masked_fill(~in_window.view(1, 1, blk, t_ctx + blk), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.einsum("bhqk,bkhd->bqhd", probs, v_rep.float())
        attn_out = attn_out.reshape(bs, blk, self.cfg.num_attention_heads * self.cfg.head_dim).to(x.dtype)
        return self.o_proj(attn_out)


class DSparkMLP(nn.Module):
    """Standard SwiGLU feed-forward network (intermediate_size=9216)."""

    def __init__(self, cfg: DSparkConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x).float())
        up = self.up_proj(x).float()
        return self.down_proj((gate * up).to(x.dtype))


class DSparkLayer(nn.Module):
    def __init__(self, cfg: DSparkConfig, layer_idx: int) -> None:
        super().__init__()
        self.eps = cfg.rms_norm_eps
        self.input_layernorm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.post_attention_layernorm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.dflare_norm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.self_attn = DSparkSelfAttention(cfg, layer_idx)
        self.mlp = DSparkMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        ctx_start: int = 0,
    ) -> torch.Tensor:
        h = rmsnorm(x, self.input_layernorm, self.eps)
        x = (x.float() + self.self_attn(h, positions, k_ctx, v_ctx, cos, sin, ctx_start=ctx_start).float()).to(x.dtype)
        h_mlp = rmsnorm(x, self.post_attention_layernorm, self.eps)
        x = (x.float() + self.mlp(h_mlp).float()).to(x.dtype)
        return x


class DSparkMarkovHead(nn.Module):
    """Sequential recurrent (`rnn_hidden`) Markov head over the 7 draft positions.

    Folds `hidden_out` into the shared target LM head in fp64:
      fold_weight = lm_head @ hidden_out.weight   [V, r]
      fold_bias   = lm_head @ hidden_out.bias     [V]
    so each sequential step needs only a rank-256 matmul ([B, 256] @ [256, V]) instead of
    a full hidden-size LM head GEMV.
    """

    def __init__(self, cfg: DSparkConfig) -> None:
        super().__init__()
        self.cfg = cfg
        r, h = cfg.markov_rank, cfg.hidden_size
        self.dflare_norm = nn.Parameter(torch.ones(h))
        self.markov_w1 = nn.Embedding(cfg.vocab_size, r)
        self.rnn_proj = nn.Linear(2 * r + 2 * h, 3 * r, bias=True)
        self.hidden_out = nn.Linear(r, h, bias=True)
        self.register_buffer("fold_weight", None, persistent=False)
        self.register_buffer("fold_bias", None, persistent=False)

    @torch.no_grad()
    def attach_lm_head(self, lm_head_weight: torch.Tensor) -> None:
        """Precompute folded `[V, r]` weight and `[V]` bias in fp64 (chunked to keep peak RAM low)."""
        v_rows = lm_head_weight.shape[0]
        r = self.cfg.markov_rank
        proj = self.hidden_out.weight.double()
        bias = self.hidden_out.bias.double()
        # Keep fp32 on CPU (20x faster BLAS SGEMM than bf16 on x86); keep target dtype on GPU/accelerator.
        out_dtype = torch.float32 if lm_head_weight.device.type == "cpu" else lm_head_weight.dtype
        fw = torch.empty((v_rows, r), dtype=out_dtype, device=lm_head_weight.device)
        fb = torch.empty((v_rows,), dtype=out_dtype, device=lm_head_weight.device)
        for start in range(0, v_rows, 4096):
            sl = slice(start, min(start + 4096, v_rows))
            head = lm_head_weight[sl].double()
            fw[sl].copy_(head @ proj)
            fb[sl].copy_(head @ bias)
        self.fold_weight = fw
        self.fold_bias = fb

    def precompute_context(self, draft_hidden: torch.Tensor, f_rnn: torch.Tensor) -> torch.Tensor:
        """Apply rnn_proj[:, 2r:] and bias to [draft_hidden, f_rnn] for all gamma steps at once.

        Args:
          draft_hidden: [B, gamma, H]
          f_rnn:        [B, H]
        Returns:
          context: [B, gamma, 3 * r] in fp32.
        """
        bs, gamma, _ = draft_hidden.shape
        r = self.cfg.markov_rank
        f_exp = f_rnn.unsqueeze(1).expand(bs, gamma, -1)
        inp = torch.cat([draft_hidden, f_exp], dim=-1).float()  # [B, gamma, 2*H]
        w_ctx = self.rnn_proj.weight[:, 2 * r :].float()
        return F.linear(inp, w_ctx, self.rnn_proj.bias.float())

    def step(
        self,
        state: torch.Tensor,
        prev_tokens: torch.Tensor,
        context_step: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one sequential recurrence step.

        Args:
          state:        [B, r] previous recurrent state (zeros at step 0).
          prev_tokens:  [B] previous token IDs (anchor token at step 0).
          context_step: [B, 3 * r] fp32 precomputed context term for this step.
        Returns:
          new_state: [B, r]
          latent:    [B, r]
        """
        r = self.cfg.markov_rank
        prev_emb = self.markov_w1(prev_tokens.long())
        rec_in = torch.cat([state.to(prev_emb.dtype), prev_emb], dim=-1).float()
        w_rec = self.rnn_proj.weight[:, : 2 * r].float()
        raw = context_step.float() + F.linear(rec_in, w_rec)
        return markov_gate(raw, state)

    def step_bias(self, latent: torch.Tensor, lm_head_weight: torch.Tensor | None = None) -> torch.Tensor:
        """Project rank-r latent to vocab logit bias [B, V] using folded head (or unfolded fallback)."""
        if self.fold_weight is not None and self.fold_bias is not None:
            return F.linear(latent.to(self.fold_weight.dtype), self.fold_weight, self.fold_bias).float()
        assert lm_head_weight is not None, "Call attach_lm_head() or pass lm_head_weight"
        delta_h = self.hidden_out(latent.to(self.hidden_out.weight.dtype))
        return F.linear(delta_h.to(lm_head_weight.dtype), lm_head_weight).float()

    @torch.no_grad()
    def decode_block(
        self,
        base_logits: torch.Tensor,
        draft_hidden: torch.Tensor,
        f_rnn: torch.Tensor,
        anchor_tokens: torch.Tensor,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        history: Sequence[int] = (),
        max_draft_tokens: int | None = None,
        min_draft_prob: float = 0.0,
        generator: torch.Generator | None = None,
        lm_head_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequentially sample/argmax up to `max_draft_tokens` (<= gamma) draft tokens across the block.

        Supports exact sampling filters (`top_k`, `top_p`, `min_p`, `repetition_penalty`) and
        optional confidence early-exit (`min_draft_prob`) to avoid wasting draft/MoE-verify compute
        on low-confidence prose continuations.
        """
        bs, full_gamma, vocab = base_logits.shape
        gamma = full_gamma if max_draft_tokens is None else max(1, min(int(max_draft_tokens), full_gamma))
        context = self.precompute_context(draft_hidden[:, :gamma], f_rnn)  # [B, gamma, 3*r]
        state = torch.zeros((bs, self.cfg.markov_rank), dtype=draft_hidden.dtype, device=draft_hidden.device)
        prev_tokens = anchor_tokens.long()

        draft_list: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []
        running_hist = list(history) if (repetition_penalty != 1.0 and bs == 1) else []

        cap = self.cfg.final_logit_softcapping
        for j in range(gamma):
            state, latent = self.step(state, prev_tokens, context[:, j])
            bias = self.step_bias(latent, lm_head_weight=lm_head_weight)
            logits = softcap_logits(base_logits[:, j].float() + bias, cap)
            logits_list.append(logits)

            if temperature <= 0.0 and repetition_penalty == 1.0:
                prev_tokens = logits.argmax(dim=-1)
                if min_draft_prob > 0.0:
                    conf = torch.softmax(logits, dim=-1).max(dim=-1).values.min().item()
                else:
                    conf = 1.0
            else:
                probs = filtered_probs(
                    logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    history=running_hist,
                )
                if temperature <= 0.0:
                    prev_tokens = probs.argmax(dim=-1)
                else:
                    prev_tokens = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
                conf = probs.gather(-1, prev_tokens.unsqueeze(-1)).min().item() if min_draft_prob > 0.0 else 1.0

            draft_list.append(prev_tokens)
            if repetition_penalty != 1.0 and bs == 1:
                running_hist.append(int(prev_tokens[0].item()))
            if min_draft_prob > 0.0 and conf < min_draft_prob:
                break

        draft_tokens = torch.stack(draft_list, dim=1)
        step_logits = torch.stack(logits_list, dim=1)
        return draft_tokens, step_logits


@dataclass(frozen=True)
class DraftResult:
    draft_tokens: torch.Tensor  # [B, gamma]
    draft_logits: torch.Tensor  # [B, gamma, V] softcapped fp32 logits
    verify_tokens: torch.Tensor  # [B, block_size] = [anchor, draft_0, ..., draft_{gamma-1}]
    draft_hidden: torch.Tensor  # [B, gamma, H]


class DSparkMTP(nn.Module):
    """Complete PyTorch reference for Inkling 2 Mini's DSpark / MTP drafter."""

    def __init__(self, cfg: DSparkConfig, max_rope_len: int = 8192) -> None:
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList([DSparkLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.fuse_weight = nn.Parameter(
            torch.zeros(cfg.num_hidden_layers + 1, cfg.num_context_features)
        )
        self.mask_embed = nn.Parameter(torch.zeros(cfg.hidden_size))
        self.markov_head = DSparkMarkovHead(cfg)

        cos, sin = rope_cos_sin(max_rope_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)

        # Shared target weights (attached via attach_target_weights)
        self.embed_weight: torch.Tensor | None = None
        self.embed_norm_weight: torch.Tensor | None = None
        self.lm_head_weight: torch.Tensor | None = None

    @property
    def fuse_alpha(self) -> torch.Tensor:
        """Row-wise softmax mixture weights [num_layers + 1, num_taps]."""
        return torch.softmax(self.fuse_weight.float(), dim=-1)

    def _ensure_rope(self, max_needed: int) -> None:
        if max_needed > self.cos_cache.shape[0]:
            new_len = max(max_needed, self.cos_cache.shape[0] * 2)
            cos, sin = rope_cos_sin(new_len, self.cfg.head_dim, self.cfg.rope_theta, device=self.cos_cache.device)
            self.cos_cache = cos
            self.sin_cache = sin

    @torch.no_grad()
    def attach_target_weights(
        self,
        embed_weight: torch.Tensor,
        embed_norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        fold_lm_head: bool = True,
    ) -> None:
        """Share the target model's embedding table, embed_norm, and unpadded LM head."""
        self.embed_weight = embed_weight
        self.embed_norm_weight = embed_norm_weight
        self.lm_head_weight = lm_head_weight[: self.cfg.unpadded_vocab_size]
        if fold_lm_head:
            self.markov_head.attach_lm_head(self.lm_head_weight)

    def load_mtp_state_dict(self, tensors: dict[str, torch.Tensor]) -> None:
        """Load exact tensors from `mtp.safetensors` with strict key & shape checking."""
        param_map: dict[str, torch.Tensor] = {
            "fuse_weight": self.fuse_weight,
            "mask_embed": self.mask_embed,
            "norm.weight": self.norm,
            "markov_head.dflare_norm.weight": self.markov_head.dflare_norm,
            "markov_head.markov_w1.weight": self.markov_head.markov_w1.weight,
            "markov_head.rnn_proj.weight": self.markov_head.rnn_proj.weight,
            "markov_head.rnn_proj.bias": self.markov_head.rnn_proj.bias,
            "markov_head.hidden_out.weight": self.markov_head.hidden_out.weight,
            "markov_head.hidden_out.bias": self.markov_head.hidden_out.bias,
        }
        for i, layer in enumerate(self.layers):
            p = f"layers.{i}"
            param_map.update({
                f"{p}.dflare_norm.weight": layer.dflare_norm,
                f"{p}.input_layernorm.weight": layer.input_layernorm,
                f"{p}.post_attention_layernorm.weight": layer.post_attention_layernorm,
                f"{p}.self_attn.q_proj.weight": layer.self_attn.q_proj.weight,
                f"{p}.self_attn.k_proj.weight": layer.self_attn.k_proj.weight,
                f"{p}.self_attn.v_proj.weight": layer.self_attn.v_proj.weight,
                f"{p}.self_attn.o_proj.weight": layer.self_attn.o_proj.weight,
                f"{p}.self_attn.k_proj_ctx.weight": layer.self_attn.k_proj_ctx.weight,
                f"{p}.self_attn.v_proj_ctx.weight": layer.self_attn.v_proj_ctx.weight,
                f"{p}.self_attn.q_norm.weight": layer.self_attn.q_norm,
                f"{p}.self_attn.k_norm.weight": layer.self_attn.k_norm,
                f"{p}.self_attn.k_norm_ctx.weight": layer.self_attn.k_norm_ctx,
                f"{p}.mlp.gate_proj.weight": layer.mlp.gate_proj.weight,
                f"{p}.mlp.up_proj.weight": layer.mlp.up_proj.weight,
                f"{p}.mlp.down_proj.weight": layer.mlp.down_proj.weight,
            })

        expected = set(param_map.keys())
        got = set(tensors.keys())
        if expected != got:
            raise ValueError(
                f"MTP checkpoint keys mismatch: missing={sorted(expected - got)}, extra={sorted(got - expected)}"
            )
        with torch.no_grad():
            for name, param in param_map.items():
                src = tensors[name]
                if tuple(src.shape) != tuple(param.shape):
                    raise ValueError(f"{name}: expected shape {tuple(param.shape)}, got {tuple(src.shape)}")
                param.copy_(src.to(dtype=param.dtype, device=param.device))

    @classmethod
    def from_pretrained(
        cls,
        weights_dir: Path | str = DEFAULT_WEIGHTS,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        max_rope_len: int = 8192,
        fold_lm_head: bool = True,
    ) -> DSparkMTP:
        """Load DSparkMTP from Inkling 2 Mini checkpoint (`nvfp4/mtp.safetensors` + `tt.safetensors`)."""
        wdir = Path(weights_dir)
        cfg = DSparkConfig.from_model_config(wdir / "nvfp4/config.json")
        model = cls(cfg, max_rope_len=max_rope_len).to(dtype=dtype, device=device)

        mtp_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(wdir / "nvfp4/mtp.safetensors"), framework="pt") as f:
            for k in f.keys():
                mtp_tensors[k] = f.get_tensor(k)
        model.load_mtp_state_dict(mtp_tensors)

        with safe_open(str(wdir / "tt.safetensors"), framework="pt") as f:
            embed_w = f.get_tensor("model.llm.embed.weight").to(dtype=dtype, device=device)
            embed_norm_w = f.get_tensor("model.llm.embed_norm.weight").to(dtype=dtype, device=device)
            lm_head_w = f.get_tensor("model.llm.unembed.weight")[: cfg.unpadded_vocab_size].to(
                dtype=dtype, device=device
            )
        model.attach_target_weights(embed_w, embed_norm_w, lm_head_w, fold_lm_head=fold_lm_head)
        model.eval()
        return model

    @torch.no_grad()
    def commit_target_features(
        self,
        kv_cache: DSparkKVCache,
        target_features: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project newly committed target features into the draft KV cache and update f_rnn.

        Args:
          kv_cache:        DSparkKVCache holding previously committed context KV.
          target_features: [B, T_new, 4, H] (or [T_new, 4, H] for B=1) tapped hidden states
                           at `target_layer_ids = [5, 23, 41, 48]`.
          positions:       Optional [T_new] position indices (defaults to `seq_len .. seq_len+T_new-1`).
        Returns:
          f_rnn: [B, H] updated Markov-head context vector for the last committed token.
        """
        if target_features.ndim == 3:
            target_features = target_features.unsqueeze(0)
        bs, t_new, n_taps, hidden = target_features.shape
        assert n_taps == self.cfg.num_context_features and hidden == self.cfg.hidden_size
        if positions is None:
            positions = torch.arange(
                kv_cache.seq_len, kv_cache.seq_len + t_new, dtype=torch.long, device=target_features.device
            )
        self._ensure_rope(int(positions.max().item()) + self.cfg.block_size + 1)

        alpha = self.fuse_alpha.to(target_features.device)
        k_layers, v_layers = [], []
        for i, layer in enumerate(self.layers):
            ctx = mix_rmsnorm(target_features, alpha[i], layer.dflare_norm, self.cfg.rms_norm_eps)
            k_i, v_i = layer.self_attn.project_context_kv(ctx, positions, self.cos_cache, self.sin_cache)
            k_layers.append(k_i)
            v_layers.append(v_i)

        f_rnn = mix_rmsnorm(
            target_features[:, -1], alpha[-1], self.markov_head.dflare_norm, self.cfg.rms_norm_eps
        )
        kv_cache.append(k_layers, v_layers, f_rnn)
        return f_rnn

    def embed_block(self, anchor_tokens: torch.Tensor) -> torch.Tensor:
        """Build [B, block_size, H] draft block input: normalized anchor embedding + 7 mask_embeds."""
        assert self.embed_weight is not None and self.embed_norm_weight is not None
        bs = anchor_tokens.shape[0]
        x = self.mask_embed.view(1, 1, -1).expand(bs, self.cfg.block_size, -1).clone()
        anchor_emb = F.embedding(anchor_tokens.long(), self.embed_weight)
        x[:, 0] = rmsnorm(anchor_emb, self.embed_norm_weight, self.cfg.rms_norm_eps)
        return x

    @torch.no_grad()
    def forward_backbone(self, anchor_tokens: torch.Tensor, kv_cache: DSparkKVCache) -> torch.Tensor:
        """Run the 3-layer bidirectional block transformer and return draft_hidden [B, gamma, H]."""
        block_start = kv_cache.seq_len
        blk = self.cfg.block_size
        self._ensure_rope(block_start + blk)
        positions = torch.arange(block_start, block_start + blk, dtype=torch.long, device=anchor_tokens.device)

        x = self.embed_block(anchor_tokens)
        for i, layer in enumerate(self.layers):
            k_ctx, v_ctx = kv_cache.get_context(i)
            x = layer(x, positions, k_ctx, v_ctx, self.cos_cache, self.sin_cache, ctx_start=kv_cache.get_context_start(i))
        out = rmsnorm(x, self.norm, self.cfg.rms_norm_eps)
        return out[:, 1:].contiguous()  # [B, gamma, H]

    @torch.no_grad()
    def propose(
        self,
        anchor_tokens: torch.Tensor,
        kv_cache: DSparkKVCache,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        history: Sequence[int] = (),
        max_draft_tokens: int | None = None,
        min_draft_prob: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> DraftResult:
        """Propose up to `max_draft_tokens` (default gamma=7) draft tokens given anchor token(s) and context KV."""
        assert self.lm_head_weight is not None, "Call attach_target_weights() before propose()"
        if anchor_tokens.ndim == 0:
            anchor_tokens = anchor_tokens.unsqueeze(0)
        draft_hidden = self.forward_backbone(anchor_tokens, kv_cache)
        k_lim = self.cfg.gamma if max_draft_tokens is None else max(1, min(int(max_draft_tokens), self.cfg.gamma))
        base_logits = F.linear(draft_hidden[:, :k_lim].to(self.lm_head_weight.dtype), self.lm_head_weight).float()
        draft_tokens, draft_logits = self.markov_head.decode_block(
            base_logits=base_logits,
            draft_hidden=draft_hidden[:, :k_lim],
            f_rnn=kv_cache.f_rnn,
            anchor_tokens=anchor_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            history=history,
            max_draft_tokens=k_lim,
            min_draft_prob=min_draft_prob,
            generator=generator,
            lm_head_weight=self.lm_head_weight,
        )
        verify_tokens = torch.cat([anchor_tokens.long().unsqueeze(1), draft_tokens], dim=1)
        return DraftResult(
            draft_tokens=draft_tokens,
            draft_logits=draft_logits,
            verify_tokens=verify_tokens,
            draft_hidden=draft_hidden[:, : draft_tokens.shape[1]],
        )


# =============================================================================
# Exact Speculative Verification & Rollback Harness
# =============================================================================


@dataclass(frozen=True)
class VerifyResult:
    accepted: int  # number of draft tokens accepted in [0, gamma]
    bonus_token: int  # replacement/bonus token sampled from target at position `accepted`
    emitted_tokens: list[int]  # draft_tokens[:accepted] + [bonus_token] (length = accepted + 1)
    commit_len: int  # number of verified block tokens to commit into KV cache (= accepted + 1)


def verify_greedy(draft_tokens: Sequence[int] | torch.Tensor, target_logits: torch.Tensor) -> VerifyResult:
    """Exact greedy speculative verification.

    Args:
      draft_tokens:  [gamma] drafted token IDs proposed after anchor.
      target_logits: [gamma + 1, V] target logits from verifying [anchor, d_0, ..., d_{gamma-1}].
                     Row `j` predicts the token following `verify_tokens[j]`.
    """
    draft = draft_tokens.tolist() if isinstance(draft_tokens, torch.Tensor) else list(draft_tokens)
    gamma = len(draft)
    assert target_logits.shape[0] == gamma + 1
    target_preds = target_logits.argmax(dim=-1).tolist()

    accepted = 0
    for j in range(gamma):
        if draft[j] == target_preds[j]:
            accepted += 1
        else:
            break
    bonus = int(target_preds[accepted])
    emitted = [int(t) for t in draft[:accepted]] + [bonus]
    return VerifyResult(accepted=accepted, bonus_token=bonus, emitted_tokens=emitted, commit_len=accepted + 1)


def verify_rejection_sampling(
    draft_tokens: Sequence[int] | torch.Tensor,
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    history: Sequence[int] = (),
    generator: torch.Generator | None = None,
) -> VerifyResult:
    """Exact lossless speculative rejection sampling (Leviathan et al. 2023 / Chen et al. 2023).

    Guarantees output distribution is mathematically identical to sampling directly from `target_logits`
    under `(temperature, top_k, top_p, min_p, repetition_penalty)` in float64.
    Falls back to `verify_greedy` when `temperature <= 0` and `repetition_penalty == 1.0`.
    """
    if temperature <= 0.0 and repetition_penalty == 1.0:
        return verify_greedy(draft_tokens, target_logits)

    draft = draft_tokens.tolist() if isinstance(draft_tokens, torch.Tensor) else list(draft_tokens)
    gamma = len(draft)
    assert draft_logits.shape[0] == gamma and target_logits.shape[0] == gamma + 1

    accepted = 0
    bonus: int | None = None
    running_hist = list(history)
    for j in range(gamma):
        q_j = filtered_probs(
            draft_logits[j],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            history=running_hist,
        )
        p_j = filtered_probs(
            target_logits[j],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            history=running_hist,
        )
        tok = int(draft[j])
        p_tok = float(p_j[tok].item())
        q_tok = float(q_j[tok].item())
        # Never accept a zero-probability target token even if q_tok also underflowed to 0.
        accept_prob = 0.0 if p_tok <= 0.0 else (1.0 if q_tok <= 0.0 else min(1.0, p_tok / q_tok))
        u = float(torch.rand((), generator=generator, device=p_j.device).item()) if temperature > 0.0 else 0.0
        if (temperature <= 0.0 and tok == int(p_j.argmax().item())) or (temperature > 0.0 and u < accept_prob):
            accepted += 1
            if repetition_penalty != 1.0:
                running_hist.append(tok)
        else:
            if temperature <= 0.0:
                bonus = int(p_j.argmax().item())
            else:
                residual = torch.clamp(p_j - q_j, min=0.0)
                res_sum = float(residual.sum().item())
                residual = (residual / res_sum) if res_sum > 0.0 else p_j
                bonus = int(torch.multinomial(residual, num_samples=1, generator=generator).item())
            break

    if bonus is None:
        p_last = filtered_probs(
            target_logits[gamma],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            history=running_hist,
        )
        if temperature <= 0.0:
            bonus = int(p_last.argmax().item())
        else:
            bonus = int(torch.multinomial(p_last, num_samples=1, generator=generator).item())

    emitted = [int(t) for t in draft[:accepted]] + [bonus]
    return VerifyResult(accepted=accepted, bonus_token=bonus, emitted_tokens=emitted, commit_len=accepted + 1)


@dataclass
class SpecDecodeStats:
    tokens: list[int]
    verify_steps: int
    total_draft_accepted: int
    total_draft_proposed: int
    accepted_per_step: list[int]

    @property
    def mean_draft_accepted(self) -> float:
        return self.total_draft_accepted / max(1, self.verify_steps)

    @property
    def mean_tokens_per_block(self) -> float:
        return len(self.tokens) / max(1, self.verify_steps)


class TargetModelRunner(Protocol):
    """Interface that any target backend (PyTorch or Blackhole tinybh) implements for DSpark."""

    def reset(self) -> None: ...

    def prefill(self, prompt_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run target on prompt_ids [L].
        Returns:
          last_logits:  [V] softcapped logits at position L-1 (predicting anchor token at pos L).
          tap_features: [L, 4, H] tapped target hidden states at target_layer_ids=[5, 23, 41, 48].
        """
        ...

    def verify_block(self, block_tokens: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run target on 8-token verify block [anchor, d_0..d_6] starting at current committed pos.
        Returns:
          block_logits: [8, V] softcapped logits at each position of the block.
          tap_features: [8, 4, H] tapped hidden states at each position of the block.
        """
        ...

    def commit(self, commit_len: int) -> None:
        """Commit the first `commit_len` (1..8) positions of the just-verified block and roll back
        both target KV caches and Inkling 2 Mini's 4-tap `sconv` ring buffers to `prev_len + commit_len`."""
        ...


@torch.no_grad()
def speculative_generate(
    target: TargetModelRunner,
    drafter: DSparkMTP,
    prompt_ids: list[int],
    max_new_tokens: int,
    *,
    eos_token_id: int | None = 200006,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    min_draft_prob: float = 0.0,
    adaptive_gamma: bool = True,
    max_ctx: int = 2048,
    generator: torch.Generator | None = None,
) -> SpecDecodeStats:
    """End-to-end exact DSpark speculative decoding loop with KV cache & state rollback.

    At temperature == 0.0 (and repetition_penalty == 1.0), emits the EXACT same token sequence as
    standard greedy decoding. At temperature > 0.0, samples from the EXACT filtered target model
    distribution via lossless rejection sampling. With `adaptive_gamma=True`, dynamically shrinks
    draft length on low-acceptance prose regimes to avoid MoE-verification regressions while keeping
    full `gamma=7` on high-acceptance code/math.
    """
    if max_new_tokens <= 0:
        return SpecDecodeStats([], 0, 0, 0, [])

    target.reset()
    device = drafter.norm.device
    dtype = drafter.norm.dtype
    kv_cache = DSparkKVCache(drafter.cfg, max_ctx=max_ctx, batch_size=1, dtype=dtype, device=device)

    # 1. Target prefill over prompt [0 .. L-1] -> produces first token (anchor) + prompt tap features.
    last_logits, prompt_feats = target.prefill(prompt_ids)
    drafter.commit_target_features(kv_cache, prompt_feats.to(dtype=dtype, device=device))

    history = list(prompt_ids)
    if temperature <= 0.0 and repetition_penalty == 1.0:
        anchor = int(last_logits.argmax(dim=-1).item())
    else:
        probs0 = filtered_probs(
            last_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            history=history,
        )
        anchor = int(probs0.argmax().item()) if temperature <= 0.0 else int(torch.multinomial(probs0, num_samples=1, generator=generator).item())

    generated: list[int] = [anchor]
    history.append(anchor)
    if eos_token_id is not None and anchor == eos_token_id:
        return SpecDecodeStats(generated, 0, 0, 0, [])

    verify_steps = 0
    total_accepted = 0
    total_proposed = 0
    accepted_hist: list[int] = []
    ema_acc = float(drafter.cfg.gamma)

    # 2. Iterative draft -> target verify -> accept/reject -> commit & rollback.
    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        ctx_room = max_ctx - kv_cache.seq_len - 1
        if ctx_room <= 0:
            break
        gamma_cap = min(drafter.cfg.gamma, remaining, ctx_room)
        if adaptive_gamma and verify_steps > 0:
            # Keep 1-2 tokens of speculative headroom above the EMA acceptance rate (min 2, max gamma_cap)
            gamma_eff = max(1, min(gamma_cap, int(math.ceil(ema_acc)) + 2))
        else:
            gamma_eff = gamma_cap

        anchor_t = torch.tensor([anchor], dtype=torch.long, device=device)
        proposal = drafter.propose(
            anchor_t,
            kv_cache,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            history=history,
            max_draft_tokens=gamma_eff,
            min_draft_prob=min_draft_prob,
            generator=generator,
        )
        block_tokens = proposal.verify_tokens[0].tolist()  # [anchor, d_0..d_{k-1}]
        k_proposed = len(block_tokens) - 1

        block_logits, block_feats = target.verify_block(block_tokens)
        vres = verify_rejection_sampling(
            proposal.draft_tokens[0],
            proposal.draft_logits[0],
            block_logits[: k_proposed + 1],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            history=history,
            generator=generator,
        )

        verify_steps += 1
        total_accepted += vres.accepted
        total_proposed += k_proposed
        accepted_hist.append(vres.accepted)
        ema_acc = 0.6 * ema_acc + 0.4 * float(vres.accepted)

        # Commit ONLY the verified prefix [anchor, d_0..d_{accepted-1}] (length = accepted + 1).
        target.commit(vres.commit_len)
        drafter.commit_target_features(
            kv_cache, block_feats[: vres.commit_len].to(dtype=dtype, device=device)
        )

        # Emit accepted draft tokens + bonus token (stopping at max_new_tokens or EOS).
        stop = False
        for tok in vres.emitted_tokens:
            if len(generated) >= max_new_tokens:
                stop = True
                break
            generated.append(tok)
            history.append(tok)
            if eos_token_id is not None and tok == eos_token_id:
                stop = True
                break
        if stop:
            break
        anchor = vres.bonus_token

    return SpecDecodeStats(
        tokens=generated,
        verify_steps=verify_steps,
        total_draft_accepted=total_accepted,
        total_draft_proposed=total_proposed,
        accepted_per_step=accepted_hist,
    )


# =============================================================================
# Trace Verification & CLI
# =============================================================================


def extract_target_taps_from_streams(
    taps_streams: dict[int, torch.Tensor],
    output_query: torch.Tensor,
    final_norm_weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Build [T, 4, 2304] target features for `target_layer_ids = [5, 23, 41, 48]` from
    Inkling 2 Mini's AttnRes streams captured after stages 4, 22, 40, and 47.

    Mapping onto Inkling2Mini.stages() (48 total layer visits, 0-indexed 0..47):
      - target_layer_id  5 -> stage  4 = (pass=0, layer= 4), active stream streams[1]
      - target_layer_id 23 -> stage 22 = (pass=1, layer=10), active stream streams[2]
      - target_layer_id 41 -> stage 40 = (pass=2, layer=16), active stream streams[3]
      - target_layer_id 48 -> stage 47 = (pass=0, layer=23), final RMSNorm(mix(streams[:5], output_query))
    """
    final_pre = attn_res_mix(taps_streams[47], output_query, eps=eps)
    final_norm = rmsnorm(final_pre, final_norm_weight, eps=eps)
    return torch.stack(
        [
            taps_streams[4][:, 1].float(),
            taps_streams[22][:, 2].float(),
            taps_streams[40][:, 3].float(),
            final_norm.float(),
        ],
        dim=1,
    ).to(torch.bfloat16)


def verify_on_traces(traces_path: Path | str, weights_dir: Path | str = DEFAULT_WEIGHTS) -> dict[str, SpecDecodeStats]:
    """Replay saved Blackhole Inkling 2 Mini traces through DSparkMTP and report exact acceptance rates."""
    t0 = time.perf_counter()
    drafter = DSparkMTP.from_pretrained(weights_dir, dtype=torch.bfloat16, device="cpu")
    tr = torch.load(traces_path, weights_only=False)
    print(f"Loaded DSparkMTP + traces in {time.perf_counter() - t0:.2f}s", flush=True)

    oq, fnw = tr["output_query"], tr["final_norm_w"]
    all_stats: dict[str, SpecDecodeStats] = {}
    for name, p in tr["prompts"].items():
        taps = p["taps_streams"] if "taps_streams" in p else p["taps"]
        feats = extract_target_taps_from_streams(taps, oq, fnw, drafter.cfg.rms_norm_eps)
        toks = p["all_tokens"]
        L = len(p["prompt_ids"])

        kv = DSparkKVCache(drafter.cfg, max_ctx=len(toks) + 16, batch_size=1, dtype=torch.bfloat16)
        drafter.commit_target_features(kv, feats[:L])
        pos = L
        n_end = len(toks) - 1
        hist: list[int] = []
        emitted: list[int] = [toks[L]]

        while pos < n_end:
            avail = min(drafter.cfg.gamma, n_end - pos)
            anchor_t = torch.tensor([toks[pos]], dtype=torch.long)
            prop = drafter.propose(anchor_t, kv, temperature=0.0)
            draft = prop.draft_tokens[0].tolist()
            gt = toks[pos + 1 : pos + 1 + avail]
            acc = 0
            for j in range(avail):
                if draft[j] == gt[j]:
                    acc += 1
                else:
                    break
            commit_len = min(acc + 1, n_end - pos)
            drafter.commit_target_features(kv, feats[pos : pos + commit_len])
            hist.append(acc)
            emitted.extend(toks[pos + 1 : pos + 1 + commit_len])
            pos += commit_len

        stats = SpecDecodeStats(
            tokens=emitted[1:],
            verify_steps=len(hist),
            total_draft_accepted=sum(hist),
            total_draft_proposed=len(hist) * drafter.cfg.gamma,
            accepted_per_step=hist,
        )
        all_stats[name] = stats
        print(
            f"  {name:11s}: {len(stats.tokens):2d} toks in {stats.verify_steps:2d} steps | "
            f"mean_draft_acc={stats.mean_draft_accepted:.2f}/7 | "
            f"mean_tok/block={stats.mean_tokens_per_block:.2f}/8 | hist={hist}",
            flush=True,
        )
    return all_stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="run fast offline synthetic sanity check")
    ap.add_argument("--verify-traces", type=str, help="replay saved Blackhole traces and print acceptance rates")
    ap.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS))
    args = ap.parse_args()

    if args.check:
        cfg = DSparkConfig(
            hidden_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=128,
            sliding_window_size=16,
            block_size=8,
            markov_rank=16,
            vocab_size=256,
            unpadded_vocab_size=250,
        )
        m = DSparkMTP(cfg, max_rope_len=128).to(torch.float32).eval()
        m.attach_target_weights(torch.randn(256, 64), torch.ones(64), torch.randn(256, 64))
        kv = DSparkKVCache(cfg, max_ctx=64, batch_size=1, dtype=torch.float32)
        m.commit_target_features(kv, torch.randn(1, 20, 4, 64))  # > sliding_window_size=16
        res = m.propose(torch.tensor([5]), kv)
        assert res.draft_tokens.shape == (1, 7)
        assert res.draft_logits.shape == (1, 7, 250)
        assert torch.isfinite(res.draft_logits).all()

        # Verify adaptive max_draft_tokens and confidence early-exit
        res_short = m.propose(torch.tensor([5]), kv, max_draft_tokens=3)
        assert res_short.draft_tokens.shape == (1, 3) and res_short.verify_tokens.shape == (1, 4)
        res_early = m.propose(torch.tensor([5]), kv, min_draft_prob=0.999999)
        assert res_early.draft_tokens.shape[1] == 1

        # Verify local sliding-window mask prevents out-of-window prefix leakage on local layers
        kv2 = DSparkKVCache(cfg, max_ctx=64, batch_size=1, dtype=torch.float32)
        kv2.k.copy_(kv.k)
        kv2.v.copy_(kv.v)
        kv2.f_rnn.copy_(kv.f_rnn)
        kv2.seq_len = kv.seq_len
        # Perturb key at pos 4 (distance = 20 - 4 = 16 >= window=16 for slot 0 at pos 20, and >= 16 for slots 0..7)
        kv2.v[0, :, 4].add_(1000.0)
        kv2.v[2, :, 4].add_(1000.0)
        out_a = m.forward_backbone(torch.tensor([5]), kv)
        out_b = m.forward_backbone(torch.tensor([5]), kv2)
        assert torch.allclose(out_a, out_b, atol=1e-5), "Local sliding-window leaked out-of-window context token!"

        # Verify zero-probability rejection sampling bug fix (p_tok == 0 and q_tok == 0 must NOT accept)
        d_lgt = torch.full((2, 8), -1e9)
        d_lgt[0, 1] = 0.0
        d_lgt[1, 1] = 0.0
        t_lgt = torch.full((3, 8), -1e9)
        t_lgt[:, 2] = 0.0
        vr = verify_rejection_sampling([0, 0], d_lgt, t_lgt, temperature=1.0, generator=torch.Generator().manual_seed(0))
        assert vr.accepted == 0 and vr.bonus_token == 2, f"Zero-prob token wrongly accepted: {vr}"

        # Verify filtered_probs exact top-p shifted cumsum boundary
        p_test = filtered_probs(torch.log(torch.tensor([0.6, 0.3, 0.1])), temperature=1.0, top_p=0.6)
        assert p_test[0].item() == 1.0 and p_test[1].item() == 0.0 and p_test[2].item() == 0.0
        print("DSparkMTP offline synthetic + sliding-window + sampling check PASSED")
        return

    if args.verify_traces:
        verify_on_traces(args.verify_traces, args.weights)
        return

    ap.print_help()


if __name__ == "__main__":
    main()
