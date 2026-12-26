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
    ap.add_argument("--check-bh", action="store_true", help="offline trace & compile Blackhole DSpark K=8 verifier (+ drafter)")
    ap.add_argument("--verify-traces", type=str, help="replay saved Blackhole traces and print acceptance rates")
    ap.add_argument("--verify-bh", action="store_true", help="run live Blackhole K=8 + CPU drafter parity check")
    ap.add_argument("--bench-bh", action="store_true", help="run live end-to-end Blackhole DSpark parity + speed benchmark")
    ap.add_argument("--tp", type=int, default=2, choices=(1, 2), help="tensor parallelism (1 or 2 P150 cards)")
    ap.add_argument("--bfp8", action="store_true", help="quantize dense BF16 weights to BFP8 on-device")
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--tokens", type=int, default=128, help="tokens to generate for --verify-bh / --bench-bh")
    ap.add_argument("--prompts", type=str, default="raw_code,chat_code,raw_math,raw_prose", help="comma-separated prompt keys")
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

    if args.check_bh:
        check_bh_offline(tp=args.tp, max_ctx=args.max_ctx, bfp8_dense=args.bfp8)
        return

    if args.verify_traces:
        verify_on_traces(args.verify_traces, args.weights)
        return

    if args.verify_bh:
        verify_bh_live(tp=args.tp, max_ctx=args.max_ctx, bfp8_dense=args.bfp8, tokens=args.tokens, weights_dir=args.weights)
        return

    if args.bench_bh:
        prompt_keys = [k.strip() for k in args.prompts.split(",") if k.strip()]
        bench_bh_live(
            tp=args.tp,
            max_ctx=args.max_ctx,
            bfp8_dense=args.bfp8,
            tokens=args.tokens,
            prompt_keys=prompt_keys,
            weights_dir=args.weights,
        )
        return

    ap.print_help()


# =============================================================================
# Blackhole tinybh K=8 Target Verification Engine (Legacy v3 — gated so v4 PyTorch
# reference, --check, and --verify-traces import cleanly without legacy symbols)
# =============================================================================

_HAS_LEGACY_V3_BH = False
try:
    import functools
    import numpy as np
    from types import SimpleNamespace
    from tinybh import (
        Broadcast,
        CommandGraph,
        L1,
        Mut,
        Param,
        Row,
        RowMajor,
        Spec,
        Tensor,
        Tile,
        ROW_MAJOR,
        all_cores,
        bf16,
        bfp4,
        bfp8,
        blocks,
        cols,
        coord,
        core,
        dst,
        exp,
        f32,
        fpu,
        i32,
        kernel,
        l1,
        lane,
        loop,
        maximum,
        minimum,
        noc,
        on,
        pack,
        partition,
        rect,
        rsqrt,
        scalar,
        sfpu,
        shard,
        sigmoid,
        tanh,
        tile_idx,
        unpack,
        where,
    )
    from tinybh.viz import profile_marker
    from examples.inkling import (
        CORES,
        NT,
        SCALAR,
        VECTOR,
        WIDTH,
        Inkling2Mini,
        Queries,
        clip,
        faces,
        gemv,
        inv_rms,
        load_tokenizer,
        mix,
        quantize_bfp8,
        select,
        topk8,
        tt,
    )
    from examples.inkling_prefill import (
        _moe_row_range,
        prefill_project,
    )
    from examples.inkling_serve import (
        attn_out_b16_dram,
        attn_out_b16_l1,
        copy_rows_b16,
        embed_b16,
        next_token_b16,
        qkv_project_b16,
        unembed_b16,
        zero_buf,
    )
    _HAS_LEGACY_V3_BH = True
except ImportError:
    pass

DSPARK_PROMPTS: dict[str, str] = {
    "raw_code": (
        "def quicksort(arr):\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    pivot = arr[len(arr) // 2]\n"
    ),
    "chat_code": (
        "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Write a clean Python implementation of quicksort.<|end_message|>"
        "<|message_model|><|content_text|>"
    ),
    "raw_math": (
        "Theorem: The square root of 2 is irrational.\n"
        "Proof: Suppose for the sake of contradiction that sqrt(2) is rational. Then we can write"
    ),
    "raw_prose": (
        "The fall of the Western Roman Empire in the fifth century CE was the result of"
    ),
}


if _HAS_LEGACY_V3_BH:
    @kernel(cores=CORES)
    def prepare_rows_k8(
        streams: Tile[f32, 9, 16, NT],
        gamma: Tile[f32, "norms", NT],
        x: Mut[RowMajor[bf16, 3, 16, WIDTH]],
        queries: Queries = None,
        *,
        n_s,
        rows,
    ):
        """8-token prepare_rows (only active rows 0..7; 2x fewer jobs & multicast weights)."""
        g_all = noc.read(gamma[:rows], multicast=all_cores())
        q_all = noc.read(queries[:rows], multicast=all_cores()) if queries is not None else None
        for j, t in shard(rows, 8):
            src = (
                unpack.dst(noc.read(streams[j, t]))
                if q_all is None
                else mix(noc.read(streams[:n_s, t]), q_all[j])
            )
            v = src * inv_rms(src) * unpack.dst(g_all[j])
            noc.write(pack(v, dtype=bf16), to=x[j, t].as_faces())


    @kernel(cores=CORES)
    def ctrl_inputs_k8(
        streams: Tile[f32, 9, 16, NT],
        queries: Queries,
        msg_queries: Tile[f32, 48, NT],
        mixed: Mut[RowMajor[f32, 3, 2, 16, WIDTH]],
        normed: Mut[RowMajor[bf16, 3, 2, 16, WIDTH]],
        first: int,
        *,
        n,
        n_s,
    ):
        """8-token controller_inputs running both stream-mix and message-mix in parallel across n*2*8 cores."""
        f0 = first.clamp(0, 47)
        for j, i, t in shard(n, 2, 8):
            with on(i == 0):
                x0 = mix(noc.read(streams[:n_s, t]), noc.read(queries[j % queries.tiles[0]]))
                noc.write(pack(x0), to=mixed[j, 0, t].as_faces())
                noc.write(pack(x0 * inv_rms(x0), dtype=bf16), to=normed[j, 0, t].as_faces())
            with on(i == 1):
                x1 = mix(noc.read(streams[5:7, t]), noc.read(msg_queries[minimum(f0 + j, 47)]))
                noc.write(pack(x1), to=mixed[j, 1, t].as_faces())
                noc.write(pack(x1 * inv_rms(x1), dtype=bf16), to=normed[j, 1, t].as_faces())


    @functools.cache
    def ctrl_down_reduce_k8(n: int):
        @kernel(cores=(8, n))
        def _ctrl_down_reduce(
            normed: RowMajor[bf16, 3, 2, 16, WIDTH],
            w: Tile[bf16, "n", 8, 3, 12, 4],
            hidden: Mut[Tile[bf16, 3, 1, 4]],
        ):
            """Fused controller_down + 3-hop butterfly L1 K-reduce (eliminates controller_reduce + ctrl_parts)."""
            kp, j = core.x, core.y
            src_i = kp // 4
            k0 = (kp % 4) * 576
            a = noc.read(normed[j, src_i, :, k0 : k0 + 576]).chunk(16, axis=-1)
            acc = dst.alloc(Tile[f32, 4])
            for o in loop(3):
                wt = noc.read(w[j, kp, o], stages=3)
                for i in loop(12):
                    fpu.mvmul(acc, unpack.b(a[:, 12 * o + i]), unpack.a(wt[i]), fidelity=2)
            part = pack(acc)
            parts = l1.alloc(Tile[f32, 8, 4])
            noc.gather(part, to=parts[kp], root=coord(0, j))
            with on(kp == 0):
                tot = unpack.dst(parts[0])
                for k in loop(1, 8):
                    tot += unpack.dst(parts[k])
                noc.write(pack(tot, dtype=bf16), to=hidden[j, 0])

        return _ctrl_down_reduce


    @functools.cache
    def ctrl_gate_norm_k8(n: int):
        @kernel(cores=(n * 4, 9))
        def _ctrl_gate_norm(
            mixed: RowMajor[f32, 3, 2, 16, WIDTH],
            hidden: Tile[bf16, 3, 1, 4],
            w: Tile[bf16, "n", 36, 2, 4, 4],
            gamma: Tile[f32, "norms", NT],
            x_out: Mut[RowMajor[bf16, 3, 16, WIDTH]],
        ):
            """Fused controller_gate + RMSNorm on (n*4, 9) grid (eliminates gated DRAM + prepare_rows launch)."""
            j = core.x // 4
            lx = core.x % 4
            b = lx * 9 + core.y
            lead = coord(j * 4, 0)
            grp0 = rect(j * 4, 0, 4, 9, root=lead, noc=0)
            grp1 = rect(j * 4, 0, 4, 9, root=lead, noc=1)

            h = noc.read(hidden[j, 0], multicast=grp0)
            wt = noc.read(w[j, b])
            f_acc = dst.alloc(Tile[f32, 4])
            for k in loop(4):
                fpu.mvmul(f_acc, unpack.b(h[k]), unpack.a(wt[0, k]), fidelity=2)
            f_l1 = pack(1.0 - tanh(f_acc))
            g_acc = dst.alloc(Tile[f32, 4])
            for k in loop(4):
                fpu.mvmul(g_acc, unpack.b(h[k]), unpack.a(wt[1, k]), fidelity=2)
            g_l1 = pack(tanh(g_acc))

            a = unpack.dst(noc.read(mixed[j, 0, :, b * 64 : (b + 1) * 64]))
            z = unpack.dst(noc.read(mixed[j, 1, :, b * 64 : (b + 1) * 64]))
            v = unpack.dst(f_l1) * a + unpack.dst(g_l1) * z
            v_l1 = pack(v)
            ss = sfpu.sum(v * v, over=(0, cols))

            ss_all = l1.alloc(Tile[f32, 36])
            noc.gather(pack(ss), to=ss_all[b], root=lead)
            inv_l1 = l1.alloc(Tile[f32])
            with on(b == 0):
                tot = dst.alloc(Tile[f32])
                for i in loop(36):
                    tot += unpack.dst(ss_all[i])
                pack(rsqrt(tot * (1.0 / WIDTH) + 1e-6), to=inv_l1)
            noc.broadcast(inv_l1, group=grp1)

            gv = noc.read(gamma.as_rows().chunk(4, axis=-1)[j, b])
            y = unpack.dst(v_l1) * unpack.dst(inv_l1) * unpack.dst(gv)
            noc.write(pack(y, dtype=bf16, layout=ROW_MAJOR), to=x_out[j, :, b * 64 : (b + 1) * 64])

        return _ctrl_gate_norm


    @kernel(cores=CORES)
    def kv_prep_k8(
        qkv: RowMajor[f32, 16, "qkv_cols"],
        q_scale: Tile[f32, "hq"](rows=8),
        r_scale: Row[f32, "hq"],
        rel: Tile[bf16, 16, 17, 4],
        kv_ring: Tile[f32, 48, 2, "hkv", 4](rows=8),
        kv_stage: Mut[Tile[f32, 48, 2, "hkv", 11](rows=8)],
        kv_w: Tile[f32, 2, "hkv", 4](rows=8),
        tau: Row[f32, "ctx"],
        cache: Mut[Tile[bf16, "hkv", "blocks", 2, 8]],
        q_out: Mut[Tile[bf16, "hq", 8]],
        sink_out: Mut[Tile[f32, "hq"]],
        bias_out: Mut[Tile[f32, "hq", 68]],
        base: int,
        stage_idx: int,
        *,
        full,
        k_t8,
        r_row,
        sink_row,
        dyn_row,
    ):
        """Causal K=8 KV sconv (staging 11-entry history without mutating kv_ring) + Q/sink/rel-bias prep."""
        hkv = cache.tiles[0]
        hq = q_scale.tiles[0]
        max_pos = tau.tiles[0] * 16 - 1
        b0 = base.clamp(0, max_pos)
        st = stage_idx.clamp(0, 47)
        last_blk = minimum(b0 + 7, max_pos) // 16
        qkv_f8 = qkv.as_faces(rows=8)
        qkv_r = qkv.as_rows()

        def _run_kv(j):
            i, kv = j // hkv, j % hkv
            seq = l1.alloc(Tile[f32, 11](rows=8))
            old = noc.read(kv_ring[st, i, kv])
            w = noc.read(kv_w[i, kv])
            pack(unpack.dst(old[(b0 + 1) & 3]), to=seq[0])
            pack(unpack.dst(old[(b0 + 2) & 3]), to=seq[1])
            pack(unpack.dst(old[(b0 + 3) & 3]), to=seq[2])
            for t in loop(8):
                noc.read(qkv_f8[t, k_t8 + j], to=seq[3 + t])
            noc.write(seq, to=kv_stage[st, i, kv])
            for t in loop(8):
                p = minimum(b0 + t, max_pos)
                dyn = None
                if full:
                    coeff = noc.read(qkv_r[t, dyn_row + 2 * i + kv // 4])
                    dyn = [coeff.elem[kv % 4 * 4 + k] for k in range(4)]

                def tap(k):
                    a = unpack.dst(w[k])
                    return a if dyn is None else a + dyn[k]

                v = dst.alloc(seq[0].spec, unpack.dst(seq[3 + t]) * (tap(0) + 1.0))
                for k in (1, 2, 3):
                    v += unpack.dst(seq[3 + t - k]) * tap(k)
                v = v * (1.0 / 3.0 if full else 1.0 / math.sqrt(5.0))
                ss = sfpu.sum(v * v, over=all)
                norm = minimum(rsqrt(ss + 1e-12) * math.sqrt(512.0), 1.0)
                v = v * where(i == 0, norm, rsqrt(ss / 128.0 + 1e-6))
                noc.write(pack(v, dtype=bf16).as_rows(), to=cache[kv, (p // 16) % cache.tiles[1], i].row[p % 16])

        def _run_qr(h, t):
            p = minimum(b0 + t, max_pos)
            scale = [noc.read(tau[p // 16]).elem[p % 16]] if full else []
            q = clip(unpack.dst(noc.read(qkv_f8[t, h])) * unpack.dst(noc.read(q_scale[h])), math.sqrt(512.0), *scale)
            qb = pack(q, dtype=bf16).as_rows()
            for d in loop(8):
                noc.write(qb[d], to=q_out[h, d].row[t])
            sink = noc.read(qkv_r[t, sink_row + h // 16])
            noc.write(pack(dst.alloc(SCALAR, sink.elem[h % 16])), to=sink_out[h].row[t])

            r = unpack.dst(noc.read(qkv_r[t, r_row + h])) * unpack.dst(noc.read(r_scale[h]))
            rb = pack(clip(r, 8.0, *scale), dtype=bf16)
            b_reg = unpack.b(rb)
            delta_t = last_blk - (p // 16)
            n_rel = minimum(last_blk // 4 + 1, 17)
            for bi in loop(n_rel):
                bias = dst.alloc(Row[f32, 4])
                fpu.mvmul(bias, b_reg, unpack.a(noc.read(rel[p % 16, bi], stages=4)), fidelity=2)
                b_f32 = pack(bias)
                for k in range(4):
                    slot = (bi * 4 + k + delta_t).clamp(0, 67)
                    noc.write(b_f32[k], to=bias_out[h, slot].row[t])

        # Run KV and QR in parallel on disjoint cores when they fit within 138 cores (TP=2: 8 + 96 = 104 <= 138)
        n_kv = 2 * hkv
        n_qr = hq * 8
        if n_kv + n_qr <= CORES:
            with on(core.id < n_kv):
                _run_kv(core.id.clamp(0, n_kv - 1))
            with on((core.id >= n_kv) & (core.id < n_kv + n_qr)):
                idx = (core.id - n_kv).clamp(0, n_qr - 1)
                _run_qr(idx // 8, idx % 8)
        else:
            for j in shard(n_kv):
                _run_kv(j)
            for h, t in shard(hq, 8):
                _run_qr(h, t)


    @kernel(cores=CORES)
    def attn_verify_k8(
        q_in: Tile[bf16, "hq", 8],
        sink_in: Tile[f32, "hq"],
        bias_in: Tile[f32, "hq", 68],
        qkv: RowMajor[f32, 16, "qkv_cols"],
        cache: Tile[bf16, "hkv", "blocks", 2, 8],
        out: Mut[RowMajor[bf16, 16, "attn_cols"]],
        base: int,
        *,
        global_attn,
        splits=8,
        extent=1024,
    ):
        """Split-KV causal Flash Attention for an 8-token verify block at arbitrary unaligned `base`."""
        hq = q_in.tiles[0]
        max_blk = cache.tiles[1]
        workers = core.map(split=splits, head=hq)
        row, col = tile_idx()
        b0 = base.clamp(0, max_blk * 16 - 8)
        last_blk = (b0 + 7) // 16
        base_minus_last16 = b0 - 16 * last_blk
        n_s = (last_blk + 1) if global_attn else minimum(last_blk + 1, extent // 16 + 2)

        partial = l1.alloc(Tile[f32, 10])
        gathered = l1.alloc(Tile[f32, splits, 10])

        with on(workers.active):
            sp, h = workers.split, workers.head
            q_l1 = noc.read(q_in[h])
            m = unpack.dst(noc.read(sink_in[h]))
            l = dst.alloc(Tile[f32], 1.0 / splits)
            o = dst.alloc(Tile[f32, 8])

            for s in loop(sp, n_s, splits):
                pair = noc.read(cache[h // 3, (last_blk - s) % max_blk], stages=4)
                bias = noc.read(bias_in[h, minimum(s, 66)], stages=4)

                dot = dst.alloc(Tile[f32])
                for k in loop(8):
                    fpu.mvmul(dot, unpack.b(q_l1[k]), unpack.a(pair[0, k], T=True), fidelity=2)

                dist = base_minus_last16 + 16 * s + row - col
                valid = (dist >= 0) if global_attn else ((dist >= 0) & (dist < extent))
                scores = where(valid, dot * (128.0 ** -0.5) + unpack.dst(bias), -1e30)
                peak = maximum(m, sfpu.max(scores, over=cols))
                alpha = exp(m - peak)
                prob = exp(scores - peak)
                l.set(l * alpha + sfpu.sum(prob, over=cols))
                m.set(peak)
                o *= alpha

                pb = unpack.b(pack(prob, dtype=bf16))
                for j in (0, 4):
                    fpu.mvmul(o[j : j + 4], pb, unpack.a(pair[1, j : j + 4]), fidelity=2)

            pack(m, to=partial[0])
            pack(l, to=partial[1])
            pack(o, to=partial[2:10])

        noc.gather(partial, to=gathered[workers.split], root=workers.at(split=0), where=workers.active)

        with on(workers.active & (workers.split == 0)):
            h = workers.head
            ms = dst.alloc(Tile[f32], -1e30)
            for i in range(splits):
                ms.set(maximum(ms, unpack.dst(gathered[i, 0])))
            lt = dst.alloc(Tile[f32])
            o_f = dst.alloc(Tile[f32, 8])
            for i in loop(splits):
                fac = exp(unpack.dst(gathered[i, 0]) - ms)
                lt += unpack.dst(gathered[i, 1]) * fac
                o_f += unpack.dst(gathered[i, 2:10]) * fac
            inv_l1 = pack(1.0 / lt)
            o_l1 = pack(o_f)
            gate_rm = noc.read(qkv[:, (hq + h) * 128 : (hq + h + 1) * 128]).chunk(16, axis=-1)
            out_blk = out[:, h * 128 : (h + 1) * 128].chunk(64, axis=-1)
            for half in range(2):
                d0 = half * 4
                g_t = dst.alloc(Tile[f32, 4])
                for k in range(4):
                    g_t[k].set(unpack.dst(gate_rm[:, d0 + k]))
                v = unpack.dst(o_l1[d0 : d0 + 4]) * unpack.dst(inv_l1) * sigmoid(g_t)
                noc.write(pack(v, dtype=bf16, layout=ROW_MAJOR), to=out_blk[:, half])


    @kernel(cores=16)
    def residual_k8(
        raw: RowMajor[f32, 20, WIDTH],
        ring: Tile[f32, 48, 16, 4, 9](rows=1),
        stage: Mut[Tile[f32, 48, 16, 11, 9](rows=1)],
        taps: Row[f32, 16, 4, 9],
        streams: Mut[Row[f32, 9, 16, 16, 9]],
        base: int,
        stage_idx: int,
        row: int,
        *,
        boundary,
        tp=1,
    ):
        """16-core fused 2x400G Ethernet AllReduce + causal 8-token 4-tap sconv residual (pipelined streams)."""
        c = core.id
        st = stage_idx.clamp(0, 47)
        b0 = base.clamp(0, (1 << 24) - 1)
        r_clamp = row.clamp(0, 8)
        local = noc.read(raw[4:12, c * 144 : (c + 1) * 144])
        if tp > 1:
            peer = l1.alloc(RowMajor[f32, 8, 144])
            noc.send(local, to=peer, peer=core.remote())
        ring_l1 = noc.read(ring[st, c])
        w_l1 = noc.read(taps[c])
        seq = l1.alloc(Row[f32, 11, 9])
        pack(unpack.dst(ring_l1[(b0 + 1) & 3]), to=seq[0])
        pack(unpack.dst(ring_l1[(b0 + 2) & 3]), to=seq[1])
        pack(unpack.dst(ring_l1[(b0 + 3) & 3]), to=seq[2])
        for t in loop(8):
            x = unpack.dst(local[t].as_rows())
            if tp > 1:
                x = x + unpack.dst(peer[t].as_rows())
            pack(x, to=seq[3 + t])
        noc.write(seq, to=stage[st, c])

        for t in loop(8):
            y = dst.alloc(Row[f32, 9], unpack.dst(seq[3 + t]) * (unpack.dst(w_l1[0]) + 1.0))
            for k in (1, 2, 3):
                y += unpack.dst(seq[3 + t - k]) * unpack.dst(w_l1[k])
            y = y * (1.0 / math.sqrt(5.0))
            if not boundary:
                y = y + unpack.dst(noc.read(streams[r_clamp, t, c], stages=2))
            noc.write(pack(y, stages=2), to=streams[r_clamp, t, c])


    @kernel(cores=CORES)
    def commit_rings_k8(
        kv_stage: Tile[f32, 48, 2, "hkv", 11](rows=8),
        kv_ring: Mut[Tile[f32, 48, 2, "hkv", 4](rows=8)],
        attn_stage: Row[f32, 48, 16, 11, 9],
        attn_ring: Mut[Row[f32, 48, 16, 4, 9]],
        mlp_stage: Row[f32, 48, 16, 11, 9],
        mlp_ring: Mut[Row[f32, 48, 16, 4, 9]],
        base: int,
        commit_len: int,
    ):
        """Commit the exact last 4 sconv entries ending at `base + commit_len - 1` across all 48 stages."""
        hkv = kv_ring.tiles[2]
        cl = commit_len.clamp(1, 8)
        new_base = base.clamp(0, (1 << 24) - 1) + cl
        for st, j in shard(48, 2 * hkv):
            i, kv = j // hkv, j % hkv
            for m in loop(4):
                src_i = cl - 1 + m
                dst_slot = (new_base + m) & 3
                noc.write(noc.read(kv_stage[st, i, kv, src_i]), to=kv_ring[st, i, kv, dst_slot])
        for st, c in shard(48, 16):
            for m in loop(4):
                src_i = cl - 1 + m
                dst_slot = (new_base + m) & 3
                noc.write(noc.read(attn_stage[st, c, src_i]), to=attn_ring[st, c, dst_slot])
                noc.write(noc.read(mlp_stage[st, c, src_i]), to=mlp_ring[st, c, dst_slot])


    @kernel(cores=CORES)
    def moe_route_k8(
        x: RowMajor[bf16, 3, 16, WIDTH],
        W: Spec,
        bias: L1[Tile[f32, 1](rows=8)],
        triangle: Tile[bf16, 1],
        uniq_exp: Mut[Row[i32, 65]],
        uniq_wts: Mut[Row[f32, 65]],
        tok_u: Mut[Row[i32, 8]],
        n_uniq_l1: Mut[L1[Row[i32, 8]]],
        live: int,
        *,
        scale,
        in_l1=True,
    ):
        """Fused K=8 L1 router + 8-core parallel topk8 + pipelined compact unique-expert table."""
        workers = core.map(k=16, output=8)
        kp, out_i = workers.k, workers.output
        lv = live.clamp(1, 8)

        # 1. 128-core L1-resident router projection
        x_all = noc.read(x[0], multicast=all_cores()).chunk(16, axis=-1)
        part = l1.alloc(Tile[f32])
        with on(workers.active):
            xk = x_all[:, kp * 9 : (kp + 1) * 9]
            wt = W if in_l1 else noc.read(W[out_i, kp])
            acc = dst.alloc(Tile[f32])
            for k in loop(9):
                fpu.mvmul(acc, unpack.b(xk[:, k]), unpack.a(wt[k]), fidelity=2)
            pack(acc, to=part)
        parts = l1.alloc(Tile[f32, 16])
        noc.gather(part, to=parts[kp], root=workers.at(k=0), where=workers.active)

        out_rm = l1.alloc(RowMajor[f32, 16, 16])
        with on(workers.active & (kp == 0)):
            tot = unpack.dst(parts[0])
            for k in loop(1, 16):
                tot += unpack.dst(parts[k])
            pack(tot, to=out_rm)

        all_lgt = l1.alloc(RowMajor[f32, 8, 8, 16])
        noc.gather(out_rm[:8], to=all_lgt[out_i], root=coord(0, 0), where=workers.active & (kp == 0))
        row8 = rect(0, 0, 8, 1, root=coord(0, 0), noc=1)

        # 2. 8-core parallel topk8 (1 core per token t in 0..7)
        is_row8 = (core.y == 0) & (core.x < 8)
        w_t_l1 = l1.alloc(Row[f32, 8])
        m_t_l1 = l1.alloc(Row[f32, 8])
        ids_t = l1.alloc(Row[i32])
        wts_t = l1.alloc(SCALAR)
        with on(is_row8):
            noc.broadcast(all_lgt, group=row8)
            t = core.x
            lgt_t = l1.alloc(Row[f32, 8])
            for g in loop(8):
                pack(unpack.dst(all_lgt[g, t].as_rows()), to=lgt_t[g])
            acc8 = unpack.dst(lgt_t.as_faces(rows=8))
            key = topk8(acc8, bias, ids_t, wts_t, scale)
            sc_l1 = pack(sigmoid(unpack.dst(lgt_t.as_faces(rows=8))))
            w8 = dst.alloc(SCALAR)
            for k in loop(8):
                w8.set_lane(k, sc_l1.elem[scalar(ids_t.elem[k], clamp=(0, 127))])
            denom = sfpu.sum(w8, over=cols) + 1e-20
            chosen = where((key < -1e20) & (t < lv), 1.0, 0.0)
            w_norm = (unpack.dst(sc_l1) * chosen) / denom * scale
            pack(w_norm, to=w_t_l1.as_faces(rows=8))
            pack(chosen, to=m_t_l1.as_faces(rows=8))

        # 3. Gather per-token dense weights & masks to core 0, compute 128-expert prefix sum
        w_all = l1.alloc(Row[f32, 8, 8])
        m_all = l1.alloc(Row[f32, 8, 8])
        noc.gather(w_t_l1, to=w_all[core.x.clamp(0, 7)], root=coord(0, 0), where=is_row8)
        noc.gather(m_t_l1, to=m_all[core.x.clamp(0, 7)], root=coord(0, 0), where=is_row8)

        mask_i = l1.alloc(Row[i32, 8])
        rank_i = l1.alloc(Row[i32, 8])
        with on(core.id == 0):
            tri = noc.read(triangle)
            m_sum = unpack.dst(m_all[0].as_faces(rows=8))
            for t in loop(1, 8):
                m_sum += unpack.dst(m_all[t].as_faces(rows=8))
            any_f = where(m_sum > 0.5, 1.0, 0.0)
            any_l1 = pack(any_f)
            pack(any_f.cast(i32), to=mask_i.as_faces(rows=8))
            any_rows = any_l1.as_rows()
            prefix = dst.alloc(SCALAR)
            for g in loop(8):
                row_f = unpack.dst(any_rows[g])
                partial = dst.alloc(SCALAR)
                fpu.mvmul(partial, unpack.b(pack(row_f, dtype=bf16)), unpack.a(tri, T=True))
                pack((prefix + partial).cast(i32), to=rank_i[g])
                prefix += sfpu.sum(row_f, over=all)
            pack(dst.alloc(Row[i32], scalar(rank_i[7].elem[15], clamp=(0, 64))), to=n_uniq_l1[0])
        noc.broadcast(n_uniq_l1, group=all_cores())

        # 4. Broadcast compact rank/mask + w_all to ALL 128 cores: 1 core per expert e=0..127 (zero loop!)
        noc.broadcast(mask_i, group=all_cores())
        noc.broadcast(rank_i, group=all_cores())
        noc.broadcast(w_all, group=all_cores())
        with on(core.id < 128):
            e_id = core.id.clamp(0, 127)
            g, k = e_id >> 4, e_id & 15
            is_act = scalar(mask_i[g].elem[k], clamp=(0, 1)) > 0
            u = where(is_act, scalar(rank_i[g].elem[k], clamp=(1, 64)) - 1, 64)
            noc.write(pack(dst.alloc(Row[i32], e_id)), to=uniq_exp[u])
            wt_row = dst.alloc(SCALAR)
            for t in range(8):
                wt_row.set_lane(t, w_all[t, g].elem[k])
            noc.write(pack(wt_row), to=uniq_wts[u])
        with on(is_row8):
            t_i = core.x
            u_vec = dst.alloc(Row[i32])
            for k in loop(8):
                e = scalar(ids_t.elem[k], clamp=(0, 127))
                u_vec.set_lane(k, (scalar(rank_i[e >> 4].elem[e & 15], clamp=(1, 64)) - 1).clamp(0, 63))
            noc.write(pack(u_vec), to=tok_u[t_i])


    @kernel(cores=CORES)
    def moe_up_k8(
        x: RowMajor[bf16, 3, 16, WIDTH],
        W: Tile[bfp4 | bfp8, 128, 2, "n_blk", 144, 4],
        n_uniq_l1: L1[Row[i32, 8]],
        uniq_exp: Row[i32, 65],
        uniq_wts: Row[f32, 65],
        act: Mut[Tile[bf16, 64, "n_blk", 4]],
    ):
        """138-core row-weighted K=8 MoE gate+up: multicasts x once to L1, zero grouped DRAM, all 138 cores active."""
        n_blk = W.tiles[2]
        fid = 1 if W.dtype is bfp4 else 2
        w_span = 12 if W.dtype is bfp4 else 8
        w_stages = 3 if W.dtype is bfp4 else 2

        # Multicast x[0] (72 KiB) once and tileize once into L1 (36 groups of 4 tiles = 144 tiles)
        x_c4 = x[0].chunk(64, axis=-1)
        x_t = l1.alloc(Tile[bf16, 36, 4])
        x_tv = x_t.axes(144)
        for sp4 in blocks(36, 9):
            x_rm = noc.read(x_c4[:, sp4], multicast=all_cores())
            for k4 in loop(9):
                pack(unpack.dst(x_rm[:, k4]), to=x_t[sp4.start + k4])

        ue_l1 = noc.read(uniq_exp, multicast=all_cores())
        uw_l1 = noc.read(uniq_wts, multicast=all_cores())
        n_u = scalar(n_uniq_l1[0].elem[0], clamp=(0, 64))

        g_tmp = l1.alloc(Tile[f32, 4])
        for job in loop(*_moe_row_range(n_u * n_blk)):
            u = (job // n_blk).clamp(0, 63)
            nb = job % n_blk
            expert = scalar(ue_l1[u].elem[0], clamp=(0, 127))
            ag = dst.alloc(Tile[f32, 4])
            for span in blocks(144, w_span):
                wg = noc.read(W[expert, 0, nb, span], stages=w_stages)
                for k in loop(span.length):
                    fpu.mvmul(ag, unpack.b(x_tv[span.start + k]), unpack.a(wg[k], T=True), fidelity=fid)
            pack(ag, to=g_tmp)
            au = dst.alloc(Tile[f32, 4])
            for span in blocks(144, w_span):
                wu = noc.read(W[expert, 1, nb, span], stages=w_stages)
                for k in loop(span.length):
                    fpu.mvmul(au, unpack.b(x_tv[span.start + k]), unpack.a(wu[k], T=True), fidelity=fid)
            wt_row_t = pack(dst.alloc(Tile[f32], unpack.dst(uw_l1[u], bcast=Broadcast.ROW)))
            wt_col = unpack.dst(wt_row_t, T=True)
            g = unpack.dst(g_tmp)
            v = tanh(g / 4.0) * (tanh(au / 25.0) * wt_col) * sigmoid(g) * 100.0
            noc.write(pack(v, dtype=bf16), to=act[u, nb])


    @kernel(cores=CORES)
    def moe_down_k8(
        act: Tile[bf16, 64, "inter_t"],
        W: Tile[bfp4 | bfp8, 128, 36, "inter_t", 4],
        n_uniq_l1: L1[Row[i32, 8]],
        uniq_exp: Row[i32, 65],
        parts: Mut[RowMajor[f32, 64, 8, WIDTH]],
    ):
        """138-core row-weighted K=8 MoE down: nb_grp=12 (~135 jobs = 1 wave) and 8-row coalesced DRAM writes."""
        inter_t = W.tiles[2]
        fid = 1 if W.dtype is bfp4 else 2
        nb_grp = 12 if inter_t <= 36 else 6
        n_grp = 36 // nb_grp
        parts_cg = parts.chunk(nb_grp * 64, axis=-1)

        ue_l1 = noc.read(uniq_exp, multicast=all_cores())
        n_u = scalar(n_uniq_l1[0].elem[0], clamp=(0, 64))

        out_grp = l1.alloc(RowMajor[f32, 16, nb_grp * 64])
        out_grp_c = out_grp.chunk(64, axis=-1)
        for job in loop(*_moe_row_range(n_u * n_grp)):
            u = (job // n_grp).clamp(0, 63)
            grp = job % n_grp
            expert = scalar(ue_l1[u].elem[0], clamp=(0, 127))
            xs = noc.read(act[u])
            for j in loop(nb_grp):
                nb = grp * nb_grp + j
                acc = dst.alloc(Tile[f32, 4], stages=2)
                if inter_t <= 36:
                    w = noc.read(W[expert, nb], stages=3 if W.dtype is bfp4 else 2)
                    for k in loop(inter_t):
                        fpu.mvmul(acc, unpack.b(xs[k]), unpack.a(w[k], T=True), fidelity=fid)
                else:
                    for span in blocks(inter_t, 12):
                        w = noc.read(W[expert, nb, span], stages=2)
                        for k in loop(span.length):
                            fpu.mvmul(acc, unpack.b(xs[span.start + k]), unpack.a(w[k], T=True), fidelity=fid)
                pack(acc, to=out_grp_c[:, j])
            noc.write(out_grp[:8], to=parts_cg[u, :, grp])


    @kernel(cores=8)
    def moe_combine_k8(
        parts: RowMajor[f32, 64, 8, WIDTH],
        tok_u: Row[i32, 8],
        raw: Mut[RowMajor[f32, 20, WIDTH]],
        live: int,
    ):
        """8-core coalesced full-row (9 KiB burst) MoE expert combine for K=8 active tokens."""
        t = core.id
        lv = live.clamp(1, 8)
        src = parts.as_faces()
        target = raw.as_faces()
        slots = noc.read(tok_u[t])
        acc0 = dst.alloc(Tile[f32, 5])
        acc1 = dst.alloc(Tile[f32, 4])
        with on(t < lv):
            for k in loop(8):
                u = scalar(slots.elem[k], clamp=(0, 63))
                row_l1 = noc.read(src[u, t], stages=2)
                acc0 += unpack.dst(row_l1[:5])
                acc1 += unpack.dst(row_l1[5:])
        noc.write(pack(acc0), to=target[t + 4, :5])
        noc.write(pack(acc1), to=target[t + 4, 5:])


    @kernel(cores=8)
    def capture_stream_tap_k8(
        streams: Tile[f32, 9, 16, NT],
        taps: Mut[Tile[bf16, 8, 4, NT]],
        *,
        stream_row: int,
        tap_id: int,
    ):
        """Capture BF16 target feature tap from AttnRes stream `stream_row` for all 8 verify tokens."""
        t = core.id
        v = unpack.dst(noc.read(streams[stream_row, t]))
        noc.write(pack(v, dtype=bf16), to=taps[t, tap_id])


    @kernel(cores=8)
    def capture_final_tap_k8(
        x: RowMajor[bf16, 3, 16, WIDTH],
        taps: Mut[Tile[bf16, 8, 4, NT]],
    ):
        """Capture tap 3 (final RMSNorm(attn_res_mix(streams[:5], output_query))) from x[0, 0:8]."""
        t = core.id
        noc.write(noc.read(x[0, t].as_faces()), to=taps[t, 3])


    class InklingDSparkTarget:
        """Blackhole K=8 causal target verifier reusing Inkling2Mini's loaded weights (TP=1 and TP=2)."""

        def __init__(
            self,
            *,
            tp: int = 2,
            max_ctx: int = 1024,
            offline: bool = False,
            model: Inkling2Mini | None = None,
            bfp8_dense: bool = False,
        ) -> None:
            assert tp in (1, 2), f"tp must be 1 or 2, got {tp}"
            self.tp = tp
            self.max_ctx = max_ctx
            self.offline = offline
            self.bfp8_dense = bfp8_dense
            self.model = (
                model
                if model is not None
                else Inkling2Mini(max_ctx=max_ctx, tp=tp, offline=offline, bfp8_dense=bfp8_dense)
            )
            self.cluster = self.model.cluster
            self.ql = self.model.ql
            self.hq, self.hkv = self.model.hq, self.model.hkv
            self.attn_splits = 8 if tp == 2 else 5
            self.stages = list(self.model.stages())
            assert len(self.stages) == 48

            # Normalize conv taps to (16, 4, 9, 1, 16) layout for 16-core pipelined residual_k8 & fast commit
            for r in self.model.ranks:
                for i in self.model.layer_ids:
                    l = r.layers[i]
                    if not offline:
                        if l.attn_conv.shape != (16, 4, 9, 1, 16):
                            ac = (
                                l.attn_conv.numpy()
                                .transpose(1, 0, 2, 3, 4)
                                .reshape(4, 16, 9, 1, 16)
                                .transpose(1, 0, 2, 3, 4)
                            )
                            l.attn_conv_16 = tt(ac, shape=(16, 4, 9, 1, 16), device=r.dev)
                        else:
                            l.attn_conv_16 = l.attn_conv
                        if l.mlp_conv.shape != (16, 4, 9, 1, 16):
                            mc = (
                                l.mlp_conv.numpy()
                                .transpose(1, 0, 2, 3, 4)
                                .reshape(4, 16, 9, 1, 16)
                                .transpose(1, 0, 2, 3, 4)
                            )
                            l.mlp_conv_16 = tt(mc, shape=(16, 4, 9, 1, 16), device=r.dev)
                        else:
                            l.mlp_conv_16 = l.mlp_conv
                    else:
                        l.attn_conv_16 = Tensor.abstract((16, 4, 9, 1, 16), f32, name=f"r{r.rank}.l{i}.ac16")
                        l.mlp_conv_16 = Tensor.abstract((16, 4, 9, 1, 16), f32, name=f"r{r.rank}.l{i}.mc16")

            qkv_cols = self.ql.buf_blocks * 32
            inter_blk = 18 // tp
            self.t_ranks: list[SimpleNamespace] = []
            for r in self.model.ranks:
                def alloc(shape, dtype=f32, **kwargs):
                    if offline:
                        return Tensor.abstract(shape, dtype, **kwargs)
                    return Tensor.zeros(shape, dtype, device=r.dev, **kwargs)

                def mat(shape, dtype=f32):
                    return alloc(shape, dtype, layout=ROW_MAJOR)

                kv_caches: dict[tuple[int, int], Tensor] = {}
                for p, i in self.stages:
                    ctx = max_ctx if r.layers[i].full else min(max_ctx, self.model.cfg["sliding_window_size"] + 512)
                    kv_caches[i, p] = alloc((self.hkv, -(-ctx // 16), 2, 8, 16, 16), bf16)

                self.t_ranks.append(
                    SimpleNamespace(
                        rank=r.rank,
                        dev=r.dev,
                        r=r,
                        kv_caches=kv_caches,
                        kv_ring=alloc((48, 2, self.hkv, 4, 1, 8, 16), f32),
                        kv_stage=alloc((48, 2, self.hkv, 11, 1, 8, 16), f32),
                        attn_ring=alloc((48, 16, 4, 9, 1, 16), f32),
                        attn_stage=alloc((48, 16, 11, 9, 1, 16), f32),
                        mlp_ring=alloc((48, 16, 4, 9, 1, 16), f32),
                        mlp_stage=alloc((48, 16, 11, 9, 1, 16), f32),
                        tokens=alloc((16, 1, 16), i32),
                        streams=alloc((9, 16, *VECTOR.shape), f32),
                        taps=alloc((8, 4, *VECTOR.shape), bf16),
                        x=mat((3, 16, WIDTH), bf16),
                        qkv=mat((16, qkv_cols), f32),
                        q_k8=alloc((self.hq, 8, 16, 16), bf16),
                        sink_k8=alloc((self.hq, 16, 16), f32),
                        bias_k8=alloc((self.hq, 68, 16, 16), f32),
                        attn=mat((16, self.hq * 128), bf16),
                        raw=mat((20, WIDTH), f32),
                        uniq_exp=alloc((65, 1, 16), i32),
                        uniq_wts=alloc((65, 1, 16), f32),
                        tok_u=alloc((8, 1, 16), i32),
                        n_uniq=alloc((1, 1, 16), i32),
                        act=alloc((64, inter_blk, 4, 16, 16), bf16),
                        parts=mat((64, 8, WIDTH), f32),
                        mixed=mat((3, 2, 16, WIDTH), f32),
                        normed=mat((3, 2, 16, WIDTH), bf16),
                        hidden=alloc((3, 1, 4, 16, 16), bf16),
                        best_v=alloc((CORES, 4, 16, 16), f32),
                        best_i=alloc((CORES, 4, 16, 16), i32),
                        out_i=alloc((1, 16, 16), i32),
                    )
                )

            self._verify_run = None
            self._commit_run = None
            self._reset_run = None
            self.pos = 0
            self._last_verify_base = 0

        def _prepare(self, g: CommandGraph, tr: SimpleNamespace, i: int, p: int, who: str, row: int) -> None:
            r, l = tr.r, tr.r.layers[i]
            attn = who == "akv"
            gamma = l.qkv_norms if attn else l.mlp_norm
            query = getattr(l, "attn_query" if attn else "mlp_query", None)
            if not p:
                g.launch(
                    prepare_rows_k8,
                    tr.streams,
                    gamma,
                    tr.x,
                    *([query] if query is not None else []),
                    n_s=row + 1,
                    rows=3 if attn and l.full else 1,
                )
                return
            n = 3 if attn else 1
            first = 4 * (i - self.model.loop.start) + (0 if attn else 3)
            down = getattr(l, who + "_down").view(n, 8, 3, 12, 4, 16, 16)
            fg = getattr(l, who + "_fg").view(n, 36, 2, 4, 4, 16, 16)
            g.launch(ctrl_inputs_k8, tr.streams, query, r.message_queries, tr.mixed, tr.normed, first, n=n, n_s=row + 1)
            g.launch(ctrl_down_reduce_k8(n), tr.normed, down, tr.hidden, n=n)
            g.launch(ctrl_gate_norm_k8(n), tr.mixed, tr.hidden, fg, gamma, tr.x, n=n)

        def build_verify(self, g: CommandGraph, base: int | Param, live: int | Param) -> None:
            """Build the K=8 causal verify graph (body + 4 feature taps + greedy LM head)."""
            ql = self.ql
            for tr in self.t_ranks:
                g.launch(embed_b16, tr.r.embed, tr.tokens, tr.r.embed_norm, tr.streams)

            row = 0
            for stage_idx, (p, i) in enumerate(self.stages):
                if i == self.model.loop.start:
                    moves = ((2, 5), (3, 6), (7, 0), (8, 1)) if p else ((0, 7), (1, 8))
                    for tr in self.t_ranks:
                        g.launch(copy_rows_b16, tr.streams, moves=moves)
                    row = 1

                boundary = i % self.model.cfg["n_layers_per_attn_res_block"] == 0
                # Attention
                for tr in self.t_ranks:
                    r, l, kv = tr.r, tr.r.layers[i], tr.kv_caches[i, p]
                    self._prepare(g, tr, i, p, "akv", row)
                    n = l.qkv.shape[0]
                    x_map = ql.inputs if l.full else (ql.inputs[:4] if p else ql.inputs[:1])
                    n_src = len({src for _, src in x_map})
                    g.launch(qkv_project_b16, tr.x, l.qkv.view(n, 144, 2, 16, 16), tr.qkv, n=n, x_map=x_map, n_src=n_src)
                    g.launch(
                        kv_prep_k8,
                        tr.qkv,
                        l.q_scale,
                        l.r_scale,
                        l.rel.view(16, 17, 4, 16, 16),
                        tr.kv_ring,
                        tr.kv_stage,
                        l.kv_conv,
                        r.tau,
                        kv,
                        tr.q_k8,
                        tr.sink_k8,
                        tr.bias_k8,
                        base,
                        stage_idx,
                        full=l.full,
                        k_t8=ql.k_t8,
                        r_row=ql.r_row,
                        sink_row=ql.sink_row,
                        dyn_row=ql.dyn_row,
                    )
                    g.launch(
                        attn_verify_k8,
                        tr.q_k8,
                        tr.sink_k8,
                        tr.bias_k8,
                        tr.qkv,
                        kv,
                        tr.attn,
                        base,
                        global_attn=l.full,
                        splits=self.attn_splits,
                    )
                    if l.o_l1:
                        g.launch(attn_out_b16_l1, tr.attn, l.o, tr.raw)
                    elif self.tp == 2:
                        g.launch(attn_out_b16_dram, tr.attn, l.o, tr.raw)
                    else:
                        g.launch(prefill_project, tr.attn.view(1, 16, self.hq * 128), l.o_prompt, tr.raw, n=72, pad=4)
                    g.launch(
                        residual_k8,
                        tr.raw,
                        tr.attn_ring,
                        tr.attn_stage,
                        l.attn_conv_16,
                        tr.streams.view(9, 16, 16, 9, 1, 16),
                        base,
                        stage_idx,
                        row + boundary,
                        boundary=boundary,
                        tp=self.tp,
                    )
                row += boundary

                # MoE MLP (purpose-built K=8 fused pipeline)
                for tr in self.t_ranks:
                    r, l, s = tr.r, tr.r.layers[i], tr.r.s
                    self._prepare(g, tr, i, p, "mlp", row)
                    g.launch(
                        moe_route_k8,
                        tr.x,
                        l.router,
                        l.bias,
                        s.triangle,
                        tr.uniq_exp,
                        tr.uniq_wts,
                        tr.tok_u,
                        s.ends,
                        live,
                        scale=self.model.cfg["route_scale"],
                        in_l1=l.r_l1,
                    )
                    g.launch(moe_up_k8, tr.x, l.w13, s.ends, tr.uniq_exp, tr.uniq_wts, tr.act)
                    g.launch(
                        moe_down_k8,
                        tr.act.view(64, self.model.inter_t, 16, 16),
                        l.w2,
                        s.ends,
                        tr.uniq_exp,
                        tr.parts,
                    )
                    g.launch(moe_combine_k8, tr.parts, tr.tok_u, tr.raw, live)
                    g.launch(
                        residual_k8,
                        tr.raw,
                        tr.mlp_ring,
                        tr.mlp_stage,
                        l.mlp_conv_16,
                        tr.streams.view(9, 16, 16, 9, 1, 16),
                        base,
                        stage_idx,
                        row,
                        boundary=False,
                        tp=self.tp,
                    )

                # Target feature taps at stages 4, 22, 40 (target_layer_ids 5, 23, 41)
                if stage_idx == 4:
                    for tr in self.t_ranks:
                        g.launch(capture_stream_tap_k8, tr.streams, tr.taps, stream_row=1, tap_id=0)
                elif stage_idx == 22:
                    for tr in self.t_ranks:
                        g.launch(capture_stream_tap_k8, tr.streams, tr.taps, stream_row=2, tap_id=1)
                elif stage_idx == 40:
                    for tr in self.t_ranks:
                        g.launch(capture_stream_tap_k8, tr.streams, tr.taps, stream_row=3, tap_id=2)

            # Final norm (also tap 3 = target_layer_id 48) + greedy LM head
            for tr in self.t_ranks:
                r = tr.r
                g.launch(
                    prepare_rows_k8,
                    tr.streams,
                    r.norm.view(1, NT, 1, 16, 16),
                    tr.x,
                    r.output_query.view(1, NT, 1, 16, 16),
                    n_s=5,
                    rows=1,
                )
                g.launch(capture_final_tap_k8, tr.x, tr.taps)
                g.launch(
                    unembed_b16,
                    tr.x,
                    r.unembed.view(self.model.vocab_blk, 144, 4, 16, 16),
                    tr.best_v,
                    tr.best_i,
                    cap=self.model.cfg["final_logit_softcapping"],
                )
                g.launch(next_token_b16, tr.best_v, tr.best_i, tr.out_i, r.vocab_offset, tp=self.tp)

        def build_commit(self, g: CommandGraph, base: int | Param, commit_len: int | Param) -> None:
            for tr in self.t_ranks:
                g.launch(
                    commit_rings_k8,
                    tr.kv_stage,
                    tr.kv_ring,
                    tr.attn_stage,
                    tr.attn_ring,
                    tr.mlp_stage,
                    tr.mlp_ring,
                    base,
                    commit_len,
                )

        def build_reset(self, g: CommandGraph) -> None:
            for tr in self.t_ranks:
                g.launch(zero_buf, tr.kv_ring.view(-1, 16, 16))
                g.launch(zero_buf, tr.attn_ring.view(-1, 16, 16))
                g.launch(zero_buf, tr.mlp_ring.view(-1, 16, 16))
                for kv in tr.kv_caches.values():
                    g.launch(zero_buf, kv.view(-1, 16, 16))

        def _ensure_compiled(self) -> None:
            if self._verify_run is None:
                g = CommandGraph(self.cluster)
                self.build_verify(g, Param("base", "i"), Param("live", "i"))
                self._verify_run = g.compile()
            if self._commit_run is None:
                g = CommandGraph(self.cluster)
                self.build_commit(g, Param("base", "i"), Param("commit_len", "i"))
                self._commit_run = g.compile()
            if self._reset_run is None:
                g = CommandGraph(self.cluster)
                self.build_reset(g)
                self._reset_run = g.compile()

        def _write_tokens(self, tokens: list[int]) -> None:
            arr = np.zeros((16, 1, 16), dtype=np.int32)
            for i, v in enumerate(tokens[:16]):
                arr[i, 0, :] = int(v)
            g = CommandGraph(self.cluster)
            for tr in self.t_ranks:
                g.copy(tr.tokens.mem, memoryview(arr))
            g.compile().run(wait=True)

        def reset(self) -> None:
            self._ensure_compiled()
            self._reset_run.run(wait=True)
            self.pos = 0
            self._last_verify_base = 0

        def verify_block_greedy(
            self, block_tokens: list[int], *, read_taps: bool = True
        ) -> tuple[list[int], torch.Tensor | None]:
            """Run K=8 causal verify on 1..8 tokens at `self.pos`.
            Returns (target_preds[0:live], taps_bf16[0:live, 4, 2304] or None)."""
            self._ensure_compiled()
            live = len(block_tokens)
            assert 1 <= live <= 8
            assert self.pos + live <= self.max_ctx, f"context overflow: {self.pos} + {live} > {self.max_ctx}"
            self._write_tokens(block_tokens)
            self._last_verify_base = self.pos
            self._verify_run.run({"base": self.pos, "live": live}, wait=True)
            preds = [int(x) for x in self.t_ranks[0].out_i.numpy()[0, :live, 0]]
            taps = None
            if read_taps:
                raw = self.t_ranks[0].taps.numpy()
                taps = torch.from_numpy(np.ascontiguousarray(raw[:live])).view(torch.bfloat16).reshape(live, 4, WIDTH)
            return preds, taps

        def commit(self, commit_len: int) -> None:
            """Commit `commit_len` (1..8) verified tokens and roll back sconv rings to `base + commit_len`."""
            self._ensure_compiled()
            assert 1 <= commit_len <= 8
            self._commit_run.run({"base": self._last_verify_base, "commit_len": commit_len}, wait=True)
            self.pos = self._last_verify_base + commit_len

        def prefill_greedy(self, prompt_ids: list[int], *, read_taps: bool = True) -> tuple[int, torch.Tensor | None]:
            """Prefill prompt in chunks of up to 8 tokens, returning (first_pred_token, all_taps[L, 4, 2304])."""
            self.reset()
            taps_chunks: list[torch.Tensor] = []
            last_pred = 0
            for start in range(0, len(prompt_ids), 8):
                chunk = prompt_ids[start : start + 8]
                preds, taps = self.verify_block_greedy(chunk, read_taps=read_taps)
                self.commit(len(chunk))
                last_pred = preds[-1]
                if read_taps and taps is not None:
                    taps_chunks.append(taps)
            all_taps = torch.cat(taps_chunks, dim=0) if (read_taps and taps_chunks) else None
            return last_pred, all_taps


    # =============================================================================
    # Blackhole tinybh DSpark Drafter (3-layer GQA + Bidirectional M=8 + Folded Markov)
    # =============================================================================


    @kernel(cores=CORES)
    def dspark_mix_dflare(
        taps: Tile[bf16, 8, 4, NT],
        alpha: Row[f32, 4],
        norms: Tile[f32, 4, NT],
        ctx0: Mut[RowMajor[bf16, 16, WIDTH]],
        ctx1: Mut[RowMajor[bf16, 16, WIDTH]],
        ctx2: Mut[RowMajor[bf16, 16, WIDTH]],
        f_rnn_out: Mut[Row[bf16, 144]],
        commit_len: int,
    ):
        """DFlare-mix 4 tapped target features + RMSNorm for draft layers 0..2 and Markov f_rnn."""
        for job in shard(24):
            l, t = job // 8, job % 8
            a = noc.read(alpha[l])
            ts = noc.read(taps[t])
            g = noc.read(norms[l])
            acc = dst.alloc(VECTOR)
            for f in range(4):
                acc += unpack.dst(ts[f]) * a.elem[f]
            v = pack(acc * inv_rms(acc) * unpack.dst(g), dtype=bf16)
            with on(l == 0):
                noc.write(v, to=ctx0[t].as_faces())
            with on(l == 1):
                noc.write(v, to=ctx1[t].as_faces())
            with on(l == 2):
                noc.write(v, to=ctx2[t].as_faces())
        with on(core.id == 0):
            t_last = commit_len.clamp(1, 8) - 1
            a = noc.read(alpha[3])
            ts = noc.read(taps[t_last])
            g = noc.read(norms[3])
            acc = dst.alloc(VECTOR)
            for f in range(4):
                acc += unpack.dst(ts[f]) * a.elem[f]
            v = acc * inv_rms(acc) * unpack.dst(g)
            noc.write(pack(v, dtype=bf16), to=f_rnn_out.as_faces())


    @kernel(cores=CORES)
    def dspark_proj_m8(
        x: RowMajor[bf16, 16, "k_cols"],
        W: Tile[bf16 | bfp8, "n_blk", "kt", 2],
        y: Mut[RowMajor[f32, 16, "y_cols"]],
    ):
        """Full 16x16-tile dense projection (M=8 packed in 1 tile) for DSpark kv_ctx/qkv/o/down."""
        n, kt = W.tiles[0], W.tiles[1]
        w_t = W.dtype is bfp8
        out = y.chunk(32, axis=-1)
        # When K <= 4608 (<= 288 tiles, <= 144 KiB), multicast full X once into L1.
        # For larger K (TP=1 down_proj K=9216), stream X in 16-tile slabs from DRAM.
        if kt <= 288:
            x_l1 = noc.read(x, multicast=all_cores()).chunk(16, axis=-1)
            if n == 72:
                base, cnt = partition(72, per_row=(7, 7, 7, 7, 7, 7, 7, 7, 8, 8))
                with on(cnt > 0):
                    job = base.clamp(0, 71)
                    acc = dst.alloc(Tile[f32, 2])
                    for span in blocks(kt, 8):
                        ws = noc.read(W[job, span], stages=4)
                        for k in loop(span.length):
                            fpu.mvmul(acc, unpack.b(x_l1[:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
                    noc.write(pack(acc, layout=ROW_MAJOR), to=out[:, job])
            elif n <= CORES:
                cx, cy = core.x, core.y
                fast_id = where(cy >= 8, (9 - cy) * 13 + cx, 26 + (7 - cy) * 14 + cx)
                with on(fast_id < n):
                    job = fast_id.clamp(0, n - 1)
                    acc = dst.alloc(Tile[f32, 2])
                    for span in blocks(kt, 8):
                        ws = noc.read(W[job, span], stages=4)
                        for k in loop(span.length):
                            fpu.mvmul(acc, unpack.b(x_l1[:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
                    noc.write(pack(acc, layout=ROW_MAJOR), to=out[:, job])
            else:
                for job in shard(n):
                    acc = dst.alloc(Tile[f32, 2])
                    for span in blocks(kt, 8):
                        ws = noc.read(W[job, span], stages=4)
                        for k in loop(span.length):
                            fpu.mvmul(acc, unpack.b(x_l1[:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
                    noc.write(pack(acc, layout=ROW_MAJOR), to=out[:, job])
        else:
            x_c = x.chunk(16, axis=-1)
            for job in shard(n):
                acc = dst.alloc(Tile[f32, 2])
                for span in blocks(kt, 8):
                    xs = noc.read(x_c[:, span], stages=2)
                    ws = noc.read(W[job, span], stages=4)
                    for k in loop(span.length):
                        fpu.mvmul(acc, unpack.b(xs[:, k]), unpack.a(ws[k], T=w_t), fidelity=2)
                noc.write(pack(acc, layout=ROW_MAJOR), to=out[:, job])


    @kernel(cores=CORES)
    def dspark_kv_ctx_store(
        kv_raw: RowMajor[f32, 16, "kv_cols"],
        k_norm_ctx: Row[f32, 8],
        cos_tbl: Row[f32, "max_rope", 4],
        sin_tbl: Row[f32, "max_rope", 4],
        draft_kv: Mut[Tile[bf16, "hkv", "blocks", 2, 8]],
        base: int,
        commit_len: int,
    ):
        """Apply k_norm_ctx + NeoX RoPE to committed context K and store (K, V) into draft KV cache."""
        hkv = draft_kv.tiles[0]
        max_blk = draft_kv.tiles[1]
        max_pos = cos_tbl.tiles[0] - 1
        cl = commit_len.clamp(1, 8)
        b0 = base.clamp(0, max_pos)
        kn_l1 = noc.read(k_norm_ctx, multicast=all_cores())
        for kv, t in shard(hkv, 8):
            with on(t < cl):
                p = minimum(b0 + t, max_pos)
                blk = (p // 16) % max_blk
                k_raw = unpack.dst(noc.read(kv_raw[t, kv * 128 : (kv + 1) * 128]).as_rows())
                inv = rsqrt(sfpu.sum(k_raw * k_raw, over=all) / 128.0 + 1e-6)
                k_n = pack(k_raw * inv * unpack.dst(kn_l1))
                c_l1 = noc.read(cos_tbl[p])
                s_l1 = noc.read(sin_tbl[p])
                k1, k2 = unpack.dst(k_n[:4]), unpack.dst(k_n[4:])
                cv, sv = unpack.dst(c_l1), unpack.dst(s_l1)
                out_k = l1.alloc(Row[bf16, 8])
                pack(k1 * cv - k2 * sv, to=out_k[:4])
                pack(k2 * cv + k1 * sv, to=out_k[4:])
                noc.write(out_k, to=draft_kv[kv, blk, 0].row[p % 16])

                v_raw = unpack.dst(noc.read(kv_raw[t, (hkv + kv) * 128 : (hkv + kv + 1) * 128]).as_rows())
                noc.write(pack(v_raw, dtype=bf16), to=draft_kv[kv, blk, 1].row[p % 16])


    @kernel(cores=8)
    def dspark_embed_block(
        table: Tile[bf16, "vocab", NT],
        embed_norm: VECTOR,
        mask_embed: VECTOR,
        in_norm0: VECTOR,
        res_out: Mut[Tile[f32, 8, NT]],
        h_out: Mut[RowMajor[bf16, 16, WIDTH]],
        anchor: int,
    ):
        """Build 8-token draft block: slot 0 = embed_norm(embed[anchor]), slots 1..7 = mask_embed + layer 0 norm."""
        t = core.id
        row_l1 = l1.alloc(VECTOR)
        with on(t == 0):
            tok = anchor.clamp(0, table.tiles[0] - 1)
            v = unpack.dst(noc.read(table[tok]))
            gl = unpack.dst(noc.read(embed_norm))
            pack(v * inv_rms(v) * gl, to=row_l1)
        with on(t > 0):
            noc.read(mask_embed, to=row_l1)
        noc.write(row_l1, to=res_out[t])
        x = unpack.dst(row_l1)
        gn0 = unpack.dst(noc.read(in_norm0))
        noc.write(pack(x * inv_rms(x) * gn0, dtype=bf16), to=h_out[t].as_faces())


    @kernel(cores=CORES)
    def dspark_qkv_rope(
        qkv_raw: RowMajor[f32, 16, "qkv_cols"],
        q_norm: Row[f32, 8],
        k_norm: Row[f32, 8],
        cos_tbl: Row[f32, "max_rope", 4],
        sin_tbl: Row[f32, "max_rope", 4],
        q_blk: Mut[Tile[bf16, "hq", 8]],
        k_blk: Mut[Tile[bf16, "hkv", 8]],
        v_blk: Mut[Tile[bf16, "hkv", 8]],
        ctx_len: int,
    ):
        """Per-head RMSNorm + NeoX RoPE for the 8-token draft block Q/K and BF16 pack for V."""
        hq, hkv = q_blk.tiles[0], k_blk.tiles[0]
        max_pos = cos_tbl.tiles[0] - 1
        l0 = ctx_len.clamp(0, max_pos)
        qn_l1 = noc.read(q_norm, multicast=all_cores())
        kn_l1 = noc.read(k_norm, multicast=all_cores())

        for h, t in shard(hq, 8):
            p = minimum(l0 + t, max_pos)
            q_raw = unpack.dst(noc.read(qkv_raw[t, h * 128 : (h + 1) * 128]).as_rows())
            inv = rsqrt(sfpu.sum(q_raw * q_raw, over=all) / 128.0 + 1e-6)
            q_n = pack(q_raw * inv * unpack.dst(qn_l1))
            c_l1 = noc.read(cos_tbl[p])
            s_l1 = noc.read(sin_tbl[p])
            q1, q2 = unpack.dst(q_n[:4]), unpack.dst(q_n[4:])
            cv, sv = unpack.dst(c_l1), unpack.dst(s_l1)
            out_q = l1.alloc(Row[bf16, 8])
            pack(q1 * cv - q2 * sv, to=out_q[:4])
            pack(q2 * cv + q1 * sv, to=out_q[4:])
            noc.write(out_q, to=q_blk[h].row[t])

        for kv, t in shard(hkv, 8):
            p = minimum(l0 + t, max_pos)
            k_off = (hq + kv) * 128
            v_off = (hq + hkv + kv) * 128
            k_raw = unpack.dst(noc.read(qkv_raw[t, k_off : k_off + 128]).as_rows())
            inv = rsqrt(sfpu.sum(k_raw * k_raw, over=all) / 128.0 + 1e-6)
            k_n = pack(k_raw * inv * unpack.dst(kn_l1))
            c_l1 = noc.read(cos_tbl[p])
            s_l1 = noc.read(sin_tbl[p])
            k1, k2 = unpack.dst(k_n[:4]), unpack.dst(k_n[4:])
            cv, sv = unpack.dst(c_l1), unpack.dst(s_l1)
            out_k = l1.alloc(Row[bf16, 8])
            pack(k1 * cv - k2 * sv, to=out_k[:4])
            pack(k2 * cv + k1 * sv, to=out_k[4:])
            noc.write(out_k, to=k_blk[kv].row[t])

            v_raw = unpack.dst(noc.read(qkv_raw[t, v_off : v_off + 128]).as_rows())
            noc.write(pack(v_raw, dtype=bf16), to=v_blk[kv].row[t])


    @kernel(cores=CORES)
    def dspark_bidir_attn(
        q_blk: Tile[bf16, "hq", 8],
        k_blk: Tile[bf16, "hkv", 8],
        v_blk: Tile[bf16, "hkv", 8],
        draft_kv: Tile[bf16, "hkv", "blocks", 2, 8],
        out: Mut[RowMajor[bf16, 16, "attn_cols"]],
        ctx_len: int,
        *,
        is_local,
        splits=8,
        window=1024,
    ):
        """Bidirectional M=8 GQA Flash Attention over [prefix ctx window, 8-token draft block]."""
        hq = q_blk.tiles[0]
        max_blk = draft_kv.tiles[1]
        workers = core.map(split=splits, head=hq)
        row, col = tile_idx()
        L = ctx_len.clamp(0, max_blk * 16 - 8)
        ctx_start = maximum(L - window + 1, 0) if is_local else (L * 0)
        first_blk = ctx_start // 16
        n_ctx_blk = where(L > ctx_start, (L - 1) // 16 - first_blk + 1, 0)

        partial = l1.alloc(Tile[f32, 10])
        gathered = l1.alloc(Tile[f32, splits, 10])

        with on(workers.active):
            sp, h = workers.split, workers.head
            q_l1 = noc.read(q_blk[h])
            m = dst.alloc(Tile[f32], -1e30)
            l = dst.alloc(Tile[f32], 0.0)
            o = dst.alloc(Tile[f32, 8], 0.0)

            for bi in loop(sp, n_ctx_blk, splits):
                blk = first_blk + bi
                pair = noc.read(draft_kv[h // 3, blk % max_blk], stages=4)
                dot = dst.alloc(Tile[f32])
                for k in loop(8):
                    fpu.mvmul(dot, unpack.b(q_l1[k]), unpack.a(pair[0, k], T=True), fidelity=2)
                kpos = blk * 16 + col
                valid = ((L + row - kpos) < window) & (kpos < L) if is_local else (kpos < L)
                scores = where(valid, dot * (128.0 ** -0.5), -1e30)
                peak = maximum(m, sfpu.max(scores, over=cols))
                alpha = exp(m - peak)
                prob = exp(scores - peak)
                l.set(l * alpha + sfpu.sum(prob, over=cols))
                m.set(peak)
                o *= alpha
                pb = unpack.b(pack(prob, dtype=bf16))
                for j in (0, 4):
                    fpu.mvmul(o[j : j + 4], pb, unpack.a(pair[1, j : j + 4]), fidelity=2)

            with on(sp == 0):
                kb = noc.read(k_blk[h // 3])
                vb = noc.read(v_blk[h // 3])
                dot = dst.alloc(Tile[f32])
                for k in loop(8):
                    fpu.mvmul(dot, unpack.b(q_l1[k]), unpack.a(kb[k], T=True), fidelity=2)
                scores = where(col < 8, dot * (128.0 ** -0.5), -1e30)
                peak = maximum(m, sfpu.max(scores, over=cols))
                alpha = exp(m - peak)
                prob = exp(scores - peak)
                l.set(l * alpha + sfpu.sum(prob, over=cols))
                m.set(peak)
                o *= alpha
                pb = unpack.b(pack(prob, dtype=bf16))
                for j in (0, 4):
                    fpu.mvmul(o[j : j + 4], pb, unpack.a(vb[j : j + 4]), fidelity=2)

            pack(m, to=partial[0])
            pack(l, to=partial[1])
            pack(o, to=partial[2:10])

        noc.gather(partial, to=gathered[workers.split], root=workers.at(split=0), where=workers.active)

        with on(workers.active & (workers.split == 0)):
            h = workers.head
            ms = dst.alloc(Tile[f32], -1e30)
            for i in range(splits):
                ms.set(maximum(ms, unpack.dst(gathered[i, 0])))
            lt = dst.alloc(Tile[f32])
            o_f = dst.alloc(Tile[f32, 8])
            for i in loop(splits):
                fac = exp(unpack.dst(gathered[i, 0]) - ms)
                lt += unpack.dst(gathered[i, 1]) * fac
                o_f += unpack.dst(gathered[i, 2:10]) * fac
            inv_l1 = pack(1.0 / lt)
            o_l1 = pack(o_f)
            out_blk = out[:, h * 128 : (h + 1) * 128].chunk(64, axis=-1)
            for half in range(2):
                d0 = half * 4
                v = unpack.dst(o_l1[d0 : d0 + 4]) * unpack.dst(inv_l1)
                noc.write(pack(v, dtype=bf16, layout=ROW_MAJOR), to=out_blk[:, half])


    @kernel(cores=16)
    def dspark_ar_res_norm(
        raw: RowMajor[f32, 16, WIDTH],
        res: Mut[Row[f32, 8, 16, 9]],
        gamma: Row[f32, 16, 9],
        h_out: Mut[RowMajor[bf16, 16, WIDTH]],
        *,
        tp=1,
        drop_anchor=False,
    ):
        """16-core fused Ethernet AllReduce + residual add + RMSNorm (with optional anchor drop for final norm)."""
        c = core.id
        local = noc.read(raw[:8, c * 144 : (c + 1) * 144])
        if tp > 1:
            peer = l1.alloc(RowMajor[f32, 8, 144])
            noc.send(local, to=peer, peer=core.remote())
        g_l1 = noc.read(gamma[c])
        res_l1 = l1.alloc(Row[f32, 8, 9])
        for t in loop(8):
            noc.read(res[t, c], to=res_l1[t])

        ss_vec = dst.alloc(SCALAR)
        for t in loop(8):
            x = unpack.dst(res_l1[t]) + unpack.dst(local[t].as_rows())
            if tp > 1:
                x = x + unpack.dst(peer[t].as_rows())
            pack(x, to=res_l1[t])
            ss_vec.set_lane(t, sfpu.sum(x * x, over=all))
        for t in loop(8):
            noc.write(res_l1[t], to=res[t, c])

        ss_all = l1.alloc(Row[f32, 16])
        noc.gather(pack(ss_vec), to=ss_all[c], root=coord(0, 0))
        inv_l1 = l1.alloc(SCALAR)
        with on(c == 0):
            tot = dst.alloc(SCALAR)
            for i in loop(16):
                tot += unpack.dst(ss_all[i])
            pack(rsqrt(tot / WIDTH + 1e-6), to=inv_l1)
        noc.broadcast(inv_l1, group=all_cores())

        g_dst = unpack.dst(g_l1)
        if drop_anchor:
            for t in loop(7):
                y = unpack.dst(res_l1[t + 1]) * inv_l1.elem[t + 1] * g_dst
                noc.write(pack(y, dtype=bf16), to=h_out[t, c * 144 : (c + 1) * 144].as_rows())
        else:
            for t in loop(8):
                y = unpack.dst(res_l1[t]) * inv_l1.elem[t] * g_dst
                noc.write(pack(y, dtype=bf16), to=h_out[t, c * 144 : (c + 1) * 144].as_rows())


    @kernel(cores=CORES)
    def dspark_swiglu_gate_up(
        x: RowMajor[bf16, 16, WIDTH],
        W_gu: Tile[bf16 | bfp8, "n_blk", 2, 144, 2],
        act: Mut[Tile[bf16, "n_blk", 2]],
    ):
        """Fused SwiGLU gate + up projection (M=8 packed in 16x16 tile), outputting native tiled BF16."""
        n_blk = W_gu.tiles[0]
        w_t = W_gu.dtype is bfp8
        x_l1 = noc.read(x, multicast=all_cores()).chunk(16, axis=-1)
        g_tmp = l1.alloc(Tile[f32, 2])
        for job in shard(n_blk):
            ag = dst.alloc(Tile[f32, 2])
            for span in blocks(144, 8):
                wg = noc.read(W_gu[job, 0, span], stages=4)
                for k in loop(span.length):
                    fpu.mvmul(ag, unpack.b(x_l1[:, span.start + k]), unpack.a(wg[k], T=w_t), fidelity=2)
            pack(ag, to=g_tmp)
            au = dst.alloc(Tile[f32, 2])
            for span in blocks(144, 8):
                wu = noc.read(W_gu[job, 1, span], stages=4)
                for k in loop(span.length):
                    fpu.mvmul(au, unpack.b(x_l1[:, span.start + k]), unpack.a(wu[k], T=w_t), fidelity=2)
            g = unpack.dst(g_tmp)
            v = (g * sigmoid(g)) * au
            noc.write(pack(v, dtype=bf16), to=act[job])


    @kernel(cores=CORES)
    def dspark_down_m8(
        act: Tile[bf16, "kt"],
        W: Tile[bf16 | bfp8, 72, "kt", 2],
        y: Mut[RowMajor[f32, 16, WIDTH]],
    ):
        """M=8 SwiGLU down projection from native tiled activations (avoids RowMajor pitch limit, zero tileize)."""
        kt = W.tiles[1]
        w_t = W.dtype is bfp8
        out = y.chunk(32, axis=-1)
        base, cnt = partition(72, per_row=(7, 7, 7, 7, 7, 7, 7, 7, 8, 8))
        if kt <= 288:
            x_l1 = noc.read(act, multicast=all_cores())
            with on(cnt > 0):
                job = base.clamp(0, 71)
                acc = dst.alloc(Tile[f32, 2])
                for span in blocks(kt, 8):
                    ws = noc.read(W[job, span], stages=4)
                    for k in loop(span.length):
                        fpu.mvmul(acc, unpack.b(x_l1[span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
                noc.write(pack(acc, layout=ROW_MAJOR), to=out[:, job])
        else:
            with on(cnt > 0):
                job = base.clamp(0, 71)
                acc = dst.alloc(Tile[f32, 2])
                for span in blocks(kt, 8):
                    xs = noc.read(act[span], stages=2)
                    ws = noc.read(W[job, span], stages=4)
                    for k in loop(span.length):
                        fpu.mvmul(acc, unpack.b(xs[k]), unpack.a(ws[k], T=w_t), fidelity=2)
                noc.write(pack(acc, layout=ROW_MAJOR), to=out[:, job])


    @kernel(cores=CORES)
    def dspark_base_logits(
        draft_hidden: RowMajor[bf16, 16, WIDTH],
        W: Tile[bf16 | bfp8, "blocks", 144, 4],
        out: Mut[Row[f32, 7, "blocks", 4]],
    ):
        """M=7 base logits projection reusing target sharded `unembed` weight once across all 7 slots."""
        cx, cy, (base, more) = core.x, core.y, divmod(W.tiles[0], CORES)
        w_t = W.dtype is bfp8
        fast_id = where(cy >= 8, (9 - cy) * 13 + cx, 26 + (7 - cy) * 14 + cx)
        x_l1 = noc.read(draft_hidden, multicast=all_cores()).chunk(16, axis=-1)
        tmp = l1.alloc(RowMajor[f32, 16, 64])
        for step in loop(where(fast_id < more, base + 1, base)):
            job = fast_id + step * CORES
            acc = dst.alloc(Tile[f32, 4])
            for span in blocks(144, 8):
                ws = noc.read(W[job, span], stages=4)
                for k in loop(span.length):
                    fpu.mvmul(acc, unpack.b(x_l1[:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
            pack(acc, to=tmp)
            for j in loop(7):
                noc.write(tmp[j].as_rows(), to=out[j, job])


    @kernel(cores=(12, 4))
    def dspark_markov_ctx(
        draft_hidden: RowMajor[bf16, 16, WIDTH],
        f_rnn: Row[bf16, 144],
        W_h: Tile[bf16, 48, 144, 1],
        W_f: Tile[bf16, 48, 144, 1],
        b_rnn: Row[f32, 48],
        ctx_out: Mut[Row[f32, 7, 48]],
        state: Mut[Row[f32, 16]],
        prev_tok: Mut[Row[i32, 1]],
        verify_tokens: Mut[Row[i32, 16]],
        anchor: int,
    ):
        """Precompute Markov RNN context term for all 7 steps + reset RNN state + seed anchor token."""
        c = core.y * 12 + core.x
        grp = rect(0, 0, 12, 4, root=coord(0, 0), noc=0)
        dh_l1 = noc.read(draft_hidden, multicast=grp).chunk(16, axis=-1)
        fr_l1 = noc.read(f_rnn, multicast=grp)

        f_acc = dst.alloc(SCALAR)
        for span in blocks(144, 8):
            wf = noc.read(W_f[c, span], stages=4)
            for k in loop(span.length):
                fpu.mvmul(f_acc, unpack.b(fr_l1[span.start + k]), unpack.a(wf[k]), fidelity=2)
        f_acc += unpack.dst(noc.read(b_rnn[c]))
        f_part = pack(f_acc)

        h_acc = dst.alloc(Tile[f32])
        for span in blocks(144, 8):
            wh = noc.read(W_h[c, span], stages=4)
            for k in loop(span.length):
                fpu.mvmul(h_acc, unpack.b(dh_l1[:, span.start + k]), unpack.a(wh[k]), fidelity=2)
        h_acc += unpack.dst(f_part, bcast=Broadcast.ROW)
        tmp = pack(h_acc, layout=ROW_MAJOR)
        for j in loop(7):
            noc.write(tmp[j].as_rows(), to=ctx_out[j, c])

        with on(c == 0):
            z = pack(dst.alloc(Row[f32, 16]))
            noc.write(z, to=state)
            a_l1 = pack(dst.alloc(Row[i32], anchor.clamp(0, 201023)))
            noc.write(a_l1, to=prev_tok[0])
            noc.write(a_l1, to=verify_tokens[0])


    @kernel(cores=(12, 4))
    def dspark_rnn_step(
        ctx_in: Row[f32, 7, 48],
        markov_w1: Row[bf16, "vocab", 16],
        W_rec: Tile[bf16, 48, 32, 1],
        state: Mut[Row[f32, 16]],
        prev_tok: Row[i32, 1],
        latent_out: Mut[Row[bf16, 16]],
        *,
        step_idx: int,
    ):
        """One sequential Markov RNN step: lookup markov_w1[prev_tok], project 512->768, apply markov_gate."""
        c = core.y * 12 + core.x
        rec_in = l1.alloc(Row[bf16, 32])
        st_l1 = l1.alloc(Row[f32, 16])
        with on(c == 0):
            noc.read(state, to=st_l1)
            tok = scalar(noc.read(prev_tok[0]).elem[0], clamp=(0, markov_w1.tiles[0] - 1))
            for k in range(2):
                pack(unpack.dst(st_l1[k * 8 : (k + 1) * 8]), to=rec_in[k * 8 : (k + 1) * 8])
            noc.read(markov_w1[tok], to=rec_in[16:32])
        noc.broadcast(rec_in, group=rect(0, 0, 12, 4, root=coord(0, 0), noc=1))

        acc = dst.alloc(SCALAR)
        for span in blocks(32, 8):
            wr = noc.read(W_rec[c, span], stages=4)
            for k in loop(span.length):
                fpu.mvmul(acc, unpack.b(rec_in[span.start + k]), unpack.a(wr[k]), fidelity=2)
        acc += unpack.dst(noc.read(ctx_in[step_idx, c]))
        raw_all = l1.alloc(Row[f32, 48])
        noc.gather(pack(acc), to=raw_all[c], root=coord(0, 0))

        with on(c == 0):
            new_st = l1.alloc(Row[f32, 16])
            lat_bf = l1.alloc(Row[bf16, 16])
            for blk in range(4):
                k0 = blk * 4
                g = sigmoid(unpack.dst(raw_all[k0 : k0 + 4]))
                cv = tanh(unpack.dst(raw_all[16 + k0 : 20 + k0]))
                s_old = unpack.dst(st_l1[k0 : k0 + 4])
                pack(g * s_old + (1.0 - g) * cv, to=new_st[k0 : k0 + 4])
                lat = tanh(unpack.dst(raw_all[32 + k0 : 36 + k0]))
                pack(lat, to=lat_bf[k0 : k0 + 4])
            noc.write(new_st, to=state)
            noc.write(lat_bf, to=latent_out)


    @kernel(cores=CORES)
    def dspark_fold_gemv_argmax(
        latent: Row[bf16, 16],
        fold_w: Tile[bf16 | bfp8, "blocks", 16, 4],
        fold_b: Row[f32, "blocks", 4],
        base_logits: Row[f32, 7, "blocks", 4],
        best_v: Mut[Row[f32, CORES, 4]],
        best_i: Mut[Row[i32, CORES, 4]],
        *,
        step_idx: int,
    ):
        """Fused rank-256 folded Markov bias GEMV + base_logits add + per-core greedy argmax."""
        cx, cy, (base, more) = core.x, core.y, divmod(fold_w.tiles[0], CORES)
        fast_id = where(cy >= 8, (9 - cy) * 13 + cx, 26 + (7 - cy) * 14 + cx)
        lat_l1 = noc.read(latent, multicast=all_cores())
        top, at = dst.alloc(Row[f32, 4], -1e30), dst.alloc(Row[i32, 4], 0)
        for step in loop(where(fast_id < more, base + 1, base)):
            job = fast_id + step * CORES
            bias = gemv(fold_w[job], lat_l1, slab=8, stages=2, fidelity=2)
            v = bias + unpack.dst(noc.read(fold_b[job])) + unpack.dst(noc.read(base_logits[step_idx, job]))
            at.set(where(top < v, job, at))
            top.set(maximum(top, v))
        noc.write(pack(top), to=best_v[core.id])
        noc.write(pack(at), to=best_i[core.id])


    @kernel(cores=1)
    def dspark_next_draft_tok(
        best_v: Tile[f32, CORES, 1](rows=4),
        best_i: Tile[i32, CORES, 1](rows=4),
        prev_tok: Mut[Row[i32, 1]],
        verify_tokens: Mut[Row[i32, 16]],
        draft_out: Mut[Row[i32, 7]],
        vocab_offset: int,
        *,
        step_idx: int,
        tp=1,
    ):
        """1-core argmax reduction (+ TP=2 Ethernet merge) writing next draft token directly into device buffers."""
        tops, ats = noc.read(best_v), noc.read(best_i)
        top, at = dst.alloc(Tile[f32, 1](rows=4), -1e30), dst.alloc(Tile[i32, 1](rows=4))
        for i in loop(CORES):
            v, av = unpack.dst(tops[i]), unpack.dst(ats[i])
            at.set(where(top < v, av, at))
            top.set(maximum(top, v))
        max_v = sfpu.max(top, over=all)
        best = sfpu.max(where(top < max_v, -1e30, -((at << 6) + lane()).cast(f32)), over=all)
        local_tok = (-best).cast(i32) + vocab_offset
        if tp > 1:
            lv_l1, lt_l1 = pack(max_v), pack(local_tok)
            pv_l1, pt_l1 = l1.alloc(Row[f32]), l1.alloc(Row[i32])
            noc.send(lv_l1, to=pv_l1, peer=core.remote())
            noc.send(lt_l1, to=pt_l1, peer=core.remote())
            lv, pv = unpack.dst(lv_l1), unpack.dst(pv_l1)
            lt, pt = unpack.dst(lt_l1), unpack.dst(pt_l1)
            tok = pack(where((lv > pv) | ((lv == pv) & (lt < pt)), lt, pt))
        else:
            tok = pack(local_tok)
        noc.write(tok, to=prev_tok[0])
        noc.write(tok, to=verify_tokens[step_idx + 1])
        noc.write(tok, to=draft_out[step_idx])


    class BlackholeDSparkDrafter:
        """Complete Blackhole tinybh DSpark drafter on TP=1 and Dual-P150A TP=2 (BF16 & BFP8)."""

        def __init__(
            self,
            target: InklingDSparkTarget,
            weights_dir: Path | str = DEFAULT_WEIGHTS,
            *,
            bfp8_dense: bool | None = None,
        ) -> None:
            t0 = time.perf_counter()
            self.target = target
            self.model = target.model
            self.tp = target.tp
            self.offline = target.offline
            self.max_ctx = target.max_ctx
            self.bfp8_dense = target.bfp8_dense if bfp8_dense is None else bfp8_dense
            self.cfg = DSparkConfig.from_model_config(Path(weights_dir) / "nvfp4/config.json")
            self.hq = self.cfg.num_attention_heads // self.tp
            self.hkv = self.cfg.num_key_value_heads // self.tp
            self.inter_tp = self.cfg.intermediate_size // self.tp
            self.vocab_blk = self.model.vocab_blk
            self.attn_splits = 8 if self.tp == 2 else 5
            self.max_rope = self.max_ctx + 32

            wdir = Path(weights_dir)
            mtp: dict[str, torch.Tensor] = {}
            u_all: torch.Tensor | None = None
            if not self.offline:
                with safe_open(str(wdir / "nvfp4/mtp.safetensors"), framework="pt") as f:
                    for k in f.keys():
                        mtp[k] = f.get_tensor(k)
                with safe_open(str(wdir / "tt.safetensors"), framework="pt") as f:
                    u_all = f.get_tensor("model.llm.unembed.weight")[: self.cfg.unpadded_vocab_size]

            cos_t, sin_t = rope_cos_sin(self.max_rope, self.cfg.head_dim, self.cfg.rope_theta)
            cos_np = cos_t.numpy().reshape(self.max_rope, 4, 1, 16)
            sin_np = sin_t.numpy().reshape(self.max_rope, 4, 1, 16)

            self.d_ranks: list[SimpleNamespace] = []
            for rank, tr in enumerate(target.t_ranks):
                dev = tr.dev
                cl = self.model.cluster
                wdt = bfp8 if self.bfp8_dense else bf16

                def alloc(shape, dtype=f32, **kwargs):
                    if self.offline:
                        return Tensor.abstract(shape, dtype, **kwargs)
                    return Tensor.zeros(shape, dtype, device=dev, **kwargs)

                def mat(shape, dtype=f32):
                    return alloc(shape, dtype, layout=ROW_MAJOR)

                def _tt(a, *, dtype=None, shape=None):
                    return tt(a, dtype=dtype, shape=shape, device=dev, cluster=cl)

                def _maybe_bfp8(t: Tensor) -> Tensor:
                    return quantize_bfp8(t) if self.bfp8_dense else t

                kv_ctx_blocks = 2 * self.hkv * 4
                qkv_blocks = (self.hq + 2 * self.hkv) * 4
                gu_blocks = self.inter_tp // 32

                if self.offline:
                    alpha_t = Tensor.abstract((4, 1, 16), f32, name=f"d{rank}.alpha")
                    dflare_norms = Tensor.abstract((4, NT, 1, 16, 16), f32, name=f"d{rank}.dflare_norms")
                    mask_embed = Tensor.abstract((NT, 1, 16, 16), f32, name=f"d{rank}.mask_embed")
                    norm_w = Tensor.abstract((16, 9, 1, 16), f32, name=f"d{rank}.norm")
                    cos_dev = Tensor.abstract((self.max_rope, 4, 1, 16), f32, name=f"d{rank}.cos")
                    sin_dev = Tensor.abstract((self.max_rope, 4, 1, 16), f32, name=f"d{rank}.sin")
                    markov_w1 = Tensor.abstract((self.cfg.vocab_size, 16, 1, 16), bf16, name=f"d{rank}.markov_w1")
                    rnn_w_h = Tensor.abstract((48, 144, 1, 16, 16), bf16, name=f"d{rank}.rnn_w_h")
                    rnn_w_f = Tensor.abstract((48, 144, 1, 16, 16), bf16, name=f"d{rank}.rnn_w_f")
                    rnn_w_rec = Tensor.abstract((48, 32, 1, 16, 16), bf16, name=f"d{rank}.rnn_w_rec")
                    rnn_b = Tensor.abstract((48, 1, 16), f32, name=f"d{rank}.rnn_b")
                    fold_w = Tensor.abstract((self.vocab_blk, 16, 4, 16, 16), wdt, name=f"d{rank}.fold_w")
                    fold_b = Tensor.abstract((self.vocab_blk, 4, 1, 16), f32, name=f"d{rank}.fold_b")
                    layers = []
                    for li in range(self.cfg.num_hidden_layers):
                        ctx_len = self.max_ctx if li not in self.cfg.local_layer_ids else min(self.max_ctx, self.cfg.sliding_window_size + 512)
                        layers.append(
                            SimpleNamespace(
                                is_local=li in self.cfg.local_layer_ids,
                                in_norm_v=Tensor.abstract((NT, 1, 16, 16), f32, name=f"d{rank}.l{li}.in_v"),
                                in_norm_16=Tensor.abstract((16, 9, 1, 16), f32, name=f"d{rank}.l{li}.in_16"),
                                post_norm_16=Tensor.abstract((16, 9, 1, 16), f32, name=f"d{rank}.l{li}.post_16"),
                                q_norm=Tensor.abstract((8, 1, 16), f32, name=f"d{rank}.l{li}.q_norm"),
                                k_norm=Tensor.abstract((8, 1, 16), f32, name=f"d{rank}.l{li}.k_norm"),
                                k_norm_ctx=Tensor.abstract((8, 1, 16), f32, name=f"d{rank}.l{li}.k_norm_ctx"),
                                kv_ctx_w=Tensor.abstract((kv_ctx_blocks, 144, 2, 16, 16), wdt, name=f"d{rank}.l{li}.kv_ctx_w"),
                                qkv_w=Tensor.abstract((qkv_blocks, 144, 2, 16, 16), wdt, name=f"d{rank}.l{li}.qkv_w"),
                                o_w=Tensor.abstract((72, self.hq * 8, 2, 16, 16), wdt, name=f"d{rank}.l{li}.o_w"),
                                gu_w=Tensor.abstract((gu_blocks, 2, 144, 2, 16, 16), wdt, name=f"d{rank}.l{li}.gu_w"),
                                down_w=Tensor.abstract((72, self.inter_tp // 16, 2, 16, 16), wdt, name=f"d{rank}.l{li}.down_w"),
                                kv_cache=Tensor.abstract((self.hkv, -(-ctx_len // 16), 2, 8, 16, 16), bf16, name=f"d{rank}.l{li}.kv"),
                            )
                        )
                else:
                    def slice0(x: torch.Tensor) -> torch.Tensor:
                        n = x.shape[0] // self.tp
                        return x[rank * n : (rank + 1) * n].contiguous()

                    def slice1(x: torch.Tensor) -> torch.Tensor:
                        n = x.shape[1] // self.tp
                        return x[:, rank * n : (rank + 1) * n].contiguous()

                    alpha = torch.softmax(mtp["fuse_weight"].float(), dim=-1)
                    alpha_pad = np.zeros((4, 1, 16), dtype=np.float32)
                    alpha_pad[:, 0, :4] = alpha.numpy()
                    alpha_t = _tt(alpha_pad, shape=(4, 1, 16))
                    d_norms = torch.stack(
                        [mtp[f"layers.{li}.dflare_norm.weight"].float() for li in range(3)]
                        + [mtp["markov_head.dflare_norm.weight"].float()],
                        dim=0,
                    )
                    dflare_norms = _tt(d_norms, shape=(4, NT, 1, 16, 16))
                    mask_embed = _tt(mtp["mask_embed"].float(), shape=(NT, 1, 16, 16))
                    norm_w = _tt(mtp["norm.weight"].float(), shape=(16, 9, 1, 16))
                    cos_dev = _tt(cos_np, shape=(self.max_rope, 4, 1, 16))
                    sin_dev = _tt(sin_np, shape=(self.max_rope, 4, 1, 16))

                    markov_w1 = _tt(
                        mtp["markov_head.markov_w1.weight"],
                        dtype=bf16,
                        shape=(self.cfg.vocab_size, 16, 1, 16),
                    )
                    rw = mtp["markov_head.rnn_proj.weight"]
                    rb = mtp["markov_head.rnn_proj.bias"].float()
                    r = self.cfg.markov_rank
                    rnn_w_rec = _tt(faces(rw[:, : 2 * r], 1), dtype=bf16, shape=(48, 32, 1, 16, 16))
                    rnn_w_h = _tt(faces(rw[:, 2 * r : 2 * r + WIDTH], 1), dtype=bf16, shape=(48, 144, 1, 16, 16))
                    rnn_w_f = _tt(faces(rw[:, 2 * r + WIDTH :], 1), dtype=bf16, shape=(48, 144, 1, 16, 16))
                    rnn_b = _tt(rb, shape=(48, 1, 16))

                    # Precompute folded LM head shard in fp64 (with padded vocab >= 200058 masked to -1e9)
                    assert u_all is not None
                    v_per = self.vocab_blk * 64
                    v_start = rank * v_per
                    v_end = min(v_start + v_per, self.cfg.unpadded_vocab_size)
                    v_valid = max(0, v_end - v_start)
                    ho_w = mtp["markov_head.hidden_out.weight"].double()
                    ho_b = mtp["markov_head.hidden_out.bias"].double()
                    fw_shard = torch.zeros((v_per, r), dtype=torch.bfloat16)
                    fb_shard = torch.full((v_per,), -1e9, dtype=torch.float32)
                    for s0 in range(0, v_valid, 4096):
                        s1 = min(s0 + 4096, v_valid)
                        head = u_all[v_start + s0 : v_start + s1].double()
                        fw_shard[s0:s1].copy_((head @ ho_w).to(torch.bfloat16))
                        fb_shard[s0:s1].copy_((head @ ho_b).to(torch.float32))
                    fold_w = _maybe_bfp8(_tt(faces(fw_shard, 4), dtype=bf16, shape=(self.vocab_blk, 16, 4, 16, 16)))
                    fold_b = _tt(fb_shard, shape=(self.vocab_blk, 4, 1, 16))

                    layers = []
                    for li in range(self.cfg.num_hidden_layers):
                        p = f"layers.{li}"
                        ctx_len = (
                            self.max_ctx
                            if li not in self.cfg.local_layer_ids
                            else min(self.max_ctx, self.cfg.sliding_window_size + 512)
                        )
                        kc_w = torch.cat([slice0(mtp[f"{p}.self_attn.k_proj_ctx.weight"]), slice0(mtp[f"{p}.self_attn.v_proj_ctx.weight"])], dim=0)
                        qkv_cat = torch.cat(
                            [
                                slice0(mtp[f"{p}.self_attn.q_proj.weight"]),
                                slice0(mtp[f"{p}.self_attn.k_proj.weight"]),
                                slice0(mtp[f"{p}.self_attn.v_proj.weight"]),
                            ],
                            dim=0,
                        )
                        o_s = slice1(mtp[f"{p}.self_attn.o_proj.weight"])
                        g_s = faces(slice0(mtp[f"{p}.mlp.gate_proj.weight"]), 2)
                        u_s = faces(slice0(mtp[f"{p}.mlp.up_proj.weight"]), 2)
                        gu_cat = np.stack([g_s, u_s], axis=1)  # (gu_blocks, 2, 144, 2, 16, 16)
                        d_s = slice1(mtp[f"{p}.mlp.down_proj.weight"])

                        layers.append(
                            SimpleNamespace(
                                is_local=li in self.cfg.local_layer_ids,
                                in_norm_v=_tt(mtp[f"{p}.input_layernorm.weight"].float(), shape=(NT, 1, 16, 16)),
                                in_norm_16=_tt(mtp[f"{p}.input_layernorm.weight"].float(), shape=(16, 9, 1, 16)),
                                post_norm_16=_tt(mtp[f"{p}.post_attention_layernorm.weight"].float(), shape=(16, 9, 1, 16)),
                                q_norm=_tt(mtp[f"{p}.self_attn.q_norm.weight"].float(), shape=(8, 1, 16)),
                                k_norm=_tt(mtp[f"{p}.self_attn.k_norm.weight"].float(), shape=(8, 1, 16)),
                                k_norm_ctx=_tt(mtp[f"{p}.self_attn.k_norm_ctx.weight"].float(), shape=(8, 1, 16)),
                                kv_ctx_w=_maybe_bfp8(_tt(faces(kc_w, 2), dtype=bf16, shape=(kv_ctx_blocks, 144, 2, 16, 16))),
                                qkv_w=_maybe_bfp8(_tt(faces(qkv_cat, 2), dtype=bf16, shape=(qkv_blocks, 144, 2, 16, 16))),
                                o_w=_maybe_bfp8(_tt(faces(o_s, 2), dtype=bf16, shape=(72, self.hq * 8, 2, 16, 16))),
                                gu_w=_maybe_bfp8(_tt(gu_cat, dtype=bf16, shape=(gu_blocks, 2, 144, 2, 16, 16))),
                                down_w=_maybe_bfp8(_tt(faces(d_s, 2), dtype=bf16, shape=(72, self.inter_tp // 16, 2, 16, 16))),
                                kv_cache=alloc((self.hkv, -(-ctx_len // 16), 2, 8, 16, 16), bf16),
                            )
                        )

                self.d_ranks.append(
                    SimpleNamespace(
                        rank=rank,
                        dev=dev,
                        tr=tr,
                        r=tr.r,
                        alpha=alpha_t,
                        dflare_norms=dflare_norms,
                        mask_embed=mask_embed,
                        norm_w=norm_w,
                        cos=cos_dev,
                        sin=sin_dev,
                        markov_w1=markov_w1,
                        rnn_w_h=rnn_w_h,
                        rnn_w_f=rnn_w_f,
                        rnn_w_rec=rnn_w_rec,
                        rnn_b=rnn_b,
                        fold_w=fold_w,
                        fold_b=fold_b,
                        layers=layers,
                        # Scratch buffers
                        ctx_in=[mat((16, WIDTH), bf16) for _ in range(3)],
                        kv_ctx_raw=mat((16, 2 * self.hkv * 128), f32),
                        f_rnn=alloc((144, 1, 16), bf16),
                        res=alloc((8, NT, 1, 16, 16), f32),
                        h_buf=mat((16, WIDTH), bf16),
                        qkv_raw=mat((16, (self.hq + 2 * self.hkv) * 128), f32),
                        q_blk=alloc((self.hq, 8, 16, 16), bf16),
                        k_blk=alloc((self.hkv, 8, 16, 16), bf16),
                        v_blk=alloc((self.hkv, 8, 16, 16), bf16),
                        attn_out=mat((16, self.hq * 128), bf16),
                        proj_raw=mat((16, WIDTH), f32),
                        mlp_act=alloc((self.inter_tp // 32, 2, 16, 16), bf16),
                        draft_hidden=mat((16, WIDTH), bf16),
                        base_logits=alloc((7, self.vocab_blk, 4, 1, 16), f32),
                        rnn_ctx=alloc((7, 48, 1, 16), f32),
                        rnn_state=alloc((16, 1, 16), f32),
                        prev_tok=alloc((1, 1, 16), i32),
                        latent=alloc((16, 1, 16), bf16),
                        best_v=alloc((CORES, 4, 1, 16), f32),
                        best_i=alloc((CORES, 4, 1, 16), i32),
                        draft_out=alloc((7, 1, 16), i32),
                    )
                )
            if not self.offline:
                print(f"Loaded Blackhole DSpark drafter (tp={self.tp}, bfp8={self.bfp8_dense}) in {time.perf_counter() - t0:.2f}s", flush=True)

        def build_commit_ctx(self, g: CommandGraph, base: int | Param, commit_len: int | Param) -> None:
            """Commit `commit_len` newly verified target taps into draft context KV cache + update f_rnn."""
            for dr in self.d_ranks:
                g.launch(
                    dspark_mix_dflare,
                    dr.tr.taps,
                    dr.alpha,
                    dr.dflare_norms,
                    dr.ctx_in[0],
                    dr.ctx_in[1],
                    dr.ctx_in[2],
                    dr.f_rnn,
                    commit_len,
                )
                for li, l in enumerate(dr.layers):
                    g.launch(dspark_proj_m8, dr.ctx_in[li], l.kv_ctx_w, dr.kv_ctx_raw)
                    g.launch(
                        dspark_kv_ctx_store,
                        dr.kv_ctx_raw,
                        l.k_norm_ctx,
                        dr.cos,
                        dr.sin,
                        l.kv_cache,
                        base,
                        commit_len,
                    )

        def build_propose(self, g: CommandGraph, ctx_len: int | Param, anchor: int | Param) -> None:
            """Run full 3-layer DSpark backbone + shared base_logits + 7-step sequential folded Markov head."""
            # 1. Embed anchor + 7 mask_embeds & pre-norm layer 0
            for dr in self.d_ranks:
                g.launch(
                    dspark_embed_block,
                    dr.r.embed,
                    dr.r.embed_norm,
                    dr.mask_embed,
                    dr.layers[0].in_norm_v,
                    dr.res,
                    dr.h_buf,
                    anchor,
                )

            # 2. 3 dense bidirectional GQA + SwiGLU layers
            for li in range(self.cfg.num_hidden_layers):
                for dr in self.d_ranks:
                    l = dr.layers[li]
                    g.launch(dspark_proj_m8, dr.h_buf, l.qkv_w, dr.qkv_raw)
                    g.launch(
                        dspark_qkv_rope,
                        dr.qkv_raw,
                        l.q_norm,
                        l.k_norm,
                        dr.cos,
                        dr.sin,
                        dr.q_blk,
                        dr.k_blk,
                        dr.v_blk,
                        ctx_len,
                    )
                    g.launch(
                        dspark_bidir_attn,
                        dr.q_blk,
                        dr.k_blk,
                        dr.v_blk,
                        l.kv_cache,
                        dr.attn_out,
                        ctx_len,
                        is_local=l.is_local,
                        splits=self.attn_splits,
                        window=self.cfg.sliding_window_size,
                    )
                    g.launch(dspark_proj_m8, dr.attn_out, l.o_w, dr.proj_raw)
                    g.launch(
                        dspark_ar_res_norm,
                        dr.proj_raw,
                        dr.res.view(8, 16, 9, 1, 16),
                        l.post_norm_16,
                        dr.h_buf,
                        tp=self.tp,
                        drop_anchor=False,
                    )
                for dr in self.d_ranks:
                    l = dr.layers[li]
                    g.launch(dspark_swiglu_gate_up, dr.h_buf, l.gu_w, dr.mlp_act)
                    g.launch(dspark_down_m8, dr.mlp_act.view(self.inter_tp // 16, 16, 16), l.down_w, dr.proj_raw)
                    is_last = li == self.cfg.num_hidden_layers - 1
                    next_norm = dr.norm_w if is_last else dr.layers[li + 1].in_norm_16
                    next_out = dr.draft_hidden if is_last else dr.h_buf
                    g.launch(
                        dspark_ar_res_norm,
                        dr.proj_raw,
                        dr.res.view(8, 16, 9, 1, 16),
                        next_norm,
                        next_out,
                        tp=self.tp,
                        drop_anchor=is_last,
                    )

            # 3. M=7 base logits reusing target's sharded unembed + Markov context precompute
            for dr in self.d_ranks:
                g.launch(
                    dspark_base_logits,
                    dr.draft_hidden,
                    dr.r.unembed.view(self.vocab_blk, 144, 4, 16, 16),
                    dr.base_logits,
                )
                g.launch(
                    dspark_markov_ctx,
                    dr.draft_hidden,
                    dr.f_rnn,
                    dr.rnn_w_h,
                    dr.rnn_w_f,
                    dr.rnn_b,
                    dr.rnn_ctx,
                    dr.rnn_state,
                    dr.prev_tok,
                    dr.tr.tokens,
                    anchor,
                )

            # 4. 7 sequential folded Markov steps inside the SAME CommandGraph (zero host sync!)
            for j in range(self.cfg.gamma):
                for dr in self.d_ranks:
                    g.launch(
                        dspark_rnn_step,
                        dr.rnn_ctx,
                        dr.markov_w1,
                        dr.rnn_w_rec,
                        dr.rnn_state,
                        dr.prev_tok,
                        dr.latent,
                        step_idx=j,
                    )
                    g.launch(
                        dspark_fold_gemv_argmax,
                        dr.latent,
                        dr.fold_w,
                        dr.fold_b,
                        dr.base_logits,
                        dr.best_v,
                        dr.best_i,
                        step_idx=j,
                    )
                    g.launch(
                        dspark_next_draft_tok,
                        dr.best_v.view(CORES, 1, 4, 16),
                        dr.best_i.view(CORES, 1, 4, 16),
                        dr.prev_tok,
                        dr.tr.tokens,
                        dr.draft_out,
                        dr.r.vocab_offset,
                        step_idx=j,
                        tp=self.tp,
                    )

        def build_reset(self, g: CommandGraph) -> None:
            for dr in self.d_ranks:
                for l in dr.layers:
                    g.launch(zero_buf, l.kv_cache.view(-1, 16, 16))


    class InklingDSparkEngine:
        """End-to-end Blackhole DSpark speculative decoding engine (K=8 target verify + Blackhole DSpark drafter)."""

        def __init__(
            self,
            *,
            tp: int = 2,
            max_ctx: int = 1024,
            bfp8_dense: bool = False,
            offline: bool = False,
            model: Inkling2Mini | None = None,
            weights_dir: Path | str = DEFAULT_WEIGHTS,
        ) -> None:
            self.tp = tp
            self.max_ctx = max_ctx
            self.bfp8_dense = bfp8_dense
            self.offline = offline
            self.target = InklingDSparkTarget(
                tp=tp, max_ctx=max_ctx, offline=offline, model=model, bfp8_dense=bfp8_dense
            )
            self.model = self.target.model
            self.cluster = self.target.cluster
            self.drafter = BlackholeDSparkDrafter(self.target, weights_dir=weights_dir, bfp8_dense=bfp8_dense)

            self._verify_run = None
            self._commit_only_run = None
            self._propose_only_run = None
            self._commit_draft_run = None
            self._reset_run = None

        def build_commit_only(self, g: CommandGraph, base: int | Param, commit_len: int | Param) -> None:
            self.target.build_commit(g, base, commit_len)
            self.drafter.build_commit_ctx(g, base, commit_len)

        def build_commit_and_draft(
            self,
            g: CommandGraph,
            base: int | Param,
            commit_len: int | Param,
            ctx_len: int | Param,
            anchor: int | Param,
        ) -> None:
            self.target.build_commit(g, base, commit_len)
            self.drafter.build_commit_ctx(g, base, commit_len)
            self.drafter.build_propose(g, ctx_len, anchor)

        def build_reset(self, g: CommandGraph) -> None:
            self.target.build_reset(g)
            self.drafter.build_reset(g)

        def _ensure_compiled(self) -> None:
            if self._verify_run is None:
                g = CommandGraph(self.cluster)
                self.target.build_verify(g, Param("base", "i"), Param("live", "i"))
                self._verify_run = g.compile()
            if self._commit_only_run is None:
                g = CommandGraph(self.cluster)
                self.build_commit_only(g, Param("base", "i"), Param("commit_len", "i"))
                self._commit_only_run = g.compile()
            if self._propose_only_run is None:
                g = CommandGraph(self.cluster)
                self.drafter.build_propose(g, Param("ctx_len", "i"), Param("anchor", "i"))
                self._propose_only_run = g.compile()
            if self._commit_draft_run is None:
                g = CommandGraph(self.cluster)
                self.build_commit_and_draft(
                    g, Param("base", "i"), Param("commit_len", "i"), Param("ctx_len", "i"), Param("anchor", "i")
                )
                self._commit_draft_run = g.compile()
            if self._reset_run is None:
                g = CommandGraph(self.cluster)
                self.build_reset(g)
                self._reset_run = g.compile()

        def reset(self) -> None:
            self._ensure_compiled()
            self._reset_run.run(wait=True)
            self.target.pos = 0

        def generate(
            self,
            prompt_ids: list[int],
            max_new_tokens: int,
            *,
            eos_token_id: int | None = 200006,
            split_timings: bool = False,
        ) -> tuple[list[int], dict]:
            """Run end-to-end Blackhole DSpark greedy speculative decoding.

            When `split_timings=False` (default, fastest), fuses target commit + draft ctx commit +
            7-token draft proposal into a single CommandGraph launch per speculative block.
            When `split_timings=True`, runs commit and propose separately to report exact breakdown.
            """
            self._ensure_compiled()
            self.reset()
            assert prompt_ids and len(prompt_ids) + max_new_tokens + 8 <= self.max_ctx

            # 1. Prefill prompt in chunks of up to 8 tokens (committing both target rings and draft ctx KV)
            t_pre0 = time.perf_counter()
            pos = 0
            anchor = 0
            for start in range(0, len(prompt_ids), 8):
                chunk = prompt_ids[start : start + 8]
                live = len(chunk)
                self.target._write_tokens(chunk)
                self._verify_run.run({"base": pos, "live": live}, wait=True)
                preds = [int(x) for x in self.target.t_ranks[0].out_i.numpy()[0, :live, 0]]
                self._commit_only_run.run({"base": pos, "commit_len": live}, wait=True)
                pos += live
                anchor = preds[-1]
            t_prefill = time.perf_counter() - t_pre0

            generated: list[int] = [anchor]
            if max_new_tokens <= 1 or (eos_token_id is not None and anchor == eos_token_id):
                return generated, dict(
                    tokens=len(generated),
                    verify_steps=0,
                    mean_tok_per_block=0.0,
                    decode_s=0.0,
                    tok_s=0.0,
                    verify_ms=0.0,
                    draft_ms=0.0,
                    commit_ms=0.0,
                    accepted_hist=[],
                    prefill_s=t_prefill,
                )

            # 2. First draft proposal from anchor (writes [anchor, d0..d6] directly into target.tokens!)
            profile_marker("dspark_decode")
            t_dec0 = time.perf_counter()
            td0 = time.perf_counter()
            self._propose_only_run.run({"ctx_len": pos, "anchor": anchor}, wait=True)
            draft = [int(x) for x in self.drafter.d_ranks[0].draft_out.numpy()[:, 0, 0]]
            draft_times = [time.perf_counter() - td0]
            verify_times: list[float] = []
            commit_times: list[float] = []
            accepted_hist: list[int] = []

            # 3. Speculative loop: K=8 verify -> accept/reject -> fused commit + next draft
            while len(generated) < max_new_tokens:
                tv0 = time.perf_counter()
                self._verify_run.run({"base": pos, "live": 8}, wait=True)
                preds = [int(x) for x in self.target.t_ranks[0].out_i.numpy()[0, :8, 0]]
                verify_times.append(time.perf_counter() - tv0)

                acc = 0
                for j in range(7):
                    if draft[j] == preds[j]:
                        acc += 1
                    else:
                        break
                bonus = preds[acc]
                commit_len = acc + 1
                accepted_hist.append(acc)

                stop = False
                for tok in draft[:acc] + [bonus]:
                    if len(generated) >= max_new_tokens:
                        stop = True
                        break
                    generated.append(tok)
                    if eos_token_id is not None and tok == eos_token_id:
                        stop = True
                        break

                next_pos = pos + commit_len
                if stop:
                    break

                if split_timings:
                    tc0 = time.perf_counter()
                    self._commit_only_run.run({"base": pos, "commit_len": commit_len}, wait=True)
                    commit_times.append(time.perf_counter() - tc0)
                    td0 = time.perf_counter()
                    self._propose_only_run.run({"ctx_len": next_pos, "anchor": bonus}, wait=True)
                    draft = [int(x) for x in self.drafter.d_ranks[0].draft_out.numpy()[:, 0, 0]]
                    draft_times.append(time.perf_counter() - td0)
                else:
                    td0 = time.perf_counter()
                    self._commit_draft_run.run(
                        {"base": pos, "commit_len": commit_len, "ctx_len": next_pos, "anchor": bonus},
                        wait=True,
                    )
                    draft = [int(x) for x in self.drafter.d_ranks[0].draft_out.numpy()[:, 0, 0]]
                    draft_times.append(time.perf_counter() - td0)

                pos = next_pos
                anchor = bonus

            t_decode = time.perf_counter() - t_dec0
            profile_marker("dspark_done")

            n_spec_toks = len(generated) - 1  # tokens generated inside the speculative decode loop
            v_ms = float(np.median(verify_times)) * 1e3 if verify_times else 0.0
            d_ms = float(np.median(draft_times)) * 1e3 if draft_times else 0.0
            c_ms = float(np.median(commit_times)) * 1e3 if commit_times else 0.0
            stats = dict(
                tokens=len(generated),
                spec_tokens=n_spec_toks,
                verify_steps=len(accepted_hist),
                mean_draft_accepted=sum(accepted_hist) / max(1, len(accepted_hist)),
                mean_tok_per_block=n_spec_toks / max(1, len(accepted_hist)),
                decode_s=t_decode,
                tok_s=n_spec_toks / max(t_decode, 1e-9),
                verify_ms=v_ms,
                draft_ms=d_ms,
                commit_ms=c_ms,
                accepted_hist=accepted_hist,
                prefill_s=t_prefill,
            )
            return generated, stats


    def check_bh_offline(*, tp: int = 2, max_ctx: int = 1024, bfp8_dense: bool = False) -> dict[str, int]:
        """Offline trace & compile check for full Blackhole DSpark (K=8 target verifier + BH DSpark drafter)."""
        t0 = time.perf_counter()
        eng = InklingDSparkEngine(tp=tp, max_ctx=max_ctx, bfp8_dense=bfp8_dense, offline=True)
        l1_lim = eng.model.l1_floor
        g_v = CommandGraph(l1_limit=l1_lim)
        eng.target.build_verify(g_v, Param("base", "i"), Param("live", "i"))
        g_cd = CommandGraph(l1_limit=l1_lim)
        eng.build_commit_and_draft(
            g_cd, Param("base", "i"), Param("commit_len", "i"), Param("ctx_len", "i"), Param("anchor", "i")
        )
        g_r = CommandGraph(l1_limit=l1_lim)
        eng.build_reset(g_r)
        peak_v = max((l.prog.l1_end for l in g_v.launches if l.prog), default=0)
        peak_cd = max((l.prog.l1_end for l in g_cd.launches if l.prog), default=0)
        print(
            f"Offline BH DSpark compile OK (tp={tp}, bfp8={bfp8_dense}) in {time.perf_counter() - t0:.2f}s: "
            f"verify {len(g_v.launches)} launches (peak {peak_v:#x}), "
            f"commit+draft {len(g_cd.launches)} launches (peak {peak_cd:#x}), floor {l1_lim:#x}",
            flush=True,
        )
        return {
            "verify_launches": len(g_v.launches),
            "commit_draft_launches": len(g_cd.launches),
            "peak_verify_l1": peak_v,
            "peak_commit_draft_l1": peak_cd,
            "l1_floor": l1_lim,
        }


    def bench_bh_live(
        *,
        tp: int = 2,
        max_ctx: int = 1024,
        bfp8_dense: bool = False,
        tokens: int = 128,
        prompt_keys: Sequence[str] = ("raw_code", "chat_code", "raw_math", "raw_prose"),
        weights_dir: Path | str = DEFAULT_WEIGHTS,
    ) -> None:
        """Live end-to-end Blackhole DSpark benchmark & exact greedy parity check vs B=1 examples/inkling.py."""
        enc = _load_dspark_tokenizer(weights_dir)
        model = Inkling2Mini(max_ctx=max_ctx, tp=tp, bfp8_dense=bfp8_dense)
        engine = InklingDSparkEngine(tp=tp, max_ctx=max_ctx, bfp8_dense=bfp8_dense, model=model, weights_dir=weights_dir)
        eos_id = int(model.cfg.get("eos_token_id", 200006))

        # Warmup compile before timed benchmark
        engine._ensure_compiled()
        warm_ids = enc.encode(DSPARK_PROMPTS[prompt_keys[0]], allowed_special="all")
        engine.generate(warm_ids, 16, eos_token_id=eos_id)

        print(f"\n=== Live Blackhole DSpark Benchmark (tp={tp}, bfp8={bfp8_dense}, tokens={tokens}) ===", flush=True)
        all_ok = True
        for name in prompt_keys:
            pids = enc.encode(DSPARK_PROMPTS[name], allowed_special="all")

            # 1. Baseline B=1 decode from examples/inkling.py
            ref: list[int] = []
            ts_ref: list[float] = [time.perf_counter()]
            for tok in model.generate(pids, tokens):
                ref.append(tok)
                ts_ref.append(time.perf_counter())
                if tok == eos_id:
                    break
            base_ms = float(np.median(np.diff(ts_ref)[2:])) * 1e3 if len(ts_ref) > 4 else 0.0
            base_tps = 1e3 / max(base_ms, 1e-9)

            # 2. Blackhole DSpark speculative decode (fused commit+draft)
            spec, st = engine.generate(pids, tokens, eos_token_id=eos_id, split_timings=False)
            # 3. Split commit / draft breakdown + lossless AR (live=1) self-parity check
            spec_sp, st_sp = engine.generate(pids, min(tokens, 64), eos_token_id=eos_id, split_timings=True)
            engine.target.reset()
            ar_pred = 0
            for tok in pids:
                ps, _ = engine.target.verify_block_greedy([tok], read_taps=False)
                engine.target.commit(1)
                ar_pred = ps[0]
            ar1: list[int] = [ar_pred]
            while len(ar1) < len(spec) and ar1[-1] != eos_id:
                ps, _ = engine.target.verify_block_greedy([ar1[-1]], read_taps=False)
                engine.target.commit(1)
                ar1.append(ps[0])

            spec_exact = (spec == ar1) and (spec_sp == ar1[: len(spec_sp)])
            b1_exact = spec == ref
            all_ok = all_ok and spec_exact
            fd_b1 = next((idx for idx, (a, b) in enumerate(zip(spec, ref)) if a != b), None)
            fd_ar = next((idx for idx, (a, b) in enumerate(zip(spec, ar1)) if a != b), None)
            speedup = st["tok_s"] / max(base_tps, 1e-9)
            print(
                f"  [{name:9s}] spec==ar1:{'EXACT' if spec_exact else f'DIFF@{fd_ar}'} ({len(spec)}/{len(ar1)}) | "
                f"vs_b1:{'EXACT' if b1_exact else f'diff@{fd_b1}'} | "
                f"base={base_tps:5.1f} tok/s ({base_ms:.2f}ms) | "
                f"dspark={st['tok_s']:5.1f} tok/s ({speedup:.2f}x) | "
                f"tok/blk={st['mean_tok_per_block']:.2f}/8 | "
                f"verify={st['verify_ms']:.2f}ms draft+commit={st['draft_ms']:.2f}ms "
                f"(split: commit={st_sp['commit_ms']:.2f}ms draft={st_sp['draft_ms']:.2f}ms)",
                flush=True,
            )
        if not all_ok:
            raise AssertionError("End-to-end Blackhole DSpark speculative self-parity check FAILED!")
        print(f"\nALL {len(prompt_keys)} PROMPTS PASSED 100% EXACT LOSSLESS SPECULATIVE PARITY (spec == ar1)!", flush=True)


    def _load_dspark_tokenizer(weights_dir: Path | str = DEFAULT_WEIGHTS):
        """Load Inkling 2 Mini tokenizer (tiktoken if available, else HuggingFace tokenizers)."""
        try:
            return load_tokenizer()
        except ImportError:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(Path(weights_dir) / "nvfp4/tokenizer.json"))

            class _HFWrap:
                def encode(self, text: str, allowed_special: str = "all") -> list[int]:
                    return list(tok.encode(text, add_special_tokens=False).ids)

                def decode(self, ids: Sequence[int]) -> str:
                    return tok.decode([int(x) for x in ids], skip_special_tokens=False)

            return _HFWrap()


    def verify_bh_live(
        *,
        tp: int = 2,
        max_ctx: int = 1024,
        bfp8_dense: bool = False,
        tokens: int = 64,
        weights_dir: Path | str = DEFAULT_WEIGHTS,
    ) -> None:
        """Live hardware parity gate: verify K=8 BH target + PyTorch CPU DSparkMTP matches examples/inkling.py 100%."""
        enc = _load_dspark_tokenizer(weights_dir)
        model = Inkling2Mini(max_ctx=max_ctx, tp=tp, bfp8_dense=bfp8_dense)
        target = InklingDSparkTarget(tp=tp, max_ctx=max_ctx, model=model, bfp8_dense=bfp8_dense)
        drafter = DSparkMTP.from_pretrained(weights_dir, dtype=torch.bfloat16, device="cpu", max_rope_len=max_ctx + 64)
        eos_id = int(model.cfg.get("eos_token_id", 200006))

        all_ok = True
        for name, prompt_txt in DSPARK_PROMPTS.items():
            prompt_ids = enc.encode(prompt_txt, allowed_special="all")
            # 1. Ground-truth B=1 autoregressive greedy decode from examples/inkling.py
            ref: list[int] = []
            for tok in model.generate(prompt_ids, tokens):
                ref.append(tok)
                if tok == eos_id:
                    break

            # 2. Speculative K=8 BH verify + CPU DSparkMTP draft
            kv = DSparkKVCache(drafter.cfg, max_ctx=max_ctx + 16, batch_size=1, dtype=torch.bfloat16, device="cpu")
            anchor, prompt_taps = target.prefill_greedy(prompt_ids, read_taps=True)
            assert prompt_taps is not None
            drafter.commit_target_features(kv, prompt_taps)

            spec: list[int] = [anchor]
            hist: list[int] = []
            v_times: list[float] = []
            c_times: list[float] = []
            d_times: list[float] = []

            while len(spec) < tokens and anchor != eos_id:
                td0 = time.perf_counter()
                prop = drafter.propose(torch.tensor([anchor], dtype=torch.long), kv, temperature=0.0)
                d_times.append(time.perf_counter() - td0)
                draft = prop.draft_tokens[0].tolist()
                block = [anchor] + draft

                tv0 = time.perf_counter()
                preds, block_taps = target.verify_block_greedy(block, read_taps=True)
                v_times.append(time.perf_counter() - tv0)
                assert block_taps is not None

                acc = 0
                for j in range(len(draft)):
                    if draft[j] == preds[j]:
                        acc += 1
                    else:
                        break
                bonus = preds[acc]
                commit_len = acc + 1

                tc0 = time.perf_counter()
                target.commit(commit_len)
                c_times.append(time.perf_counter() - tc0)
                drafter.commit_target_features(kv, block_taps[:commit_len])

                hist.append(acc)
                for tok in draft[:acc] + [bonus]:
                    if len(spec) >= tokens:
                        break
                    spec.append(tok)
                    if tok == eos_id:
                        break
                anchor = bonus

            exact = spec == ref
            all_ok = all_ok and exact
            n_match = sum(a == b for a, b in zip(spec, ref))
            first_diff = next((idx for idx, (a, b) in enumerate(zip(spec, ref)) if a != b), None)
            mean_tok_blk = (len(spec) - 1) / max(1, len(hist))
            v_ms = float(np.median(v_times)) * 1e3 if v_times else 0.0
            c_ms = float(np.median(c_times)) * 1e3 if c_times else 0.0
            d_ms = float(np.median(d_times)) * 1e3 if d_times else 0.0
            print(
                f"  [{name:9s}] parity={'EXACT' if exact else f'DIFF@{first_diff}'} ({n_match}/{len(ref)}) | "
                f"toks={len(spec)} steps={len(hist)} tok/blk={mean_tok_blk:.2f}/8 | "
                f"verify={v_ms:.2f}ms commit={c_ms:.2f}ms cpu_draft={d_ms:.1f}ms | hist={hist}",
                flush=True,
            )
        if not all_ok:
            raise AssertionError("K=8 BH target parity check FAILED!")
        print(f"\nALL 4 PROMPTS PASSED 100% EXACT GREEDY PARITY (tp={tp}, bfp8={bfp8_dense})!", flush=True)


if __name__ == "__main__":
    main()
