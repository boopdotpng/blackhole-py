"""Offline unit & parity tests for Inkling 2 Mini DSpark / MTP drafter (examples/inkling_dspark.py)."""
from __future__ import annotations

import math
import unittest
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

from examples.inkling_dspark import (
    DEFAULT_WEIGHTS,
    DSparkConfig,
    DSparkKVCache,
    DSparkMTP,
    apply_rope_neox,
    attn_res_mix,
    check_bh_offline,
    markov_gate,
    mix_rmsnorm,
    rmsnorm,
    rope_cos_sin,
    softcap_logits,
    speculative_generate,
    verify_greedy,
    verify_rejection_sampling,
)


def _tiny_cfg(**overrides) -> DSparkConfig:
    defaults = dict(
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        local_layer_ids=(0, 2),
        sliding_window_size=8,
        block_size=8,
        markov_rank=16,
        markov_head_type="rnn_hidden",
        target_layer_ids=(5, 23, 41, 48),
        vocab_size=128,
        unpadded_vocab_size=120,
        final_logit_softcapping=30.0,
    )
    defaults.update(overrides)
    return DSparkConfig(**defaults)


def _tiny_model(cfg: DSparkConfig | None = None, seed: int = 0) -> DSparkMTP:
    torch.manual_seed(seed)
    cfg = cfg or _tiny_cfg()
    model = DSparkMTP(cfg, max_rope_len=128).to(torch.float32).eval()
    # Non-trivial fuse_weight, mask_embed, norms
    with torch.no_grad():
        model.fuse_weight.normal_(0.0, 0.5)
        model.mask_embed.normal_(0.0, 0.5)
        model.norm.normal_(1.0, 0.2)
        for layer in model.layers:
            layer.dflare_norm.normal_(1.0, 0.2)
            layer.input_layernorm.normal_(1.0, 0.2)
            layer.post_attention_layernorm.normal_(1.0, 0.2)
            layer.self_attn.q_norm.normal_(1.0, 0.2)
            layer.self_attn.k_norm.normal_(1.0, 0.2)
            layer.self_attn.k_norm_ctx.normal_(1.0, 0.2)
        model.markov_head.dflare_norm.normal_(1.0, 0.2)
    embed_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.2
    embed_norm_w = torch.ones(cfg.hidden_size) + 0.1 * torch.randn(cfg.hidden_size)
    lm_head_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.2
    model.attach_target_weights(embed_w, embed_norm_w, lm_head_w, fold_lm_head=True)
    return model


# =============================================================================
# 1. Core Primitives
# =============================================================================


def test_rmsnorm_and_mix_rmsnorm():
    torch.manual_seed(1)
    x = torch.randn(2, 5, 32)
    w = torch.randn(32)
    y = rmsnorm(x, w, eps=1e-6)
    expected = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6) * w
    assert torch.allclose(y, expected, atol=1e-6)

    targets = torch.randn(2, 5, 4, 32)
    fuse_w = torch.randn(4, 4)
    alpha = torch.softmax(fuse_w, dim=-1)
    assert torch.allclose(alpha.sum(dim=-1), torch.ones(4), atol=1e-6)
    out = mix_rmsnorm(targets, alpha[0], w, eps=1e-6)
    mixed = sum(alpha[0, j] * targets[:, :, j, :] for j in range(4))
    assert torch.allclose(out, rmsnorm(mixed, w, eps=1e-6), atol=1e-6)


def test_rope_neox_norm_and_relative_invariance():
    torch.manual_seed(2)
    cos, sin = rope_cos_sin(64, head_dim=32, theta=1e6)
    q = torch.randn(1, 1, 4, 32)
    k = torch.randn(1, 1, 4, 32)

    q_10 = apply_rope_neox(q, torch.tensor([10]), cos, sin)
    k_3 = apply_rope_neox(k, torch.tensor([3]), cos, sin)
    # Norm preservation
    assert torch.allclose(q_10.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k_3.norm(dim=-1), k.norm(dim=-1), atol=1e-5)

    # Relative position invariance: dot(q(m), k(n)) == dot(q(m+d), k(n+d))
    q_27 = apply_rope_neox(q, torch.tensor([27]), cos, sin)
    k_20 = apply_rope_neox(k, torch.tensor([20]), cos, sin)
    dot_a = (q_10 * k_3).sum(dim=-1)
    dot_b = (q_27 * k_20).sum(dim=-1)
    assert torch.allclose(dot_a, dot_b, atol=1e-5)


def test_markov_gate_exact_equations():
    torch.manual_seed(3)
    B, r = 3, 16
    state = torch.randn(B, r)
    g_raw = torch.randn(B, r)
    c_raw = torch.randn(B, r)
    o_raw = torch.randn(B, r)
    raw = torch.cat([g_raw, c_raw, o_raw], dim=-1)

    new_s, lat = markov_gate(raw, state)
    exp_s = torch.sigmoid(g_raw) * state + (1.0 - torch.sigmoid(g_raw)) * torch.tanh(c_raw)
    exp_lat = torch.tanh(o_raw)
    assert torch.allclose(new_s, exp_s, atol=1e-6)
    assert torch.allclose(lat, exp_lat, atol=1e-6)

    # Extreme gate polarity: g_raw -> +inf carries state; g_raw -> -inf replaces with tanh(c_raw)
    s_carry, _ = markov_gate(torch.cat([torch.full((B, r), 50.0), c_raw, o_raw], dim=-1), state)
    s_repl, _ = markov_gate(torch.cat([torch.full((B, r), -50.0), c_raw, o_raw], dim=-1), state)
    assert torch.allclose(s_carry, state, atol=1e-6)
    assert torch.allclose(s_repl, torch.tanh(c_raw), atol=1e-6)


def test_softcap_and_attn_res_mix():
    x = torch.tensor([-1000.0, -30.0, 0.0, 30.0, 1000.0])
    y = softcap_logits(x, cap=30.0)
    assert torch.allclose(y, torch.tensor([-30.0, -30.0 * math.tanh(1.0), 0.0, 30.0 * math.tanh(1.0), 30.0]), atol=1e-5)

    rows = torch.randn(4, 5, 32)
    q = torch.randn(32)
    out = attn_res_mix(rows, q)
    assert out.shape == (4, 32) and torch.isfinite(out).all()


# =============================================================================
# 2. DSparkMTP Forward, Fold Equivalence, Incremental KV, Sliding Window, Bidirectional
# =============================================================================


def test_dspark_forward_and_folded_lm_head_equivalence():
    cfg = _tiny_cfg()
    model = _tiny_model(cfg, seed=7)
    kv = DSparkKVCache(cfg, max_ctx=64, batch_size=2, dtype=torch.float32)

    feats = torch.randn(2, 12, 4, cfg.hidden_size)
    model.commit_target_features(kv, feats)
    anchors = torch.tensor([3, 17], dtype=torch.long)

    # With folded LM head
    res_folded = model.propose(anchors, kv, temperature=0.0)
    assert res_folded.draft_tokens.shape == (2, 7)
    assert res_folded.draft_logits.shape == (2, 7, cfg.unpadded_vocab_size)
    assert res_folded.verify_tokens.shape == (2, 8)
    assert torch.equal(res_folded.verify_tokens[:, 0], anchors)
    assert torch.equal(res_folded.verify_tokens[:, 1:], res_folded.draft_tokens)
    assert torch.isfinite(res_folded.draft_logits).all()

    # Without folded LM head (direct hidden_out -> lm_head)
    model.markov_head.fold_weight = None
    model.markov_head.fold_bias = None
    res_unfolded = model.propose(anchors, kv, temperature=0.0)
    assert torch.allclose(res_folded.draft_logits, res_unfolded.draft_logits, atol=1e-5)
    assert torch.equal(res_folded.draft_tokens, res_unfolded.draft_tokens)


def test_incremental_kv_commit_matches_full_commit():
    cfg = _tiny_cfg()
    model = _tiny_model(cfg, seed=11)
    feats = torch.randn(1, 15, 4, cfg.hidden_size)
    anchor = torch.tensor([9], dtype=torch.long)

    kv_full = DSparkKVCache(cfg, max_ctx=64, batch_size=1, dtype=torch.float32)
    model.commit_target_features(kv_full, feats)
    out_full = model.propose(anchor, kv_full, temperature=0.0)

    kv_inc = DSparkKVCache(cfg, max_ctx=64, batch_size=1, dtype=torch.float32)
    model.commit_target_features(kv_inc, feats[:, :6])
    model.commit_target_features(kv_inc, feats[:, 6:11])
    model.commit_target_features(kv_inc, feats[:, 11:15])
    out_inc = model.propose(anchor, kv_inc, temperature=0.0)

    assert kv_inc.seq_len == kv_full.seq_len == 15
    assert torch.allclose(kv_inc.f_rnn, kv_full.f_rnn, atol=1e-6)
    assert torch.allclose(out_inc.draft_logits, out_full.draft_logits, atol=1e-5)
    assert torch.equal(out_inc.draft_tokens, out_full.draft_tokens)


def test_sliding_window_local_vs_global_layers():
    cfg = _tiny_cfg(sliding_window_size=6, local_layer_ids=(0, 2))
    model = _tiny_model(cfg, seed=13)

    feats_a = torch.randn(1, 14, 4, cfg.hidden_size)
    feats_b = feats_a.clone()
    # Perturb positions 0..5, which are strictly BEFORE the sliding window [8..13] of length 6!
    feats_b[:, :6] = torch.randn(1, 6, 4, cfg.hidden_size) * 5.0

    kv_a = DSparkKVCache(cfg, max_ctx=64, batch_size=1, dtype=torch.float32)
    kv_b = DSparkKVCache(cfg, max_ctx=64, batch_size=1, dtype=torch.float32)
    model.commit_target_features(kv_a, feats_a)
    model.commit_target_features(kv_b, feats_b)

    # Local layers 0 and 2 must expose IDENTICAL windowed context KV
    for local_i in (0, 2):
        ka, va = kv_a.get_context(local_i)
        kb, vb = kv_b.get_context(local_i)
        assert ka.shape[1] == 6
        assert torch.allclose(ka, kb, atol=1e-6)
        assert torch.allclose(va, vb, atol=1e-6)

    # Global layer 1 sees full prefix (14 tokens) and MUST differ
    k1a, _ = kv_a.get_context(1)
    k1b, _ = kv_b.get_context(1)
    assert k1a.shape[1] == 14
    assert not torch.allclose(k1a, k1b)


def test_bidirectional_block_attention():
    cfg = _tiny_cfg()
    model = _tiny_model(cfg, seed=17)
    layer = model.layers[0]
    cos, sin = rope_cos_sin(64, cfg.head_dim, cfg.rope_theta)

    k_ctx = torch.randn(1, 4, cfg.num_key_value_heads, cfg.head_dim)
    v_ctx = torch.randn(1, 4, cfg.num_key_value_heads, cfg.head_dim)
    pos = torch.arange(4, 12)

    x1 = torch.randn(1, 8, cfg.hidden_size)
    x2 = x1.clone()
    # Change ONLY slot 7 (the last token in the draft block)
    x2[:, 7] += 3.0

    y1 = layer(x1, pos, k_ctx, v_ctx, cos, sin)
    y2 = layer(x2, pos, k_ctx, v_ctx, cos, sin)
    # In bidirectional block attention, slot 0 & slot 1 MUST attend to slot 7!
    assert (y1[:, 1] - y2[:, 1]).abs().max().item() > 1e-3


def test_markov_recurrence_depends_on_prev_tokens():
    cfg = _tiny_cfg()
    model = _tiny_model(cfg, seed=19)
    mh = model.markov_head

    dh = torch.randn(1, 7, cfg.hidden_size)
    f_rnn = torch.randn(1, cfg.hidden_size)
    ctx = mh.precompute_context(dh, f_rnn)

    s0 = torch.zeros(1, cfg.markov_rank)
    s1_a, lat1_a = mh.step(s0, torch.tensor([1]), ctx[:, 0])
    s1_b, lat1_b = mh.step(s0, torch.tensor([2]), ctx[:, 0])
    assert not torch.allclose(s1_a, s1_b)
    assert not torch.allclose(lat1_a, lat1_b)

    # Step 1 with same prev token but different carried state must differ
    s2_a, lat2_a = mh.step(s1_a, torch.tensor([5]), ctx[:, 1])
    s2_b, lat2_b = mh.step(s1_b, torch.tensor([5]), ctx[:, 1])
    assert not torch.allclose(s2_a, s2_b)
    assert not torch.allclose(lat2_a, lat2_b)


# =============================================================================
# 3. Speculative Verification & Full Rollback Parity
# =============================================================================


def test_verify_greedy_edge_cases():
    V = 32
    # Target wants [10, 20, 30, 40%32=8, 5, 6, 7, 9]
    want = [10, 20, 30, 8, 5, 6, 7, 9]
    target_logits = torch.full((8, V), -5.0)
    for j, tok in enumerate(want):
        target_logits[j, tok] = 10.0

    # 0 accepted
    r0 = verify_greedy([0, 20, 30, 8, 5, 6, 7], target_logits)
    assert r0.accepted == 0 and r0.bonus_token == 10 and r0.emitted_tokens == [10] and r0.commit_len == 1

    # 3 accepted
    r3 = verify_greedy([10, 20, 30, 99 % V, 5, 6, 7], target_logits)
    assert r3.accepted == 3 and r3.bonus_token == 8 and r3.emitted_tokens == [10, 20, 30, 8] and r3.commit_len == 4

    # All 7 accepted -> emits 8 tokens including bonus!
    r7 = verify_greedy([10, 20, 30, 8, 5, 6, 7], target_logits)
    assert r7.accepted == 7 and r7.bonus_token == 9 and r7.emitted_tokens == want and r7.commit_len == 8


def test_verify_rejection_sampling_lossless_distribution():
    """Verify rejection sampling: (1) p == q gives 100% acceptance, (2) arbitrary q reproduces p exactly."""
    V = 6
    gen = torch.Generator().manual_seed(42)
    p_logits = torch.tensor([[1.5, 0.5, -0.2, 2.0, -1.0, 0.1], [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]])
    p_true = torch.softmax(p_logits[0], dim=-1)

    # Case 1: identical draft & target -> always accepted!
    for _ in range(30):
        d_tok = int(torch.multinomial(p_true, 1, generator=gen).item())
        vr = verify_rejection_sampling([d_tok], p_logits[:1], p_logits, temperature=1.0, generator=gen)
        assert vr.accepted == 1

    # Case 2: mismatched draft q vs target p -> marginal distribution of first emitted token == p_true
    q_logits = torch.tensor([[-1.0, 2.5, 0.8, -0.5, 1.2, -0.3]])
    q_prob = torch.softmax(q_logits[0], dim=-1)
    counts = torch.zeros(V)
    n_trials = 6000
    for _ in range(n_trials):
        d_tok = int(torch.multinomial(q_prob, 1, generator=gen).item())
        vr = verify_rejection_sampling([d_tok], q_logits, p_logits, temperature=1.0, generator=gen)
        counts[vr.emitted_tokens[0]] += 1
    empirical = counts / n_trials
    assert torch.allclose(empirical, p_true, atol=0.025), f"empirical={empirical} vs true={p_true}"


class _MockStatefulTarget:
    """Deterministic stateful target model with BOTH a KV history AND a 4-tap sconv ring buffer,
    specifically testing exact rollback of both KV and sconv rings (just like Inkling 2 Mini!)."""

    def __init__(self, vocab: int, hidden: int, seed: int = 123) -> None:
        g = torch.Generator().manual_seed(seed)
        self.vocab = vocab
        self.hidden = hidden
        self.emb = torch.randn((vocab, hidden), generator=g) * 0.4
        self.sconv_w = torch.randn((4, hidden), generator=g) * 0.2
        self.proj = torch.randn((hidden, hidden), generator=g) * (1.0 / math.sqrt(hidden))
        self.head = torch.randn((vocab, hidden), generator=g) * 0.3
        self.tap_proj = torch.randn((4, hidden, hidden), generator=g) * (1.0 / math.sqrt(hidden))
        self.reset()

    def reset(self) -> None:
        self.committed_tokens: list[int] = []
        self.kv_sum = torch.zeros(self.hidden)
        self.sconv_ring = torch.zeros(4, self.hidden)  # circular 4-tap ring like Inkling 2 Mini!
        self._pending_snapshots: list[tuple[int, torch.Tensor, torch.Tensor]] = []

    def _step_one(self, tok: int, pos: int, kv_sum: torch.Tensor, ring: torch.Tensor):
        x = self.emb[tok]
        new_ring = ring.clone()
        new_ring[pos & 3] = x
        conv = x * (self.sconv_w[0] + 1.0)
        for k in (1, 2, 3):
            conv = conv + ring[(pos + 4 - k) & 3] * self.sconv_w[k]
        new_kv_sum = kv_sum + conv
        h = torch.tanh(new_kv_sum @ self.proj / math.sqrt(pos + 1))
        logits = softcap_logits(h @ self.head.T, 30.0)
        taps = torch.stack([h @ self.tap_proj[t] for t in range(4)], dim=0)  # [4, H]
        return logits, taps, new_kv_sum, new_ring

    def prefill(self, prompt_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        taps_list = []
        last_logits = None
        for tok in prompt_ids:
            pos = len(self.committed_tokens)
            last_logits, taps, self.kv_sum, self.sconv_ring = self._step_one(tok, pos, self.kv_sum, self.sconv_ring)
            self.committed_tokens.append(tok)
            taps_list.append(taps)
        assert last_logits is not None
        return last_logits, torch.stack(taps_list, dim=0)

    def verify_block(self, block_tokens: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        kv_cur = self.kv_sum.clone()
        ring_cur = self.sconv_ring.clone()
        base_pos = len(self.committed_tokens)
        logits_list, taps_list = [], []
        self._pending_snapshots = []
        for offset, tok in enumerate(block_tokens):
            logits, taps, kv_cur, ring_cur = self._step_one(tok, base_pos + offset, kv_cur, ring_cur)
            logits_list.append(logits)
            taps_list.append(taps)
            self._pending_snapshots.append((tok, kv_cur.clone(), ring_cur.clone()))
        return torch.stack(logits_list, dim=0), torch.stack(taps_list, dim=0)

    def commit(self, commit_len: int) -> None:
        assert 1 <= commit_len <= len(self._pending_snapshots)
        for k in range(commit_len):
            self.committed_tokens.append(self._pending_snapshots[k][0])
        _, self.kv_sum, self.sconv_ring = self._pending_snapshots[commit_len - 1]
        self._pending_snapshots = []

    def generate_autoregressive(self, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
        self.reset()
        logits, _ = self.prefill(prompt_ids)
        out = [int(logits.argmax().item())]
        while len(out) < max_new_tokens:
            logits, _ = self.verify_block([out[-1]])
            self.commit(1)
            out.append(int(logits[0].argmax().item()))
        return out


class _OraclePartialDrafter(DSparkMTP):
    """Wraps DSparkMTP but injects controlled match counts (0, 3, 7) to stress-test rollback paths."""

    def __init__(self, base: DSparkMTP, oracle_target: _MockStatefulTarget, match_schedule: list[int]):
        super().__init__(base.cfg, max_rope_len=128)
        self.load_state_dict(base.state_dict())
        self.attach_target_weights(base.embed_weight, base.embed_norm_weight, base.lm_head_weight)
        self._oracle = oracle_target
        self._schedule = match_schedule
        self._call = 0

    @torch.no_grad()
    def propose(self, anchor_tokens, kv_cache, *, temperature=0.0, generator=None):
        res = super().propose(anchor_tokens, kv_cache, temperature=temperature, generator=generator)
        # Override draft tokens using oracle ground truth for first `k` positions, corrupting position `k`.
        k = self._schedule[self._call % len(self._schedule)]
        self._call += 1
        # Peek oracle continuation from current committed state
        kv_s = self._oracle.kv_sum.clone()
        ring_s = self._oracle.sconv_ring.clone()
        pos = len(self._oracle.committed_tokens)
        tok = int(anchor_tokens[0].item())
        oracle_draft = []
        for step in range(self.cfg.gamma):
            logits, _, kv_s, ring_s = self._oracle._step_one(tok, pos + step, kv_s, ring_s)
            nxt = int(logits.argmax().item())
            if step == k:
                nxt = (nxt + 1) % self.cfg.unpadded_vocab_size  # force mismatch at exact position k
            oracle_draft.append(nxt)
            tok = nxt
        dt = torch.tensor([oracle_draft], dtype=torch.long)
        vt = torch.cat([anchor_tokens.long().unsqueeze(1), dt], dim=1)
        return type(res)(dt, res.draft_logits, vt, res.draft_hidden)


@pytest.mark.parametrize("schedule", [[0], [7], [0, 3, 7, 1, 5, 2, 6, 4]])
def test_speculative_generate_exact_parity_with_autoregressive(schedule):
    cfg = _tiny_cfg()
    target = _MockStatefulTarget(cfg.unpadded_vocab_size, cfg.hidden_size, seed=77)
    prompt = [5, 12, 33, 41, 7, 9, 18]
    max_new = 32

    ar_tokens = target.generate_autoregressive(prompt, max_new)

    # 1. Exact parity with standard random-weight DSparkMTP (mostly 0..1 accepted)
    base_drafter = _tiny_model(cfg, seed=21)
    stats_rand = speculative_generate(target, base_drafter, prompt, max_new, eos_token_id=None, temperature=0.0)
    assert stats_rand.tokens == ar_tokens

    # 2. Exact parity across 0-accept, 7-accept (full block), and mixed accept/rollback schedules
    oracle_drafter = _OraclePartialDrafter(base_drafter, target, schedule)
    stats_sched = speculative_generate(target, oracle_drafter, prompt, max_new, eos_token_id=None, temperature=0.0)
    assert stats_sched.tokens == ar_tokens
    if schedule == [7]:
        assert all(a == 7 for a in stats_sched.accepted_per_step[:-1])
    elif schedule == [0]:
        assert all(a == 0 for a in stats_sched.accepted_per_step)


# =============================================================================
# 4. Real Checkpoint Weight Loading & Smoke Test (Offline, No Hardware Needed)
# =============================================================================


@pytest.mark.skipif(not (DEFAULT_WEIGHTS / "nvfp4/mtp.safetensors").exists(), reason="Inkling 2 Mini weights not present")
def test_real_inkling2_mtp_checkpoint_load_and_forward():
    cfg = DSparkConfig.from_model_config(DEFAULT_WEIGHTS / "nvfp4/config.json")
    assert cfg.hidden_size == 2304
    assert cfg.num_hidden_layers == 3
    assert cfg.num_attention_heads == 24
    assert cfg.num_key_value_heads == 8
    assert cfg.head_dim == 128
    assert cfg.intermediate_size == 9216
    assert cfg.local_layer_ids == (0, 2)
    assert cfg.sliding_window_size == 1024
    assert cfg.block_size == 8
    assert cfg.markov_rank == 256
    assert cfg.markov_head_type == "rnn_hidden"
    assert cfg.target_layer_ids == (5, 23, 41, 48)
    assert cfg.vocab_size == 201024
    assert cfg.unpadded_vocab_size == 200058
    assert cfg.final_logit_softcapping == 30.0

    # Verify all 54 tensors load strictly with exact shapes
    with safe_open(str(DEFAULT_WEIGHTS / "nvfp4/mtp.safetensors"), framework="pt") as f:
        assert len(f.keys()) == 54

    model = DSparkMTP.from_pretrained(DEFAULT_WEIGHTS, dtype=torch.bfloat16, device="cpu", max_rope_len=128)
    assert torch.allclose(model.fuse_alpha.sum(dim=-1), torch.ones(4), atol=1e-5)

    kv = DSparkKVCache(cfg, max_ctx=32, batch_size=1, dtype=torch.bfloat16)
    torch.manual_seed(0)
    fake_taps = torch.randn(1, 6, 4, cfg.hidden_size, dtype=torch.bfloat16)
    model.commit_target_features(kv, fake_taps)
    res = model.propose(torch.tensor([100]), kv, temperature=0.0)
    assert res.draft_tokens.shape == (1, 7)
    assert res.draft_logits.shape == (1, 7, cfg.unpadded_vocab_size)
    assert torch.isfinite(res.draft_logits).all()
    assert res.draft_logits.abs().max().item() <= cfg.final_logit_softcapping + 1e-4


# =============================================================================
# 5. Blackhole tinybh Offline Trace & Compile Checks (TP=1, TP=2 BF16 & BFP8)
# =============================================================================


def _assert_bh_offline_compile(tp: int, bfp8_dense: bool) -> None:
    info = check_bh_offline(tp=tp, max_ctx=1024, bfp8_dense=bfp8_dense)
    assert info["verify_launches"] > 0
    assert info["commit_draft_launches"] > 0
    assert info["peak_verify_l1"] <= info["l1_floor"], f"verify L1 overflow: {info}"
    assert info["peak_commit_draft_l1"] <= info["l1_floor"], f"commit+draft L1 overflow: {info}"


def test_bh_offline_compile_tp2_bf16():
    _assert_bh_offline_compile(tp=2, bfp8_dense=False)


def test_bh_offline_compile_tp2_bfp8():
    _assert_bh_offline_compile(tp=2, bfp8_dense=True)


def test_bh_offline_compile_tp1_bf16():
    _assert_bh_offline_compile(tp=1, bfp8_dense=False)


# =============================================================================
# 6. unittest.TestCase Discovery Wrapper (python3 -m unittest discover ...)
# =============================================================================


class TestDSpark(unittest.TestCase):
    def test_rmsnorm_and_mix_rmsnorm(self):
        test_rmsnorm_and_mix_rmsnorm()

    def test_rope_neox_norm_and_relative_invariance(self):
        test_rope_neox_norm_and_relative_invariance()

    def test_markov_gate_exact_equations(self):
        test_markov_gate_exact_equations()

    def test_softcap_and_attn_res_mix(self):
        test_softcap_and_attn_res_mix()

    def test_dspark_forward_and_folded_lm_head_equivalence(self):
        test_dspark_forward_and_folded_lm_head_equivalence()

    def test_incremental_kv_commit_matches_full_commit(self):
        test_incremental_kv_commit_matches_full_commit()

    def test_sliding_window_local_vs_global_layers(self):
        test_sliding_window_local_vs_global_layers()

    def test_bidirectional_block_attention(self):
        test_bidirectional_block_attention()

    def test_markov_recurrence_depends_on_prev_tokens(self):
        test_markov_recurrence_depends_on_prev_tokens()

    def test_verify_greedy_edge_cases(self):
        test_verify_greedy_edge_cases()

    def test_verify_rejection_sampling_lossless_distribution(self):
        test_verify_rejection_sampling_lossless_distribution()

    def test_speculative_generate_exact_parity_all_schedules(self):
        for sched in ([0], [7], [0, 3, 7, 1, 5, 2, 6, 4]):
            test_speculative_generate_exact_parity_with_autoregressive(sched)

    def test_real_checkpoint_if_present(self):
        if not (DEFAULT_WEIGHTS / "nvfp4/mtp.safetensors").exists():
            self.skipTest("Inkling 2 Mini weights not present")
        test_real_inkling2_mtp_checkpoint_load_and_forward()

    def test_bh_offline_compile_tp2_bf16(self):
        test_bh_offline_compile_tp2_bf16()

    def test_bh_offline_compile_tp2_bfp8(self):
        test_bh_offline_compile_tp2_bfp8()

    def test_bh_offline_compile_tp1_bf16(self):
        test_bh_offline_compile_tp1_bf16()


if __name__ == "__main__":
    unittest.main()
