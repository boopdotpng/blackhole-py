// Full on-chip RV64GCV token sampler matching infserver/sampler.py semantics:
// NaN->-inf, repetition/presence/frequency penalties, logit_bias, greedy fast-path,
// top-k, float64 temperature+softmax, top-p (nucleus), min-p, and SplitMix64 RNG.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include "abi.hpp"

struct [[gnu::may_alias]] SampleArgs {
  u64 logits_addr;       // shard 0 DRAM (hi>>31) or Host/DDR logits
  u64 logits_addr1;      // optional shard 1 logits (0 = single contiguous buffer)
  u64 history_addr;      // Host/DDR u32 token history array (0 = none)
  u64 bias_addr;         // Host/DDR array of {u32 tok, float bias} (0 = none)
  u64 rng_seed;          // RNG seed or uniform u64 in [0, 2^53) if (mode & SAMPLE_RAW_U01)
  u32 vocab_size;        // total valid logits (<= X280_MAX_VOCAB)
  u32 split_vocab;       // shard 0 element count when logits_addr1 != 0
  u32 mode;              // bit 0: f32, bit 1: raw u01, bits [16:8]: face_stride (0 or 16..256)
  u32 top_k;             // 0 = disabled
  u32 history_len;
  u32 bias_len;          // number of {u32 tok, float bias} pairs at bias_addr
  float temperature;     // <=0 -> greedy
  float top_p;           // (0, 1], 1.0 = disabled
  float min_p;           // [0, 1], 0.0 = disabled
  float rep_penalty;     // 1.0 = disabled
  float pres_penalty;    // 0.0 = disabled
  float freq_penalty;    // 0.0 = disabled
};

namespace x280_sample {

// Approximate exp(x) via Cody-Waite range reduction + degree-7 minimax polynomial (no libm).
static inline double fast_exp(double x) {
  if (x < -709.0) return 0.0;
  if (x > 709.0) return __builtin_huge_val();
  constexpr double INV_LN2 = 1.44269504088896340736;
  constexpr double LN2_HI  = 0.69314718036912381649;
  constexpr double LN2_LO  = 1.90821492927058770002e-10;
  double kf = __builtin_floor(x * INV_LN2 + 0.5);
  int64_t k = static_cast<int64_t>(kf);
  double r = (x - kf * LN2_HI) - kf * LN2_LO;
  double p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666666 +
             r * (0.041666666666666664 + r * (0.008333333333333333 +
             r * (0.001388888888888889 + r * 0.0001984126984126984))))));
  // Multiply by 2^k via IEEE-754 exponent bits
  if (k < -1022) return 0.0;
  if (k > 1023) return __builtin_huge_val();
  union { double d; u64 u; } scale;
  scale.u = static_cast<u64>(k + 1023) << 52;
  return p * scale.d;
}

static inline bool is_nan_f(float f) { return f != f; }
static inline bool is_nan_d(double d) { return d != d; }
static inline bool is_posinf_d(double d) { return d == __builtin_huge_val(); }
static inline bool is_finite_d(double d) { return !is_nan_d(d) && d != __builtin_huge_val() && d != -__builtin_huge_val(); }

static inline float bf16_to_f32(u16 b) {
  union { u32 u; float f; } v;
  v.u = static_cast<u32>(b) << 16;
  return v.f;
}

// Workspace in X280 coherent local DDR (at X280_DDR_BASE + 0x100000, 1 MiB)
// Supports vocab up to 262,144 tokens (262144 * 4B = 1 MiB logits + candidates).
struct SampleWorkspace {
  float logits[X280_MAX_VOCAB];       // 1 MiB sanitized float32 logits (cached in L2/L3!)
  u32   idx[X280_MAX_VOCAB];          // 1 MiB candidate indices
  double probs[X280_MAX_VOCAB];       // 2 MiB float64 probabilities (only top-k or active used)
  u32   hist_tmp[65536];         // 256 KiB history sort buffer
  // Per-hart parallel reduction scratch (up to 4 harts on cluster 0)
  volatile float  h_max[4];
  volatile u32    h_argmax[4];
  volatile double h_sum[4];
  volatile double h_hot_sum[4];
  volatile u32    h_hot_n[4];
};

static inline double splitmix_u01(u64 seed) {
  u64 z = seed + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0); // [0, 1)
}

// Intro-heapsort helper for (prob desc, idx asc) deterministic ordering
static inline bool cand_better(double pa, u32 ia, double pb, u32 ib) {
  return (pa > pb) || (pa == pb && ia < ib);
}

static void sort_candidates(double *probs, u32 *idx, u32 n) {
  // Heapsort (O(n log n) worst-case, zero recursion stack risk)
  // Build min-heap (worst element at root so pop puts best elements first)
  auto worse = [&](u32 a, u32 b) { return cand_better(probs[b], idx[b], probs[a], idx[a]); };
  auto swap_el = [&](u32 a, u32 b) {
    double tp = probs[a]; probs[a] = probs[b]; probs[b] = tp;
    u32 ti = idx[a]; idx[a] = idx[b]; idx[b] = ti;
  };
  auto sift = [&](u32 root, u32 end) {
    for (;;) {
      u32 l = 2 * root + 1;
      if (l >= end) break;
      u32 best = l;
      if (l + 1 < end && worse(l + 1, l)) best = l + 1;
      if (!worse(best, root)) break;
      swap_el(root, best);
      root = best;
    }
  };
  for (u32 i = n / 2; i > 0; i--) sift(i - 1, n);
  for (u32 end = n; end > 1; end--) {
    swap_el(0, end - 1);
    sift(0, end - 1);
  }
}

// Min-heap of size K for O(V log K) top-k selection with deterministic lowest-index tie-break!
static u32 select_topk(const float *logits, u32 n, u32 k, u32 *out_idx, double *out_vals) {
  // Heap stores the K largest elements; root is the SMALLEST (worst) of the K.
  auto root_better = [&](u32 a, u32 b) {
    float va = logits[out_idx[a]], vb = logits[out_idx[b]];
    return (va < vb) || (va == vb && out_idx[a] > out_idx[b]);
  };
  auto sift = [&](u32 i) {
    for (;;) {
      u32 l = 2 * i + 1;
      if (l >= k) break;
      u32 m = (l + 1 < k && root_better(l + 1, l)) ? l + 1 : l;
      if (!root_better(m, i)) break;
      u32 t = out_idx[i]; out_idx[i] = out_idx[m]; out_idx[m] = t;
      i = m;
    }
  };
  for (u32 i = 0; i < k; i++) out_idx[i] = i;
  for (u32 i = k / 2; i > 0; i--) sift(i - 1);
  float rv = logits[out_idx[0]];
  u32 i = k;
#ifdef __riscv_vector
  for (; i + 16u <= n; i += 16u) {
    float blk_max;
    __asm__ volatile(
      "vsetvli zero, %1, e32, m1, ta, ma\n"
      "vle32.v v0, (%2)\n"
      "vfmv.s.f v1, %3\n"
      "vfredmax.vs v1, v0, v1\n"
      "vfmv.f.s %0, v1\n"
      : "=f"(blk_max) : "r"(16), "r"(logits + i), "f"(rv) : "memory", "v0", "v1"
    );
    if (blk_max > rv) {
      for (u32 j = i; j < i + 16u; j++) {
        if (logits[j] > rv) { out_idx[0] = j; sift(0); rv = logits[out_idx[0]]; }
      }
    }
  }
#endif
  for (; i < n; i++) {
    if (logits[i] > rv) {
      out_idx[0] = i;
      sift(0);
      rv = logits[out_idx[0]];
    }
  }
  for (u32 i = 0; i < k; i++) out_vals[i] = static_cast<double>(logits[out_idx[i]]);
  return k;
}

static void sort_u32(u32 *a, u32 n) {
  auto sift = [&](u32 r, u32 end) {
    for (;;) {
      u32 l = 2 * r + 1;
      if (l >= end) break;
      u32 m = (l + 1 < end && a[l + 1] > a[l]) ? l + 1 : l;
      if (a[m] <= a[r]) break;
      u32 t = a[r]; a[r] = a[m]; a[m] = t;
      r = m;
    }
  };
  for (u32 i = n / 2; i > 0; i--) sift(i - 1, n);
  for (u32 end = n; end > 1; end--) {
    u32 t = a[0]; a[0] = a[end - 1]; a[end - 1] = t;
    sift(0, end - 1);
  }
}

static void apply_penalties(const SampleArgs &a, SampleWorkspace *ws) {
  u32 hlen = a.history_len, n = a.vocab_size;
  sort_u32(ws->hist_tmp, hlen);
  for (u32 i = 0; i < hlen; ) {
    u32 tok = ws->hist_tmp[i];
    u32 cnt = 1;
    while (i + cnt < hlen && ws->hist_tmp[i + cnt] == tok) cnt++;
    i += cnt;
    if (tok < n) {
      double v = static_cast<double>(ws->logits[tok]);
      if (a.rep_penalty != 1.0f) {
        double rp = static_cast<double>(a.rep_penalty);
        v = (v > 0.0) ? (v / rp) : (v * rp);
      }
      if (a.pres_penalty != 0.0f) v -= static_cast<double>(a.pres_penalty);
      if (a.freq_penalty != 0.0f) v -= static_cast<double>(a.freq_penalty) * static_cast<double>(cnt);
      ws->logits[tok] = static_cast<float>(v);
    }
  }
}

static inline void exp_slice(const float *logits, double *probs, u32 lo, u32 hi,
                             double mx, double inv_t, double cut_log, bool try_fast,
                             double &out_sum, double &out_hot_sum, u32 &out_hot_n) {
  double sum = 0.0, hot_sum = 0.0;
  u32 hot_n = 0;
  for (u32 i = lo; i < hi; i++) {
    double z = (static_cast<double>(logits[i]) - mx) * inv_t;
    double e = (z < -40.0) ? 0.0 : fast_exp(z);
    probs[i] = e;
    sum += e;
    if (try_fast && z >= cut_log) { hot_sum += e; hot_n++; }
  }
  out_sum = sum; out_hot_sum = hot_sum; out_hot_n = hot_n;
}

// Run full sampling on ws->logits[0..V-1] (already populated and NaN-sanitized).
// `par_argmax` and `par_exp` run parallel reductions across C0's 4 harts; returns sampled token_id.
static u32 run_sample(const SampleArgs &a, SampleWorkspace *ws,
                      u32 (*par_argmax)(const float *, u32),
                      void (*par_exp)(const float *, double *, u32, double, double, double, bool, double &, double &, u32 &)) {
  const u32 n = a.vocab_size;
  if (n == 0) return 0;

  // 2. Greedy fast-path (temperature <= 0 or top_k == 1 or top_p <= 0)
  if (a.temperature <= 0.0f || a.top_k == 1u || a.top_p <= 0.0f) {
    return par_argmax(ws->logits, n);
  }

  // 3. Top-k filter (or full vocab without copying idx/probs upfront)
  u32 k = (a.top_k > 0u && a.top_k < n) ? a.top_k : 0u;
  u32 m = k ? select_topk(ws->logits, n, k, ws->idx, ws->probs) : n;
  bool idx_dense = (k == 0u);

  // 4. Numerically stable temperature scaling + softmax in float64
  double mx = idx_dense ? static_cast<double>(ws->logits[par_argmax(ws->logits, n)]) : ws->probs[0];
  if (!idx_dense) for (u32 i = 1; i < m; i++) if (ws->probs[i] > mx) mx = ws->probs[i];

  if (is_posinf_d(mx)) {
    double sum = 0.0;
    for (u32 i = 0; i < m; i++) {
      if (idx_dense) ws->idx[i] = i;
      double v = idx_dense ? static_cast<double>(ws->logits[i]) : ws->probs[i];
      ws->probs[i] = is_posinf_d(v) ? 1.0 : 0.0;
      sum += ws->probs[i];
    }
    for (u32 i = 0; i < m; i++) ws->probs[i] /= sum;
  } else if (!is_finite_d(mx)) {
    return idx_dense ? 0u : ws->idx[0];
  } else {
    double inv_t = 1.0 / static_cast<double>(a.temperature);
    double sum = 0.0, hot_sum = 0.0;
    u32 hot_n = 0;
    bool try_fast = (idx_dense && m > 2048u && (a.top_p < 1.0f || a.min_p > 0.0f));
    double cut_log = (try_fast && a.min_p > 0.0f && a.top_p >= 1.0f) ? -40.0 : -9.210340371976184;
    if (idx_dense) {
      par_exp(ws->logits, ws->probs, m, mx, inv_t, cut_log, try_fast, sum, hot_sum, hot_n);
    } else {
      for (u32 i = 0; i < m; i++) {
        double z = (ws->probs[i] - mx) * inv_t;
        double e = (z < -40.0) ? 0.0 : fast_exp(z);
        ws->probs[i] = e;
        sum += e;
      }
    }
    if (!is_finite_d(sum) || sum <= 0.0) {
      if (idx_dense) return par_argmax(ws->logits, n);
      u32 best = 0;
      for (u32 i = 1; i < m; i++) if (ws->logits[ws->idx[i]] > ws->logits[ws->idx[best]]) best = i;
      return ws->idx[best];
    }
    double inv_sum = 1.0 / sum;
    // Exact fast compaction: if hot_sum / sum >= top_p (or top_p == 1.0 and min_p filter),
    // every dropped token has strictly smaller prob than EVERY hot token, so dropping them is 100% EXACT!
    if (try_fast && hot_n > 0u && hot_n < m / 4u && (a.top_p >= 1.0f || hot_sum * inv_sum >= static_cast<double>(a.top_p))) {
      double min_e = (a.top_p >= 1.0f && a.min_p > 0.0f) ? static_cast<double>(a.min_p) : 1e-4;
      u32 w = 0;
      for (u32 i = 0; i < m; i++) {
        if (ws->probs[i] >= min_e) {
          ws->probs[w] = ws->probs[i] * inv_sum;
          ws->idx[w] = i;
          w++;
        }
      }
      if (w > 0u) m = w;
      else { for (u32 i = 0; i < m; i++) { ws->idx[i] = i; ws->probs[i] *= inv_sum; } }
    } else {
      for (u32 i = 0; i < m; i++) {
        if (idx_dense) ws->idx[i] = i;
        ws->probs[i] *= inv_sum;
      }
    }
  }

  // 5. Top-p (nucleus) filter using shifted cumulative probability
  if (a.top_p < 1.0f) {
    sort_candidates(ws->probs, ws->idx, m);
    double csum = 0.0;
    u32 keep = 1;
    double tp = static_cast<double>(a.top_p);
    for (u32 i = 0; i < m; i++) {
      if (i > 0 && csum >= tp) break;
      csum += ws->probs[i];
      keep = i + 1;
    }
    m = keep;
  }

  // 6. Min-p filter
  if (a.min_p > 0.0f) {
    double pmax = ws->probs[0];
    for (u32 i = 1; i < m; i++) if (ws->probs[i] > pmax) pmax = ws->probs[i];
    double thresh = static_cast<double>(a.min_p) * pmax;
    u32 w = 0;
    for (u32 i = 0; i < m; i++) {
      if (ws->probs[i] >= thresh) {
        ws->probs[w] = ws->probs[i];
        ws->idx[w] = ws->idx[i];
        w++;
      }
    }
    if (w > 0) m = w;
    else m = 1;
  }

  // 7. Final float64 renormalization + categorical sample
  double total = 0.0;
  for (u32 i = 0; i < m; i++) {
    if (ws->probs[i] < 0.0) ws->probs[i] = 0.0;
    total += ws->probs[i];
  }
  if (!is_finite_d(total) || total <= 0.0 || m == 1) return ws->idx[0];

  double u = (a.mode & SAMPLE_RAW_U01)
    ? (static_cast<double>(a.rng_seed) * (1.0 / 9007199254740992.0))
    : splitmix_u01(a.rng_seed);
  double target = u * total;
  double acc = 0.0;
  for (u32 i = 0; i < m; i++) {
    acc += ws->probs[i];
    if (acc > target) return ws->idx[i];
  }
  return ws->idx[m - 1];
}

}  // namespace x280_sample
