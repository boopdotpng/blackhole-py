// Full on-chip RV64GCV token sampler matching infserver/sampler.py semantics.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include "abi.hpp"

struct [[gnu::may_alias]] SampleArgs {
  u64 logits_addr, logits_addr1, history_addr, bias_addr, rng_seed;
  u32 vocab_size, split_vocab, mode, top_k, history_len, bias_len;
  float temperature, top_p, min_p, rep_penalty, pres_penalty, freq_penalty;
};

namespace x280_sample {

static inline double fast_exp(double x) {
  if (x < -709.0) return 0.0;
  if (x > 709.0) return __builtin_huge_val();
  double kf = __builtin_floor(x * 1.44269504088896340736 + 0.5);
  int64_t k = static_cast<int64_t>(kf);
  if (k < -1022) return 0.0;
  if (k > 1023) return __builtin_huge_val();
  double r = (x - kf * 0.69314718036912381649) - kf * 1.90821492927058770002e-10;
  double p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666666 + r * (0.041666666666666664 +
             r * (0.008333333333333333 + r * (0.001388888888888889 + r * 0.0001984126984126984))))));
  union { double d; u64 u; } scale = { .u = static_cast<u64>(k + 1023) << 52 };
  return p * scale.d;
}

static inline bool is_posinf_d(double d) { return d == __builtin_huge_val(); }
static inline bool is_finite_d(double d) { return d == d && d != __builtin_huge_val() && d != -__builtin_huge_val(); }
static inline float bf16_to_f32(u16 b) { union { u32 u; float f; } v = { .u = static_cast<u32>(b) << 16 }; return v.f; }

#ifdef __riscv_vector
static inline float rvv_max16(const float *p, float init) {
  float out;
  __asm__ volatile("vsetvli zero, %1, e32, m1, ta, ma\n vle32.v v0, (%2)\n vfmv.s.f v1, %3\n vfredmax.vs v1, v0, v1\n vfmv.f.s %0, v1\n"
                   : "=f"(out) : "r"(16), "r"(p), "f"(init) : "memory", "v0", "v1");
  return out;
}
#endif

struct SampleWorkspace {
  float logits[X280_MAX_VOCAB];
  u32 idx[X280_MAX_VOCAB];
  double probs[X280_MAX_VOCAB];
  u32 hist_tmp[65536];
  volatile float h_max[4];
  volatile u32 h_argmax[4];
  volatile double h_sum[4], h_hot_sum[4];
  volatile u32 h_hot_n[4];
};

static inline double splitmix_u01(u64 seed) {
  u64 z = seed + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return static_cast<double>((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
}

// Generic heap sift-down & heapsort (zero recursion stack risk).
static inline void sift_down(u32 root, u32 end, auto worse, auto swap_el) {
  for (u32 l; (l = 2 * root + 1) < end; ) {
    u32 best = (l + 1 < end && worse(l + 1, l)) ? l + 1 : l;
    if (!worse(best, root)) break;
    swap_el(root, best);
    root = best;
  }
}

static inline void heapsort(u32 n, auto worse, auto swap_el) {
  for (u32 i = n / 2; i > 0; i--) sift_down(i - 1, n, worse, swap_el);
  for (u32 end = n; end > 1; end--) { swap_el(0, end - 1); sift_down(0, end - 1, worse, swap_el); }
}

static u32 select_topk(const float *logits, u32 n, u32 k, u32 *out_idx, double *out_vals) {
  auto worse = [&](u32 a, u32 b) {
    float va = logits[out_idx[a]], vb = logits[out_idx[b]];
    return (va < vb) || (va == vb && out_idx[a] > out_idx[b]);
  };
  auto swap_el = [&](u32 a, u32 b) { u32 t = out_idx[a]; out_idx[a] = out_idx[b]; out_idx[b] = t; };
  for (u32 i = 0; i < k; i++) out_idx[i] = i;
  for (u32 i = k / 2; i > 0; i--) sift_down(i - 1, k, worse, swap_el);
  float rv = logits[out_idx[0]];
  u32 i = k;
#ifdef __riscv_vector
  for (; i + 16u <= n; i += 16u)
    if (rvv_max16(logits + i, rv) > rv)
      for (u32 j = i; j < i + 16u; j++) if (logits[j] > rv) { out_idx[0] = j; sift_down(0, k, worse, swap_el); rv = logits[out_idx[0]]; }
#endif
  for (; i < n; i++) if (logits[i] > rv) { out_idx[0] = i; sift_down(0, k, worse, swap_el); rv = logits[out_idx[0]]; }
  for (u32 j = 0; j < k; j++) out_vals[j] = static_cast<double>(logits[out_idx[j]]);
  return k;
}

static void apply_penalties(const SampleArgs &a, SampleWorkspace *ws) {
  u32 hlen = a.history_len, n = a.vocab_size, *h = ws->hist_tmp;
  heapsort(hlen, [&](u32 i, u32 j) { return h[i] > h[j]; }, [&](u32 i, u32 j) { u32 t = h[i]; h[i] = h[j]; h[j] = t; });
  for (u32 i = 0, cnt; i < hlen; i += cnt) {
    u32 tok = h[i];
    for (cnt = 1; i + cnt < hlen && h[i + cnt] == tok; cnt++) {}
    if (tok < n) {
      double v = static_cast<double>(ws->logits[tok]);
      if (a.rep_penalty != 1.0f) { double rp = static_cast<double>(a.rep_penalty); v = (v > 0.0) ? (v / rp) : (v * rp); }
      if (a.pres_penalty != 0.0f) v -= static_cast<double>(a.pres_penalty);
      if (a.freq_penalty != 0.0f) v -= static_cast<double>(a.freq_penalty) * static_cast<double>(cnt);
      ws->logits[tok] = static_cast<float>(v);
    }
  }
}

static inline void exp_slice(const float *logits, double *probs, u32 lo, u32 hi, double mx, double inv_t,
                             double cut_log, bool try_fast, double &out_sum, double &out_hot_sum, u32 &out_hot_n) {
  double sum = 0.0, hot_sum = 0.0;
  u32 hot_n = 0;
  for (u32 i = lo; i < hi; i++) {
    double z = (static_cast<double>(logits[i]) - mx) * inv_t, e = (z < -40.0) ? 0.0 : fast_exp(z);
    probs[i] = e; sum += e;
    if (try_fast && z >= cut_log) { hot_sum += e; hot_n++; }
  }
  out_sum = sum; out_hot_sum = hot_sum; out_hot_n = hot_n;
}

static u32 run_sample(const SampleArgs &a, SampleWorkspace *ws, u32 (*par_argmax)(const float *, u32),
                      void (*par_exp)(const float *, double *, u32, double, double, double, bool, double &, double &, u32 &)) {
  const u32 n = a.vocab_size;
  if (!n) return 0;
  if (a.temperature <= 0.0f || a.top_k == 1u || a.top_p <= 0.0f) return par_argmax(ws->logits, n);

  u32 k = (a.top_k > 0u && a.top_k < n) ? a.top_k : 0u, m = k ? select_topk(ws->logits, n, k, ws->idx, ws->probs) : n;
  bool idx_dense = (k == 0u);
  double mx = idx_dense ? static_cast<double>(ws->logits[par_argmax(ws->logits, n)]) : ws->probs[0];
  if (!idx_dense) for (u32 i = 1; i < m; i++) if (ws->probs[i] > mx) mx = ws->probs[i];

  if (is_posinf_d(mx)) {
    double sum = 0.0;
    for (u32 i = 0; i < m; i++) {
      if (idx_dense) ws->idx[i] = i;
      sum += (ws->probs[i] = is_posinf_d(idx_dense ? static_cast<double>(ws->logits[i]) : ws->probs[i]) ? 1.0 : 0.0);
    }
    for (u32 i = 0; i < m; i++) ws->probs[i] /= sum;
  } else if (!is_finite_d(mx)) {
    return idx_dense ? 0u : ws->idx[0];
  } else {
    double inv_t = 1.0 / static_cast<double>(a.temperature), sum = 0.0, hot_sum = 0.0;
    u32 hot_n = 0;
    bool try_fast = idx_dense && m > 2048u && (a.top_p < 1.0f || a.min_p > 0.0f);
    double cut_log = (try_fast && a.min_p > 0.0f && a.top_p >= 1.0f) ? -40.0 : -9.210340371976184;
    if (idx_dense) par_exp(ws->logits, ws->probs, m, mx, inv_t, cut_log, try_fast, sum, hot_sum, hot_n);
    else for (u32 i = 0; i < m; i++) { double z = (ws->probs[i] - mx) * inv_t; sum += (ws->probs[i] = (z < -40.0) ? 0.0 : fast_exp(z)); }
    if (!is_finite_d(sum) || sum <= 0.0) {
      if (idx_dense) return par_argmax(ws->logits, n);
      u32 best = 0;
      for (u32 i = 1; i < m; i++) if (ws->logits[ws->idx[i]] > ws->logits[ws->idx[best]]) best = i;
      return ws->idx[best];
    }
    double inv_sum = 1.0 / sum;
    u32 w = 0;
    if (try_fast && hot_n > 0u && hot_n < m / 4u && (a.top_p >= 1.0f || hot_sum * inv_sum >= static_cast<double>(a.top_p))) {
      double min_e = (a.top_p >= 1.0f && a.min_p > 0.0f) ? static_cast<double>(a.min_p) : 1e-4;
      for (u32 i = 0; i < m; i++) if (ws->probs[i] >= min_e) { ws->probs[w] = ws->probs[i] * inv_sum; ws->idx[w++] = i; }
    }
    if (w > 0u) m = w;
    else for (u32 i = 0; i < m; i++) { if (idx_dense) ws->idx[i] = i; ws->probs[i] *= inv_sum; }
  }

  if (a.top_p < 1.0f) {
    heapsort(m,
      [&](u32 x, u32 y) { return (ws->probs[y] > ws->probs[x]) || (ws->probs[y] == ws->probs[x] && ws->idx[y] < ws->idx[x]); },
      [&](u32 x, u32 y) { double tp = ws->probs[x]; ws->probs[x] = ws->probs[y]; ws->probs[y] = tp; u32 ti = ws->idx[x]; ws->idx[x] = ws->idx[y]; ws->idx[y] = ti; });
    double csum = 0.0, tp = static_cast<double>(a.top_p);
    u32 keep = 1;
    for (u32 i = 0; i < m && (i == 0 || csum < tp); i++) { csum += ws->probs[i]; keep = i + 1; }
    m = keep;
  }
  if (a.min_p > 0.0f) {
    double pmax = ws->probs[0];
    for (u32 i = 1; i < m; i++) if (ws->probs[i] > pmax) pmax = ws->probs[i];
    double thresh = static_cast<double>(a.min_p) * pmax;
    u32 w = 0;
    for (u32 i = 0; i < m; i++) if (ws->probs[i] >= thresh) { ws->probs[w] = ws->probs[i]; ws->idx[w++] = ws->idx[i]; }
    m = w > 0 ? w : 1;
  }
  double total = 0.0;
  for (u32 i = 0; i < m; i++) { if (ws->probs[i] < 0.0) ws->probs[i] = 0.0; total += ws->probs[i]; }
  if (!is_finite_d(total) || total <= 0.0 || m == 1) return ws->idx[0];
  double u = (a.mode & SAMPLE_RAW_U01) ? (static_cast<double>(a.rng_seed) * (1.0 / 9007199254740992.0)) : splitmix_u01(a.rng_seed);
  double target = u * total, acc = 0.0;
  for (u32 i = 0; i < m; i++) if ((acc += ws->probs[i]) > target) return ws->idx[i];
  return ws->idx[m - 1];
}

}  // namespace x280_sample
