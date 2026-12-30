// Zero-dependency CPU inference for tinybh.sim CycleModel (BHGRAPH7).
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int NODE_DIM = 171, GLOBAL_DIM = 25, WEIGHT_DIM = 5, NUM_RELS = 5, DIR_RELS = 10, EDGE_DIM = 2, NUM_COMM_KINDS = 10;
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

void linear(const float *&w, const float *x, int n, int in_d, float *out, int out_d) {
  const float *b = w + out_d * in_d;
  for (int i = 0; i < n; ++i) {
    const float *xi = x + i * in_d;
    float *yi = out + i * out_d;
    for (int o = 0; o < out_d; ++o) {
      const float *row = w + o * in_d;
      float s = b[o];
      for (int j = 0; j < in_d; ++j) s += row[j] * xi[j];
      yi[o] = s;
    }
  }
  w = b + out_d;
}

void rmsnorm_silu(const float *w, float *x, int dim) {
  float ss = 0.0f;
  for (int i = 0; i < dim; ++i) ss += x[i] * x[i];
  float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + 1e-5f);
  for (int i = 0; i < dim; ++i) x[i] = silu(x[i] * inv * w[i]);
}
}  // namespace

extern "C" float predict(const float *w, int hidden, int depth, int rel_dim, int n, const float *x, const int *roles,
                         const float *weights, int m, const int *edges, const float *efeats, const float *glob) {
  const int dm = DIR_RELS * rel_dim, in_tot = NODE_DIM + GLOBAL_DIM, upd_tot = hidden + dm, nh = hidden / 2;
  std::vector<float> h(n * hidden), msg(n * dm), agg(n * dm), deg(n * DIR_RELS), in_mat(n * in_tot), upd_mat(n * upd_tot), upd_out(n * hidden);
  for (int i = 0; i < n; ++i) {
    std::copy(x + i * NODE_DIM, x + (i + 1) * NODE_DIM, in_mat.data() + i * in_tot);
    std::copy(glob, glob + GLOBAL_DIM, in_mat.data() + i * in_tot + NODE_DIM);
  }
  linear(w, in_mat.data(), n, in_tot, h.data(), hidden);
  for (int i = 0; i < n; ++i) rmsnorm_silu(w, h.data() + i * hidden, hidden);
  w += hidden;
  for (int k = 0; k < depth; ++k) {
    const float *edge_w = w; w += DIR_RELS * EDGE_DIM;
    linear(w, h.data(), n, hidden, msg.data(), dm);
    std::fill(agg.begin(), agg.end(), 0.0f); std::fill(deg.begin(), deg.end(), 0.0f);
    for (int e = 0; e < m; ++e) {
      int dst = edges[3 * e], rel = edges[3 * e + 1], src = edges[3 * e + 2];
      float f0 = efeats[2 * e], f1 = efeats[2 * e + 1];
      for (int dir = 0; dir < 2; ++dir) {
        int u = dir ? dst : src, v = dir ? src : dst, r = rel + dir * NUM_RELS;
        float g = 1.0f + edge_w[r * 2] * f0 + edge_w[r * 2 + 1] * f1;
        const float *mu = msg.data() + u * dm + r * rel_dim;
        float *av = agg.data() + v * dm + r * rel_dim;
        for (int j = 0; j < rel_dim; ++j) av[j] += g * mu[j];
        deg[v * DIR_RELS + r] += 1.0f;
      }
    }
    for (int i = 0; i < n; ++i) {
      float *u = upd_mat.data() + i * upd_tot;
      std::copy(h.data() + i * hidden, h.data() + (i + 1) * hidden, u);
      for (int c = 0; c < DIR_RELS; ++c) {
        float d = deg[i * DIR_RELS + c], inv = d > 0.0f ? (1.0f / std::sqrt(d)) : 0.0f;
        const float *ac = agg.data() + i * dm + c * rel_dim;
        float *uc = u + hidden + c * rel_dim;
        for (int j = 0; j < rel_dim; ++j) uc[j] = ac[j] * inv;
      }
    }
    linear(w, upd_mat.data(), n, upd_tot, upd_out.data(), hidden);
    for (int i = 0; i < n; ++i) {
      float *uo = upd_out.data() + i * hidden, *hi = h.data() + i * hidden;
      rmsnorm_silu(w, uo, hidden);
      for (int j = 0; j < hidden; ++j) hi[j] += uo[j];
    }
    w += hidden;
  }
  std::vector<float> nh_mat(n * nh), z_mat(n * 8), h_mean(hidden, 0.0f), h_max(hidden, -1e9f);
  linear(w, h.data(), n, hidden, nh_mat.data(), nh);
  for (float &v : nh_mat) v = silu(v);
  linear(w, nh_mat.data(), n, nh, z_mat.data(), 8);
  float eng[8] = {};
  for (int i = 0; i < n; ++i) {
    const float *hi = h.data() + i * hidden, *zn = z_mat.data() + i * 8, *xi = x + i * NODE_DIM;
    for (int j = 0; j < hidden; ++j) { h_mean[j] += hi[j]; h_max[j] = std::max(h_max[j], hi[j]); }
    float wl = weights[WEIGHT_DIM * i], pl = weights[WEIGHT_DIM * i + 2], p0 = weights[WEIGHT_DIM * i + 3], p1 = weights[WEIGHT_DIM * i + 4];
    if (int r = roles[i]; r >= 0 && r < 5) eng[r] += pl * std::exp(3.5f * std::tanh(zn[0] * 0.35f)) + softplus(zn[4]) * std::exp(3.0f * std::tanh(zn[5] * 0.25f)) * wl;
    float comm_sum = 0.0f;
    for (int k = 0; k < NUM_COMM_KINDS; ++k) comm_sum += xi[k];
    if (comm_sum > 0.5f) {
      float an = softplus(zn[6]) * wl;
      eng[5] += p0 * std::exp(3.5f * std::tanh(zn[1] * 0.35f)) + (p0 >= p1 ? an : 0.0f);
      eng[6] += p1 * std::exp(3.5f * std::tanh(zn[2] * 0.35f)) + (p0 >= p1 ? 0.0f : an);
    }
    eng[7] += softplus(zn[3]) * std::exp(4.0f * std::tanh(zn[7] * 0.25f)) * wl;
  }
  for (int j = 0; j < hidden; ++j) h_mean[j] /= static_cast<float>(n);
  float m_base = *std::max_element(eng, eng + 7) + eng[7] + 1e-3f, s_tot = 1e-3f;
  for (float v : eng) s_tot += v;
  std::vector<float> g_in(2 * hidden + GLOBAL_DIM + 8), tmp(hidden);
  std::copy(h_mean.begin(), h_mean.end(), g_in.data());
  std::copy(h_max.begin(), h_max.end(), g_in.data() + hidden);
  std::copy(glob, glob + GLOBAL_DIM, g_in.data() + 2 * hidden);
  for (int r = 0; r < 8; ++r) g_in[2 * hidden + GLOBAL_DIM + r] = eng[r] / s_tot;
  linear(w, g_in.data(), 1, static_cast<int>(g_in.size()), tmp.data(), hidden);
  for (float &v : tmp) v = silu(v);
  float delta = 0.0f, l_buf[32], l_raw = 0.0f;
  linear(w, tmp.data(), 1, hidden, &delta, 1);
  linear(w, glob, 1, GLOBAL_DIM, l_buf, 32);
  for (float &v : l_buf) v = silu(v);
  linear(w, l_buf, 1, 32, &l_raw, 1);
  return std::max(1.0f, 2000.0f * softplus(l_raw) + m_base * std::exp(1.5f * std::tanh(delta)));
}
