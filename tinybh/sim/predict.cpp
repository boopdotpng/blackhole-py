// Zero-dependency CPU inference for tinybh.sim CycleModel (BHGRAPH4).
// Weights are row-major float32 in exact PyTorch model.parameters() order.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int NODE_DIM = 152;
constexpr int GLOBAL_DIM = 24;
constexpr int WEIGHT_DIM = 5;
constexpr int NUM_RELS = 5;
constexpr int DIR_RELS = 2 * NUM_RELS;
constexpr int EDGE_DIM = 2;

inline float silu(float x) {
  return x / (1.0f + std::exp(-x));
}

inline float softplus(float x) {
  if (x > 20.0f) return x;
  return std::log1p(std::exp(x));
}

// Single-vector linear: y[out_dim] = W[out_dim, in_dim] * x[in_dim] + b[out_dim].
void linear(const float *&w, const float *x, int in_dim, float *out, int out_dim) {
  const float *b = w + out_dim * in_dim;
  for (int i = 0; i < out_dim; ++i) {
    const float *row = w + i * in_dim;
    float sum = b[i];
    for (int j = 0; j < in_dim; ++j) sum += row[j] * x[j];
    out[i] = sum;
  }
  w = b + out_dim;
}

// 4-node tiled batched GEMM: Y[n, out_dim] = X[n, in_dim] @ W[out_dim, in_dim]^T + b.
// Streams W once per 4 nodes instead of per node, and allows SIMD FMA with -ffast-math.
void linear_batch(const float *&w, const float *x, int n, int in_dim, float *out, int out_dim) {
  const float *b = w + out_dim * in_dim;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    const float *x0 = x + (i + 0) * in_dim;
    const float *x1 = x + (i + 1) * in_dim;
    const float *x2 = x + (i + 2) * in_dim;
    const float *x3 = x + (i + 3) * in_dim;
    float *y0 = out + (i + 0) * out_dim;
    float *y1 = out + (i + 1) * out_dim;
    float *y2 = out + (i + 2) * out_dim;
    float *y3 = out + (i + 3) * out_dim;
    for (int o = 0; o < out_dim; ++o) {
      const float *row = w + o * in_dim;
      float s0 = b[o], s1 = b[o], s2 = b[o], s3 = b[o];
      for (int j = 0; j < in_dim; ++j) {
        float wj = row[j];
        s0 += wj * x0[j];
        s1 += wj * x1[j];
        s2 += wj * x2[j];
        s3 += wj * x3[j];
      }
      y0[o] = s0;
      y1[o] = s1;
      y2[o] = s2;
      y3[o] = s3;
    }
  }
  for (; i < n; ++i) {
    const float *xi = x + i * in_dim;
    float *yi = out + i * out_dim;
    for (int o = 0; o < out_dim; ++o) {
      const float *row = w + o * in_dim;
      float sum = b[o];
      for (int j = 0; j < in_dim; ++j) sum += row[j] * xi[j];
      yi[o] = sum;
    }
  }
  w = b + out_dim;
}

void rmsnorm_silu(const float *w, float *x, int dim) {
  float ss = 0.0f;
  for (int i = 0; i < dim; ++i) ss += x[i] * x[i];
  float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + 1e-5f);
  for (int i = 0; i < dim; ++i) x[i] = silu(x[i] * inv * w[i]);
}
}  // namespace

extern "C" float predict(
    const float *w,
    int hidden,
    int depth,
    int rel_dim,
    int n,
    const float *x,
    const int *roles,
    const float *weights,
    int m,
    const int *edges,
    const float *efeats,
    const float *glob) {
  const int dm = DIR_RELS * rel_dim;
  const int in_tot = NODE_DIM + GLOBAL_DIM;
  const int upd_tot = hidden + dm;
  std::vector<float> h(n * hidden), msg(n * dm), agg(n * dm), deg(n * DIR_RELS);
  std::vector<float> in_mat(n * in_tot), upd_mat(n * upd_tot), upd_out(n * hidden);

  // 1. Input projection + RMSNorm + SiLU (batched across all n nodes)
  for (int i = 0; i < n; ++i) {
    std::copy(x + i * NODE_DIM, x + (i + 1) * NODE_DIM, in_mat.data() + i * in_tot);
    std::copy(glob, glob + GLOBAL_DIM, in_mat.data() + i * in_tot + NODE_DIM);
  }
  linear_batch(w, in_mat.data(), n, in_tot, h.data(), hidden);
  for (int i = 0; i < n; ++i) rmsnorm_silu(w, h.data() + i * hidden, hidden);
  w += hidden;

  // 2. Bidirectional edge-typed message passing layers
  // Note: PyTorch yields direct nn.Parameter (edge_w) before child modules (msg, upd, norm).
  for (int k = 0; k < depth; ++k) {
    const float *edge_w = w;
    w += DIR_RELS * EDGE_DIM;

    linear_batch(w, h.data(), n, hidden, msg.data(), dm);

    std::fill(agg.begin(), agg.end(), 0.0f);
    std::fill(deg.begin(), deg.end(), 0.0f);

    for (int e = 0; e < m; ++e) {
      int dst = edges[3 * e];
      int rel = edges[3 * e + 1];
      int src = edges[3 * e + 2];
      float f0 = efeats[2 * e];
      float f1 = efeats[2 * e + 1];

      // Forward: src -> dst on channel rel
      float gf = 1.0f + edge_w[rel * 2] * f0 + edge_w[rel * 2 + 1] * f1;
      const float *ms = msg.data() + src * dm + rel * rel_dim;
      float *ad = agg.data() + dst * dm + rel * rel_dim;
      for (int j = 0; j < rel_dim; ++j) ad[j] += gf * ms[j];
      deg[dst * DIR_RELS + rel] += 1.0f;

      // Backward: dst -> src on channel rel + NUM_RELS
      int brel = rel + NUM_RELS;
      float gb = 1.0f + edge_w[brel * 2] * f0 + edge_w[brel * 2 + 1] * f1;
      const float *md = msg.data() + dst * dm + brel * rel_dim;
      float *as = agg.data() + src * dm + brel * rel_dim;
      for (int j = 0; j < rel_dim; ++j) as[j] += gb * md[j];
      deg[src * DIR_RELS + brel] += 1.0f;
    }

    for (int i = 0; i < n; ++i) {
      float *u = upd_mat.data() + i * upd_tot;
      std::copy(h.data() + i * hidden, h.data() + (i + 1) * hidden, u);
      for (int c = 0; c < DIR_RELS; ++c) {
        float d = deg[i * DIR_RELS + c];
        float inv = d > 0.0f ? (1.0f / std::sqrt(d)) : 0.0f;
        const float *ac = agg.data() + i * dm + c * rel_dim;
        float *uc = u + hidden + c * rel_dim;
        for (int j = 0; j < rel_dim; ++j) uc[j] = ac[j] * inv;
      }
    }
    linear_batch(w, upd_mat.data(), n, upd_tot, upd_out.data(), hidden);
    for (int i = 0; i < n; ++i) {
      float *uo = upd_out.data() + i * hidden;
      rmsnorm_silu(w, uo, hidden);
      float *hi = h.data() + i * hidden;
      for (int j = 0; j < hidden; ++j) hi[j] += uo[j];
    }
    w += hidden;
  }

  // 3. Per-node role-additive cycle contributions (batched)
  const int nh = hidden / 2;
  std::vector<float> nh_mat(n * nh), z_mat(n * 8);
  linear_batch(w, h.data(), n, hidden, nh_mat.data(), nh);
  for (float &v : nh_mat) v = silu(v);
  linear_batch(w, nh_mat.data(), n, nh, z_mat.data(), 8);

  float eng[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  std::vector<float> h_mean(hidden, 0.0f), h_max(hidden, -1e9f);
  for (int i = 0; i < n; ++i) {
    const float *hi = h.data() + i * hidden;
    for (int j = 0; j < hidden; ++j) {
      h_mean[j] += hi[j];
      h_max[j] = std::max(h_max[j], hi[j]);
    }
    const float *zn = z_mat.data() + i * 8;
    float w_local = weights[WEIGHT_DIM * i + 0];
    float p_loc = weights[WEIGHT_DIM * i + 2];
    float p_n0 = weights[WEIGHT_DIM * i + 3];
    float p_n1 = weights[WEIGHT_DIM * i + 4];
    const float *xi = x + i * NODE_DIM;
    bool is_comm = (xi[0] + xi[8] + xi[9] + xi[10] + xi[11]) > 0.5f;

    float c_role = p_loc * std::exp(3.5f * std::tanh(zn[0] * 0.35f))
                 + softplus(zn[4]) * std::exp(3.0f * std::tanh(zn[5] * 0.25f)) * w_local;
    float c_stall = softplus(zn[3]) * std::exp(4.0f * std::tanh(zn[7] * 0.25f)) * w_local;

    int r = roles[i];
    if (r >= 0 && r < 5) eng[r] += c_role;
    if (is_comm) {
      float a_noc = softplus(zn[6]) * w_local;
      float c_n0 = p_n0 * std::exp(3.5f * std::tanh(zn[1] * 0.35f)) + (p_n0 >= p_n1 ? a_noc : 0.0f);
      float c_n1 = p_n1 * std::exp(3.5f * std::tanh(zn[2] * 0.35f)) + (p_n0 >= p_n1 ? 0.0f : a_noc);
      eng[5] += c_n0;
      eng[6] += c_n1;
    }
    eng[7] += c_stall;
  }

  for (int j = 0; j < hidden; ++j) h_mean[j] /= static_cast<float>(n);

  float m_base = eng[0];
  for (int r = 1; r < 7; ++r) m_base = std::max(m_base, eng[r]);
  m_base += eng[7] + 1e-3f;

  float s_tot = 1e-3f;
  for (int r = 0; r < 8; ++r) s_tot += eng[r];

  // 4. Global scale-free overlap multiplier
  std::vector<float> g_in(2 * hidden + GLOBAL_DIM + 8), tmp(hidden);
  std::copy(h_mean.begin(), h_mean.end(), g_in.data());
  std::copy(h_max.begin(), h_max.end(), g_in.data() + hidden);
  std::copy(glob, glob + GLOBAL_DIM, g_in.data() + 2 * hidden);
  for (int r = 0; r < 8; ++r) g_in[2 * hidden + GLOBAL_DIM + r] = eng[r] / s_tot;

  linear(w, g_in.data(), static_cast<int>(g_in.size()), tmp.data(), hidden);
  for (int j = 0; j < hidden; ++j) tmp[j] = silu(tmp[j]);
  float delta = 0.0f;
  linear(w, tmp.data(), hidden, &delta, 1);
  float gamma = std::exp(1.5f * std::tanh(delta));

  // 5. Additive launch overhead
  float l_buf[32];
  linear(w, glob, GLOBAL_DIM, l_buf, 32);
  for (int j = 0; j < 32; ++j) l_buf[j] = silu(l_buf[j]);
  float l_raw = 0.0f;
  linear(w, l_buf, 32, &l_raw, 1);
  float launch = 2000.0f * softplus(l_raw);

  return std::max(1.0f, launch + m_base * gamma);
}
