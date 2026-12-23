#include "llama-sgf.h"

#include "llama-batch.h"
#include "llama-context.h"
#include "llama-cparams.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <unordered_set>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ============================================================================
// Vector, Hadamard & RoPE/YaRN De-rotation / Re-rotation Primitives
// ============================================================================

static inline void sgf_fwht_1d(float * x, uint32_t n) {
    if (n <= 1 || (n & (n - 1)) != 0) {
        return;
    }
    for (uint32_t len = 1; len < n; len <<= 1) {
        for (uint32_t i = 0; i < n; i += (len << 1)) {
            for (uint32_t j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + len + j];
                x[i + j]       = u + v;
                x[i + len + j] = u - v;
            }
        }
    }
    const float scale = 1.0f / std::sqrt((float) n);
    for (uint32_t i = 0; i < n; ++i) {
        x[i] *= scale;
    }
}

void llama_sgf_fwht_block_inplace(float * x, uint32_t head_dim, uint32_t block_dim) {
    if (block_dim == 0 || head_dim == 0) {
        return;
    }
    const uint32_t blk = (block_dim <= head_dim && (block_dim & (block_dim - 1)) == 0) ? block_dim : head_dim;
    if ((blk & (blk - 1)) != 0) {
        return;
    }
    for (uint32_t off = 0; off + blk <= head_dim; off += blk) {
        sgf_fwht_1d(x + off, blk);
    }
}

static inline float sgf_dot_f32(const float * a, const float * b, uint32_t n) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc0 += a[i + 0] * b[i + 0];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
    }
    float acc = (acc0 + acc1) + (acc2 + acc3);
    for (; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

static inline void sgf_l2_normalize(const float * src, float * dst, uint32_t n) {
    const float norm_sq = sgf_dot_f32(src, src, n);
    if (norm_sq > 1e-20f) {
        const float inv = 1.0f / std::sqrt(norm_sq);
        for (uint32_t i = 0; i < n; ++i) {
            dst[i] = src[i] * inv;
        }
    } else {
        std::memset(dst, 0, n * sizeof(float));
    }
}

static inline float sgf_yarn_corr_dim(int32_t n_dims, int32_t n_ctx_orig, float n_rot, float base) {
    return ((float) n_dims * std::log((float) n_ctx_orig / (n_rot * 2.0f * (float) M_PI))) / (2.0f * std::log(base));
}

static inline void sgf_yarn_corr_dims(
        int32_t n_dims, int32_t n_ctx_orig, float freq_base, float beta_fast, float beta_slow, float corr_dims[2]) {
    const float start = std::floor(sgf_yarn_corr_dim(n_dims, std::max(1, n_ctx_orig), std::max(1e-3f, beta_fast), freq_base));
    const float end   = std::ceil (sgf_yarn_corr_dim(n_dims, std::max(1, n_ctx_orig), std::max(1e-3f, beta_slow), freq_base));
    corr_dims[0] = std::max(0.0f, start);
    corr_dims[1] = std::min((float) std::max(0, n_dims - 1), end);
}

static void sgf_rope_apply_pairs(
              float * vec,
           uint32_t   head_dim,
              float   pos,
               bool   inverse,
        const llama_sgf_rope_spec & spec) {
    if (spec.n_dims <= 0 || spec.rope_type == LLAMA_ROPE_TYPE_NONE) {
        return;
    }
    const int32_t n_dims = std::min<int32_t>(spec.n_dims, (int32_t) head_dim - spec.n_offs);
    if (n_dims <= 0 || (n_dims & 1) != 0) {
        return;
    }

    const float freq_base  = spec.freq_base  > 0.0f ? spec.freq_base  : 10000.0f;
    const float freq_scale = spec.freq_scale > 0.0f ? spec.freq_scale : 1.0f;
    const float base_attn  = spec.attn_factor != 0.0f ? spec.attn_factor : 1.0f;
    const float theta_step = std::pow(freq_base, -2.0f / (float) n_dims);

    float corr_dims[2] = {0.0f, 0.0f};
    if (spec.ext_factor != 0.0f) {
        sgf_yarn_corr_dims(n_dims, spec.n_ctx_orig, freq_base, spec.beta_fast, spec.beta_slow, corr_dims);
    }

    const bool is_norm_pairs = (spec.rope_type == LLAMA_ROPE_TYPE_NORM);
    const int32_t half_dims  = n_dims / 2;

    float theta = pos;
    for (int32_t i0 = 0; i0 < n_dims; i0 += 2) {
        const float ff           = spec.freq_factors ? spec.freq_factors[i0 / 2] : 1.0f;
        const float theta_extrap = (ff != 0.0f) ? (theta / ff) : theta;
        const float theta_interp = freq_scale * theta_extrap;

        float ang    = theta_interp;
        float mscale = base_attn;
        if (spec.ext_factor != 0.0f) {
            const float y        = ((float) (i0 / 2) - corr_dims[0]) / std::max(0.001f, corr_dims[1] - corr_dims[0]);
            const float ramp_mix = (1.0f - std::min(1.0f, std::max(0.0f, y))) * spec.ext_factor;
            ang    = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
            mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
        }

        const float c = std::cos(ang) * mscale;
        const float s = std::sin(ang) * mscale;

        const int32_t idx0 = is_norm_pairs ? (spec.n_offs + i0)     : (spec.n_offs + (i0 / 2));
        const int32_t idx1 = is_norm_pairs ? (spec.n_offs + i0 + 1) : (spec.n_offs + (i0 / 2) + half_dims);

        const float v0 = vec[idx0];
        const float v1 = vec[idx1];

        if (!inverse) {
            vec[idx0] = v0 * c - v1 * s;
            vec[idx1] = v0 * s + v1 * c;
        } else {
            const float denom = c * c + s * s;
            const float inv_d = denom > 1e-20f ? (1.0f / denom) : 0.0f;
            vec[idx0] = ( v0 * c + v1 * s) * inv_d;
            vec[idx1] = (-v0 * s + v1 * c) * inv_d;
        }

        theta *= theta_step;
    }
}

void llama_sgf_head_post_to_pre_rope(
        const float * src_post,
              float * dst_pre,
           uint32_t   head_dim,
              float   pos_stored,
        const llama_sgf_rope_spec & spec) {
    if (dst_pre != src_post) {
        std::memcpy(dst_pre, src_post, head_dim * sizeof(float));
    }
    if (spec.n_rot_hadamard > 0) {
        llama_sgf_fwht_block_inplace(dst_pre, head_dim, spec.n_rot_hadamard);
    }
    if (spec.k_norm) {
        for (uint32_t d = 0; d < head_dim; ++d) {
            const float w = spec.k_norm[d];
            dst_pre[d] = std::fabs(w) > 1e-12f ? (dst_pre[d] / w) : 0.0f;
        }
    }
    sgf_rope_apply_pairs(dst_pre, head_dim, pos_stored, /*inverse=*/true, spec);
}

void llama_sgf_head_pre_to_post_rope(
        const float * src_pre,
              float * dst_post,
           uint32_t   head_dim,
              float   pos_target,
        const llama_sgf_rope_spec & spec) {
    if (dst_post != src_pre) {
        std::memcpy(dst_post, src_pre, head_dim * sizeof(float));
    }
    sgf_rope_apply_pairs(dst_post, head_dim, pos_target, /*inverse=*/false, spec);
    if (spec.k_norm) {
        for (uint32_t d = 0; d < head_dim; ++d) {
            dst_post[d] *= spec.k_norm[d];
        }
    }
    if (spec.n_rot_hadamard > 0) {
        llama_sgf_fwht_block_inplace(dst_post, head_dim, spec.n_rot_hadamard);
    }
}

// ============================================================================
// Section 3.2 Bounded Read-Position Frame: Age Map & Minimum-Gap Enforcement
// ============================================================================

void llama_sgf_compute_well_positions(
        const float * t_eff,
           uint32_t   n_wells,
              float   t_frontier,
              float   g_far,
              float   g_near,
              float   tau_age,
              float * x_out) {
    if (n_wells == 0) {
        return;
    }
    if (g_near <= g_far) {
        for (uint32_t i = 0; i < n_wells; ++i) {
            x_out[i] = g_far;
        }
        return;
    }
    if (n_wells == 1) {
        x_out[0] = 0.5f * (g_far + g_near);
        return;
    }

    const float tau = std::max(1.0f, tau_age);
    float age_max = 1.0f;
    for (uint32_t i = 0; i < n_wells; ++i) {
        const float age = std::max(0.0f, t_frontier - t_eff[i]);
        age_max = std::max(age_max, age);
    }

    const float span      = g_near - g_far;
    const float denom_log = std::log(1.0f + age_max / tau);

    for (uint32_t i = 0; i < n_wells; ++i) {
        const float age = std::max(0.0f, t_frontier - t_eff[i]);
        const float u   = denom_log > 1e-8f
            ? (1.0f - std::log(1.0f + age / tau) / denom_log)
            : ((float) i / (float) (n_wells - 1));
        x_out[i] = g_far + std::min(1.0f, std::max(0.0f, u)) * span;
    }

    // Two-pass minimum-gap pass guaranteeing g_far <= x_0 < x_1 < ... < x_{n-1} <= g_near
    const float max_uniform_gap = span / (float) (n_wells - 1);
    const float delta_min       = std::min(0.75f, 0.92f * max_uniform_gap);

    x_out[0] = std::max(g_far, x_out[0]);
    for (uint32_t i = 1; i < n_wells; ++i) {
        x_out[i] = std::max(x_out[i], x_out[i - 1] + delta_min);
    }

    x_out[n_wells - 1] = std::min(g_near, x_out[n_wells - 1]);
    for (int32_t i = (int32_t) n_wells - 2; i >= 0; --i) {
        x_out[i] = std::min(x_out[i], x_out[i + 1] - delta_min);
    }

    if (x_out[0] < g_far) {
        x_out[0] = g_far;
        for (uint32_t i = 1; i < n_wells; ++i) {
            x_out[i] = std::min(g_near, std::max(x_out[i], x_out[i - 1] + delta_min));
        }
    }
}

// ============================================================================
// Tier 1: Per-Layer Semantic Gravity Field Implementation
// ============================================================================

void llama_sgf_layer_field::init(
        int32_t layer_il, uint32_t n_hkv, uint32_t hdk, uint32_t hdv,
        uint32_t g_max, uint32_t kv_phys, float beta) {
    il           = layer_il;
    n_head_kv    = n_hkv;
    head_dim_k   = hdk;
    head_dim_v   = hdv;
    n_embd_k_gqa = n_hkv * hdk;
    n_embd_v_gqa = n_hkv * hdv;
    max_wells    = g_max;
    mass_bias    = beta;

    topic_protos.assign((size_t) N_TOPICS * n_embd_k_gqa, 0.0f);
    col_bias.assign(kv_phys, 0.0f);
    clear();
}

void llama_sgf_layer_field::clear() {
    wells.clear();
    n_topics_init = 0;
    std::fill(std::begin(topic_mass), std::end(topic_mass), 0.0f);
    std::fill(col_bias.begin(), col_bias.end(), 0.0f);
}

uint32_t llama_sgf_layer_field::assign_and_update_topic(const float * k_dir, float mass) {
    if (n_embd_k_gqa == 0) {
        return 0;
    }
    // Seed new topic prototype if direction is sufficiently novel and slots remain
    int32_t best_c   = 0;
    float   best_sim = -2.0f;
    for (uint32_t c = 0; c < n_topics_init; ++c) {
        const float sim = sgf_dot_f32(k_dir, topic_protos.data() + (size_t) c * n_embd_k_gqa, n_embd_k_gqa);
        if (sim > best_sim) {
            best_sim = sim;
            best_c   = (int32_t) c;
        }
    }

    if (n_topics_init < N_TOPICS && (n_topics_init == 0 || best_sim < 0.72f)) {
        const uint32_t c_new = n_topics_init++;
        std::memcpy(topic_protos.data() + (size_t) c_new * n_embd_k_gqa, k_dir, n_embd_k_gqa * sizeof(float));
        topic_mass[c_new] += mass;
        return c_new;
    }

    // Spherical online prototype update
    float * proto = topic_protos.data() + (size_t) best_c * n_embd_k_gqa;
    const float eta = 0.08f;
    for (uint32_t d = 0; d < n_embd_k_gqa; ++d) {
        proto[d] = (1.0f - eta) * proto[d] + eta * k_dir[d];
    }
    sgf_l2_normalize(proto, proto, n_embd_k_gqa);
    topic_mass[best_c] += mass;
    return (uint32_t) best_c;
}

void llama_sgf_layer_field::recompute_topic_masses() {
    std::fill(std::begin(topic_mass), std::end(topic_mass), 0.0f);
    for (const auto & w : wells) {
        if (w.topic_id < N_TOPICS) {
            topic_mass[w.topic_id] += w.mass;
        }
    }
}

void llama_sgf_layer_field::absorb_token(const float * k_pre_in, const float * v_in, float t_step) {
    llama_sgf_well w;
    w.k_pre.assign(k_pre_in, k_pre_in + n_embd_k_gqa);
    w.v_vec.assign(v_in, v_in + n_embd_v_gqa);
    w.k_dir.resize(n_embd_k_gqa);
    sgf_l2_normalize(k_pre_in, w.k_dir.data(), n_embd_k_gqa);
    w.mass     = 1.0f;
    w.t_birth  = t_step;
    w.t_eff    = t_step;
    w.x_frame  = 0.0f;
    w.merges   = 0;
    w.topic_id = assign_and_update_topic(w.k_dir.data(), 1.0f);
    wells.push_back(std::move(w));
}

std::pair<uint64_t, uint64_t> llama_sgf_layer_field::reduce_to_budget(float t_frontier) {
    uint64_t merges_done  = 0;
    uint64_t monopoly_ops = 0;
    const size_t n_init = wells.size();
    if (n_init <= max_wells || max_wells == 0) {
        return {0, 0};
    }

    const uint32_t young_protect = std::min<uint32_t>(16u, std::max<uint32_t>(2u, max_wells / 8u));

    // Precompute pairwise cosine similarities and harmonic mass^0.35 factors once across [0..n_init-1],
    // then update only the single merged row/column per step (~50x faster than full O(M * N^2 * D) rescans).
    std::vector<float>  sim_mat(n_init * n_init, 0.0f);
    std::vector<float>  mfac_mat(n_init * n_init, 1.0f);
    std::vector<size_t> ord(n_init);
    std::iota(ord.begin(), ord.end(), 0u);

    auto fast_harm_pow = [](float mi, float mj) -> float {
        const float hm = (2.0f * mi * mj) / (mi + mj);
        return hm <= 1.0001f ? 1.0f : std::expf(0.35f * std::logf(hm));
    };

    for (size_t u = 0; u < n_init; ++u) {
        sim_mat[u * n_init + u] = 1.0f;
        for (size_t v = u + 1; v < n_init; ++v) {
            const float s  = sgf_dot_f32(wells[u].k_dir.data(), wells[v].k_dir.data(), n_embd_k_gqa);
            const float mf = fast_harm_pow(wells[u].mass, wells[v].mass);
            sim_mat [u * n_init + v] = sim_mat [v * n_init + u] = s;
            mfac_mat[u * n_init + v] = mfac_mat[v * n_init + u] = mf;
        }
    }

    while (ord.size() > max_wells) {
        const size_t n_cur = ord.size();
        std::fill(std::begin(topic_mass), std::end(topic_mass), 0.0f);

        float    total_mass = 0.0f;
        uint32_t active_topics = 0;
        int32_t  mono_topic    = -1;
        float    mono_mass     = 0.0f;
        uint32_t topic_counts[N_TOPICS] = {0};

        for (size_t idx : ord) {
            const auto & w = wells[idx];
            total_mass += w.mass;
            if (w.topic_id < N_TOPICS) {
                topic_mass[w.topic_id] += w.mass;
                topic_counts[w.topic_id]++;
            }
        }
        for (uint32_t c = 0; c < n_topics_init; ++c) {
            if (topic_counts[c] > 0) {
                active_topics++;
                if (topic_mass[c] > mono_mass) {
                    mono_mass  = topic_mass[c];
                    mono_topic = (int32_t) c;
                }
            }
        }

        const bool force_mono_topic =
            (mono_topic >= 0) &&
            (active_topics >= 3) &&
            (topic_counts[mono_topic] >= 4) &&
            ((float) topic_counts[mono_topic] > 0.38f * (float) n_cur ||
             (total_mass > 0.0f && mono_mass > 0.45f * total_mass));

        const float  t_min       = wells[ord.front()].t_eff;
        const float  inv_t_span  = 1.0f / std::max(1.0f, t_frontier - t_min);
        const size_t young_start = n_cur > young_protect ? (n_cur - young_protect) : 0;

        float  best_cost  = std::numeric_limits<float>::infinity();
        size_t best_pos_i = 0;
        size_t best_pos_j = 1;
        bool   found      = false;

        for (size_t pi = 0; pi < n_cur; ++pi) {
            const size_t ui = ord[pi];
            const auto & wi = wells[ui];
            if (force_mono_topic && (int32_t) wi.topic_id != mono_topic) {
                continue;
            }
            const bool   i_is_heavy = (wi.mass >= 4.0f);
            const float * sim_row   = sim_mat.data()  + ui * n_init;
            const float * mfac_row  = mfac_mat.data() + ui * n_init;

            for (size_t pj = pi + 1; pj < n_cur; ++pj) {
                const size_t uj = ord[pj];
                const auto & wj = wells[uj];
                if (force_mono_topic && (int32_t) wj.topic_id != mono_topic) {
                    continue;
                }
                const bool same_topic = (wi.topic_id == wj.topic_id);
                if (!force_mono_topic && !same_topic && (pj - pi) > 24) {
                    continue;
                }

                const float cos_sim    = sim_row[uj];
                const bool  j_is_young = (pj >= young_start && wj.mass <= 1.5f);
                if (!force_mono_topic && j_is_young && i_is_heavy && cos_sim < 0.92f) {
                    continue;
                }

                const float dist_cos  = cos_sim < 1.0f ? (1.0f - cos_sim) : 0.0f;
                const float dt_norm   = std::fabs(wi.t_eff - wj.t_eff) * inv_t_span;
                const float cross_pen = same_topic ? 0.0f : 0.18f;
                const float young_pen = (pj >= young_start) ? 0.22f : 0.0f;

                const float cost = dist_cos * mfac_row[uj] + 0.12f * dt_norm + cross_pen + young_pen;
                if (cost < best_cost) {
                    best_cost  = cost;
                    best_pos_i = pi;
                    best_pos_j = pj;
                    found      = true;
                }
            }
        }

        if (!found) {
            best_pos_i = 0;
            best_pos_j = 1;
            best_cost  = std::numeric_limits<float>::infinity();
            const size_t limit = std::max<size_t>(2, young_start);
            for (size_t pi = 0; pi + 1 < limit && pi + 1 < n_cur; ++pi) {
                const float cost = 1.0f - sim_mat[ord[pi] * n_init + ord[pi + 1]];
                if (cost < best_cost) {
                    best_cost  = cost;
                    best_pos_i = pi;
                    best_pos_j = pi + 1;
                }
            }
        } else if (force_mono_topic) {
            monopoly_ops++;
        }

        const size_t ui = ord[best_pos_i];
        const size_t uj = ord[best_pos_j];
        auto       & wi = wells[ui];
        const auto & wj = wells[uj];

        const float m_new  = wi.mass + wj.mass;
        const float inv_m  = 1.0f / m_new;
        const float wi_fac = wi.mass * inv_m;
        const float wj_fac = wj.mass * inv_m;

        for (uint32_t d = 0; d < n_embd_k_gqa; ++d) {
            wi.k_pre[d] = wi_fac * wi.k_pre[d] + wj_fac * wj.k_pre[d];
        }
        for (uint32_t d = 0; d < n_embd_v_gqa; ++d) {
            wi.v_vec[d] = wi_fac * wi.v_vec[d] + wj_fac * wj.v_vec[d];
        }
        sgf_l2_normalize(wi.k_pre.data(), wi.k_dir.data(), n_embd_k_gqa);
        wi.t_eff    = wi_fac * wi.t_eff + wj_fac * wj.t_eff;
        wi.t_birth  = std::min(wi.t_birth, wj.t_birth);
        wi.mass     = m_new;
        wi.merges  += wj.merges + 1;
        wi.topic_id = assign_and_update_topic(wi.k_dir.data(), 0.0f);

        ord.erase(ord.begin() + (ptrdiff_t) best_pos_j);
        merges_done++;

        // Incrementally refresh only row/column ui against remaining active wells
        for (size_t uk : ord) {
            if (uk == ui) {
                continue;
            }
            const float s  = sgf_dot_f32(wi.k_dir.data(), wells[uk].k_dir.data(), n_embd_k_gqa);
            const float mf = fast_harm_pow(wi.mass, wells[uk].mass);
            sim_mat [ui * n_init + uk] = sim_mat [uk * n_init + ui] = s;
            mfac_mat[ui * n_init + uk] = mfac_mat[uk * n_init + ui] = mf;
        }
    }

    std::vector<llama_sgf_well> compacted;
    compacted.reserve(ord.size());
    for (size_t idx : ord) {
        compacted.push_back(std::move(wells[idx]));
    }
    wells = std::move(compacted);

    recompute_topic_masses();
    return {merges_done, monopoly_ops};
}

void llama_sgf_layer_field::update_frame_and_bias(float t_frontier, float g_far, float g_near) {
    std::sort(wells.begin(), wells.end(), [](const llama_sgf_well & a, const llama_sgf_well & b) {
        return a.t_eff < b.t_eff;
    });

    const uint32_t n_w = (uint32_t) wells.size();
    if (n_w > 0) {
        std::vector<float> t_effs(n_w);
        std::vector<float> xs(n_w);
        for (uint32_t w = 0; w < n_w; ++w) {
            t_effs[w] = wells[w].t_eff;
        }
        llama_sgf_compute_well_positions(t_effs.data(), n_w, t_frontier, g_far, g_near, /*tau_age=*/64.0f, xs.data());
        for (uint32_t w = 0; w < n_w; ++w) {
            wells[w].x_frame = xs[w];
        }
    }

    std::fill(col_bias.begin(), col_bias.end(), 0.0f);
    for (uint32_t w = 0; w < n_w && w < max_wells && w < col_bias.size(); ++w) {
        col_bias[w] = mass_bias * std::log(std::max(1.0f, wells[w].mass));
    }
}

// ============================================================================
// Tier 2: Orbital Memory Record Store Implementation
// ============================================================================

static uint32_t sgf_fnv1a_32(const std::string & s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) {
        h ^= (uint32_t) c;
        h *= 16777619u;
    }
    return h == 0 ? 1u : h;
}

static bool sgf_is_stopword(const std::string & w) {
    static const std::unordered_set<std::string> stops = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "all", "can", "will",
        "into", "about", "there", "their", "they", "them", "then", "than", "what",
        "when", "where", "which", "who", "whom", "whose", "why", "how", "also",
        "been", "being", "would", "could", "should", "very", "just", "some", "more",
        "such", "only", "other", "over", "after", "before", "between", "through",
        "during", "under", "again", "further", "once", "here", "each", "both",
        "does", "did", "doing", "its", "his", "her", "our", "out", "off", "too"
    };
    return w.size() < 2 || stops.find(w) != stops.end();
}

struct sgf_parsed_statement {
    std::vector<uint32_t>    term_hashes;
    std::vector<std::string> content_words;
    std::vector<std::string> lhs_keys;
    std::vector<std::string> ref_entities;
    float                    content_density = 0.0f;
    bool                     has_structured_fact = false;
};

static sgf_parsed_statement sgf_analyze_text(const std::string & text) {
    sgf_parsed_statement out;
    uint32_t total_tokens   = 0;
    uint32_t content_tokens = 0;

    // Detect explicit assignment / key-value LHS: prioritize '=' over ':', and skip generic discourse prefixes
    static const std::unordered_set<std::string> label_prefixes = {
        "note", "update", "record", "important", "alias", "user", "assistant",
        "system", "question", "answer", "warning", "info", "summary", "fact"
    };

    auto extract_ident_before = [&](size_t pos) -> std::string {
        if (pos == std::string::npos || pos == 0) {
            return "";
        }
        int64_t end = (int64_t) pos - 1;
        while (end >= 0 && std::isspace((unsigned char) text[end])) {
            --end;
        }
        if (end < 0) {
            return "";
        }
        int64_t beg = end;
        while (beg >= 0 && (std::isalnum((unsigned char) text[beg]) || text[beg] == '_' || text[beg] == '-')) {
            --beg;
        }
        std::string key = text.substr((size_t) (beg + 1), (size_t) (end - beg));
        for (char & ch : key) {
            ch = (char) std::tolower((unsigned char) ch);
        }
        if (key.size() >= 2 && !sgf_is_stopword(key) && label_prefixes.find(key) == label_prefixes.end()) {
            return key;
        }
        return "";
    };

    size_t search_eq = 0;
    while ((search_eq = text.find('=', search_eq)) != std::string::npos) {
        std::string lhs = extract_ident_before(search_eq);
        if (!lhs.empty() && std::find(out.lhs_keys.begin(), out.lhs_keys.end(), lhs) == out.lhs_keys.end()) {
            out.lhs_keys.push_back(lhs);
            out.ref_entities.push_back(lhs);
            out.has_structured_fact = true;
        }
        search_eq++;
    }

    if (out.lhs_keys.empty()) {
        const size_t col_pos = text.find(':');
        if (col_pos != std::string::npos) {
            std::string lhs = extract_ident_before(col_pos);
            if (!lhs.empty()) {
                out.lhs_keys.push_back(lhs);
                out.ref_entities.push_back(lhs);
                out.has_structured_fact = true;
            }
        }
    }

    // Tokenize words, numbers, identifiers, and capitalized entities
    std::unordered_set<uint32_t>    seen_hashes;
    std::unordered_set<std::string> seen_entities;
    for (const auto & e : out.ref_entities) {
        seen_entities.insert(e);
    }

    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && !(std::isalnum((unsigned char) text[i]) || text[i] == '_')) {
            ++i;
        }
        if (i >= text.size()) {
            break;
        }
        const size_t start = i;
        bool has_upper = false;
        bool has_digit = false;
        bool has_under = false;
        while (i < text.size() && (std::isalnum((unsigned char) text[i]) || text[i] == '_' || text[i] == '-')) {
            const unsigned char ch = (unsigned char) text[i];
            if (std::isupper(ch)) has_upper = true;
            if (std::isdigit(ch)) has_digit = true;
            if (ch == '_')        has_under = true;
            ++i;
        }
        std::string raw = text.substr(start, i - start);
        if (raw.empty()) {
            continue;
        }
        total_tokens++;

        std::string low = raw;
        for (char & ch : low) {
            ch = (char) std::tolower((unsigned char) ch);
        }

        const bool is_entity = (has_digit || has_under || (has_upper && start > 0 && low.size() >= 2));
        if (has_digit && low.size() >= 2) {
            out.has_structured_fact = true;
        }

        if (!sgf_is_stopword(low) || has_digit || has_under) {
            content_tokens++;
            const uint32_t h = sgf_fnv1a_32(low);
            if (seen_hashes.insert(h).second) {
                out.term_hashes.push_back(h);
            }
            if (!has_digit && low.size() >= 3) {
                out.content_words.push_back(low);
            }
            if (is_entity && low.size() >= 2 && seen_entities.insert(low).second) {
                out.ref_entities.push_back(low);
            }
        }
    }

    out.content_density = total_tokens > 0 ? ((float) content_tokens / (float) total_tokens) : 0.0f;
    return out;
}

llama_sgf_orbital_store::~llama_sgf_orbital_store() {
    if (paging_fp) {
        std::fclose(paging_fp);
        paging_fp = nullptr;
    }
    if (owns_temp_file && !paging_path.empty()) {
#if !defined(_WIN32)
        ::unlink(paging_path.c_str());
#else
        std::remove(paging_path.c_str());
#endif
    }
}

void llama_sgf_orbital_store::configure(size_t ram_budget_bytes, const std::string & disk_path, float base_surprisal_thresh) {
    ram_budget       = std::max<size_t>(1024u, ram_budget_bytes);
    surprisal_thresh = base_surprisal_thresh;
    if (!disk_path.empty()) {
        paging_path    = disk_path;
        owns_temp_file = false;
    }
}

void llama_sgf_orbital_store::clear() {
    records.clear();
    doc_freq.clear();
    global_word_freq.clear();
    entity_latest_rec.clear();
    entity_all_recs.clear();
    summary_record_id = -1;
    cur_ram_bytes     = 0;
    access_clock      = 0;
    ema_initialized   = false;
    ema_surprisal     = 2.20f;

    pend_text.clear();
    pend_tokens.clear();
    pend_surprisals.clear();
    pend_pos_start = 0;
    pend_pos_end   = 0;

    if (paging_fp) {
        std::fclose(paging_fp);
        paging_fp = nullptr;
    }
    if (owns_temp_file && !paging_path.empty()) {
#if !defined(_WIN32)
        ::unlink(paging_path.c_str());
#else
        std::remove(paging_path.c_str());
#endif
        paging_path.clear();
        owns_temp_file = false;
    }
}

bool llama_sgf_orbital_store::ensure_paging_file() {
    if (paging_fp) {
        return true;
    }
    if (paging_path.empty()) {
        char buf[256];
#if !defined(_WIN32)
        std::snprintf(buf, sizeof(buf), "/tmp/llama-sgf-orbital-%d-%p.bin", (int) ::getpid(), (void *) this);
#else
        std::snprintf(buf, sizeof(buf), "llama-sgf-orbital-%p.bin", (void *) this);
#endif
        paging_path    = buf;
        owns_temp_file = true;
    }
    paging_fp = std::fopen(paging_path.c_str(), "w+b");
    return paging_fp != nullptr;
}

bool llama_sgf_orbital_store::page_out_record(uint32_t rec_id) {
    if (rec_id >= records.size()) {
        return false;
    }
    auto & rec = records[rec_id];
    if (!rec.in_ram || rec.is_summary) {
        return false;
    }
    if (!ensure_paging_file()) {
        return false;
    }

    const size_t old_bytes = rec.ram_payload_bytes();
    if (rec.disk_byte_len == 0) {
        if (std::fseek(paging_fp, 0, SEEK_END) != 0) {
            return false;
        }
        const long off = std::ftell(paging_fp);
        if (off < 0) {
            return false;
        }
        const uint32_t text_len = (uint32_t) rec.text.size();
        const uint32_t n_toks   = (uint32_t) rec.tokens.size();

        if (std::fwrite(&text_len, sizeof(uint32_t), 1, paging_fp) != 1 ||
            std::fwrite(&n_toks,   sizeof(uint32_t), 1, paging_fp) != 1) {
            return false;
        }
        if (text_len > 0 && std::fwrite(rec.text.data(), 1, text_len, paging_fp) != text_len) {
            return false;
        }
        if (n_toks > 0 && std::fwrite(rec.tokens.data(), sizeof(llama_token), n_toks, paging_fp) != n_toks) {
            return false;
        }
        std::fflush(paging_fp);

        rec.disk_offset   = (uint64_t) off;
        rec.disk_byte_len = (uint32_t) (2 * sizeof(uint32_t) + text_len + n_toks * sizeof(llama_token));
    }

    std::string().swap(rec.text);
    std::vector<llama_token>().swap(rec.tokens);
    rec.in_ram = false;
    cur_ram_bytes = (cur_ram_bytes >= old_bytes) ? (cur_ram_bytes - old_bytes) : 0;
    return true;
}

bool llama_sgf_orbital_store::page_in(uint32_t rec_id) {
    if (rec_id >= records.size()) {
        return false;
    }
    auto & rec = records[rec_id];
    rec.last_access_seq = ++access_clock;
    if (rec.in_ram) {
        return true;
    }
    if (!paging_fp || rec.disk_byte_len == 0) {
        return false;
    }
    if (std::fseek(paging_fp, (long) rec.disk_offset, SEEK_SET) != 0) {
        return false;
    }
    uint32_t text_len = 0;
    uint32_t n_toks   = 0;
    if (std::fread(&text_len, sizeof(uint32_t), 1, paging_fp) != 1 ||
        std::fread(&n_toks,   sizeof(uint32_t), 1, paging_fp) != 1) {
        return false;
    }
    std::string txt(text_len, '\0');
    if (text_len > 0 && std::fread(&txt[0], 1, text_len, paging_fp) != text_len) {
        return false;
    }
    std::vector<llama_token> toks(n_toks);
    if (n_toks > 0 && std::fread(toks.data(), sizeof(llama_token), n_toks, paging_fp) != n_toks) {
        return false;
    }

    rec.text   = std::move(txt);
    rec.tokens = std::move(toks);
    rec.in_ram = true;
    cur_ram_bytes += rec.ram_payload_bytes();
    enforce_ram_budget((int32_t) rec_id);
    return true;
}

void llama_sgf_orbital_store::enforce_ram_budget(int32_t protected_id) {
    while (cur_ram_bytes > ram_budget) {
        int32_t  victim_id  = -1;
        uint64_t oldest_acc = std::numeric_limits<uint64_t>::max();
        for (const auto & r : records) {
            if (!r.in_ram || r.is_summary || (int32_t) r.id == protected_id) {
                continue;
            }
            if (r.last_access_seq < oldest_acc) {
                oldest_acc = r.last_access_seq;
                victim_id  = (int32_t) r.id;
            }
        }
        if (victim_id < 0 || !page_out_record((uint32_t) victim_id)) {
            break;
        }
    }
}

void llama_sgf_orbital_store::push_evicted_token(
        llama_token tok, const std::string & piece, uint64_t true_pos, float surprisal) {
    // If BPE fused a leading newline with the start of the next line (e.g. "\nUPDATE"), flush the preceding line first!
    if (!pend_tokens.empty() && piece.size() > 1 && piece.front() == '\n') {
        flush_pending_statement();
    }

    if (pend_tokens.empty()) {
        pend_pos_start = true_pos;
    }
    pend_pos_end = true_pos;
    pend_tokens.push_back(tok);
    pend_text += piece;
    if (surprisal >= 0.0f && std::isfinite(surprisal)) {
        pend_surprisals.push_back(surprisal);
    }

    // Check statement boundary: trailing/internal newline, sentence terminator once >= 6 tokens, or max 48 tokens
    bool boundary = false;
    if ((!piece.empty() && piece.back() == '\n' && pend_tokens.size() >= 2) ||
        (piece.size() > 1 && piece.find('\n', 1) != std::string::npos && pend_tokens.size() >= 2)) {
        boundary = true;
    } else if (pend_tokens.size() >= 6) {
        for (char c : piece) {
            if (c == '.' || c == '!' || c == '?' || c == ';') {
                boundary = true;
                break;
            }
        }
    }
    if (pend_tokens.size() >= 48) {
        boundary = true;
    }

    if (boundary) {
        flush_pending_statement();
    }
}

void llama_sgf_orbital_store::flush_pending_statement() {
    if (pend_tokens.empty()) {
        return;
    }
    float mean_s = -1.0f;
    float max_s  = -1.0f;
    if (!pend_surprisals.empty()) {
        float sum = 0.0f;
        max_s = 0.0f;
        for (float s : pend_surprisals) {
            sum  += s;
            max_s = std::max(max_s, s);
        }
        mean_s = sum / (float) pend_surprisals.size();
    }

    ingest_statement(pend_text, pend_tokens, pend_pos_start, pend_pos_end, mean_s, max_s);

    pend_text.clear();
    pend_tokens.clear();
    pend_surprisals.clear();
}

int32_t llama_sgf_orbital_store::ingest_statement(
        const std::string              & text,
        const std::vector<llama_token> & tokens,
              uint64_t                   pos_start,
              uint64_t                   pos_end,
              float                      mean_surprisal,
              float                      max_surprisal) {
    sgf_parsed_statement parsed = sgf_analyze_text(text);

    // Update running document word-frequency sketch across all content words
    for (const auto & w : parsed.content_words) {
        global_word_freq[w]++;
    }

    if (parsed.term_hashes.empty() || parsed.content_density < 0.16f) {
        return -1;
    }

    const bool has_surprisal = (mean_surprisal >= 0.0f && std::isfinite(mean_surprisal));
    if (has_surprisal) {
        if (!ema_initialized) {
            ema_surprisal   = std::max(0.5f, mean_surprisal);
            ema_initialized = true;
        } else {
            ema_surprisal = 0.92f * ema_surprisal + 0.08f * mean_surprisal;
        }
    }

    const float adaptive_gate = std::min(surprisal_thresh, 0.85f * ema_surprisal);
    const bool  pass_surprisal = has_surprisal
        ? (mean_surprisal >= adaptive_gate || max_surprisal >= 2.0f * adaptive_gate)
        : (parsed.content_density >= 0.32f);

    if (!pass_surprisal && !parsed.has_structured_fact) {
        return -1;
    }

    llama_sgf_orbital_record rec;
    rec.id              = (uint32_t) records.size();
    rec.true_pos_start  = pos_start;
    rec.true_pos_end    = pos_end;
    rec.last_access_seq = ++access_clock;
    rec.mean_surprisal  = has_surprisal ? mean_surprisal : adaptive_gate;
    rec.max_surprisal   = has_surprisal ? max_surprisal  : adaptive_gate;
    rec.content_density = parsed.content_density;
    rec.in_ram          = true;
    rec.n_tokens_meta   = (uint32_t) tokens.size();
    rec.term_hashes     = std::move(parsed.term_hashes);
    rec.lhs_keys        = std::move(parsed.lhs_keys);
    rec.ref_entities    = std::move(parsed.ref_entities);
    rec.text            = text;
    rec.tokens          = tokens;

    for (uint32_t h : rec.term_hashes) {
        doc_freq[h]++;
    }

    // Link update history (retiring superseded LHS assignments)
    for (const auto & key : rec.lhs_keys) {
        auto it = entity_latest_rec.find(key);
        if (it != entity_latest_rec.end()) {
            const uint32_t prev_id = it->second;
            if (prev_id < records.size()) {
                rec.prev_version_id          = (int32_t) prev_id;
                records[prev_id].retired     = true;
                records[prev_id].superseded_by = (int32_t) rec.id;
                rec.linked_ids.push_back(prev_id);
            }
        }
        entity_latest_rec[key] = rec.id;
    }

    // Link multi-hop entity references (e.g. RHS referencing an earlier variable/entity)
    for (const auto & ent : rec.ref_entities) {
        auto it_lat = entity_latest_rec.find(ent);
        if (it_lat != entity_latest_rec.end() && it_lat->second != rec.id) {
            const uint32_t target_id = it_lat->second;
            if (std::find(rec.linked_ids.begin(), rec.linked_ids.end(), target_id) == rec.linked_ids.end() &&
                rec.linked_ids.size() < 8) {
                rec.linked_ids.push_back(target_id);
            }
            auto & tgt_links = records[target_id].linked_ids;
            if (std::find(tgt_links.begin(), tgt_links.end(), rec.id) == tgt_links.end() && tgt_links.size() < 8) {
                tgt_links.push_back(rec.id);
            }
        }
        auto & list = entity_all_recs[ent];
        if (!list.empty()) {
            const uint32_t prev_mention = list.back();
            if (prev_mention != rec.id &&
                std::find(rec.linked_ids.begin(), rec.linked_ids.end(), prev_mention) == rec.linked_ids.end() &&
                rec.linked_ids.size() < 8) {
                rec.linked_ids.push_back(prev_mention);
            }
        }
        list.push_back(rec.id);
    }

    const uint32_t new_id = rec.id;
    cur_ram_bytes += rec.ram_payload_bytes();
    records.push_back(std::move(rec));
    enforce_ram_budget((int32_t) new_id);
    return (int32_t) new_id;
}

void llama_sgf_orbital_store::refresh_document_summary(const llama_vocab * vocab, uint64_t frontier_pos) {
    if (global_word_freq.size() < 4 || !vocab) {
        return;
    }
    std::vector<std::pair<std::string, uint32_t>> items(global_word_freq.begin(), global_word_freq.end());
    const size_t k = std::min<size_t>(18, items.size());
    std::partial_sort(items.begin(), items.begin() + (ptrdiff_t) k, items.end(),
        [](const auto & a, const auto & b) {
            return a.second != b.second ? (a.second > b.second) : (a.first < b.first);
        });

    std::string summary = "[Document Summary Topics: ";
    for (size_t i = 0; i < k; ++i) {
        if (i > 0) summary += ", ";
        summary += items[i].first;
    }
    summary += "]\n";

    std::vector<llama_token> toks(summary.size() + 8);
    int32_t n = llama_tokenize(vocab, summary.c_str(), (int32_t) summary.size(),
                               toks.data(), (int32_t) toks.size(), false, false);
    if (n <= 0) {
        return;
    }
    toks.resize((size_t) n);

    sgf_parsed_statement parsed = sgf_analyze_text(summary);
    if (summary_record_id < 0) {
        llama_sgf_orbital_record rec;
        rec.id              = (uint32_t) records.size();
        rec.true_pos_start  = 0;
        rec.true_pos_end    = frontier_pos;
        rec.last_access_seq = ++access_clock;
        rec.mean_surprisal  = surprisal_thresh;
        rec.content_density = 1.0f;
        rec.is_summary      = true;
        rec.in_ram          = true;
        rec.n_tokens_meta   = (uint32_t) toks.size();
        rec.term_hashes     = std::move(parsed.term_hashes);
        rec.text            = std::move(summary);
        rec.tokens          = std::move(toks);
        summary_record_id   = (int32_t) rec.id;
        records.push_back(std::move(rec));
    } else {
        auto & rec          = records[(size_t) summary_record_id];
        rec.true_pos_end    = frontier_pos;
        rec.n_tokens_meta   = (uint32_t) toks.size();
        rec.term_hashes     = std::move(parsed.term_hashes);
        rec.text            = std::move(summary);
        rec.tokens          = std::move(toks);
        rec.in_ram          = true;
    }
}

std::vector<uint32_t> llama_sgf_orbital_store::select_for_query(
        const std::string & query_text,
                 uint32_t   max_token_budget,
                 uint64_t   frontier_pos) {
    if (records.empty() || max_token_budget == 0) {
        return {};
    }

    // Isolate the trailing query / question span if leading document prose was included in the tail window
    std::string q_low_full = query_text;
    for (char & ch : q_low_full) {
        ch = (char) std::tolower((unsigned char) ch);
    }
    size_t q_offset = 0;
    for (const char * marker : { "question:", "user:", "\nq:", "\n\n" }) {
        const size_t pos = q_low_full.rfind(marker);
        if (pos != std::string::npos && pos + 12 < query_text.size()) {
            q_offset = std::max(q_offset, pos);
        }
    }
    if (q_offset == 0 && query_text.size() > 220) {
        q_offset = query_text.size() - 220;
    }

    const std::string focused_query = q_offset > 0 ? query_text.substr(q_offset) : query_text;
    sgf_parsed_statement q = sgf_analyze_text(focused_query);
    std::string q_low = q_offset > 0 ? q_low_full.substr(q_offset) : std::move(q_low_full);
    const bool wants_history =
        q_low.find("previous") != std::string::npos ||
        q_low.find("original") != std::string::npos ||
        q_low.find("initial")  != std::string::npos ||
        q_low.find("first")    != std::string::npos ||
        q_low.find("history")  != std::string::npos ||
        q_low.find("before")   != std::string::npos;

    const bool wants_overview =
        q_low.find("summary")  != std::string::npos ||
        q_low.find("overall")  != std::string::npos ||
        q_low.find("mainly")   != std::string::npos ||
        q_low.find("topic")    != std::string::npos ||
        q_low.find("theme")    != std::string::npos;

    std::unordered_set<uint32_t>    q_terms(q.term_hashes.begin(), q.term_hashes.end());
    std::unordered_set<std::string> q_ents (q.ref_entities.begin(), q.ref_entities.end());
    for (const auto & w : q.content_words) {
        q_ents.insert(w);
    }

    const float n_docs = (float) std::max<size_t>(1, records.size());
    std::vector<float> scores(records.size(), 0.0f);

    for (size_t idx = 0; idx < records.size(); ++idx) {
        const auto & r = records[idx];
        if (r.is_summary) {
            scores[idx] = wants_overview ? 8.0f : 0.35f;
            continue;
        }

        float bm25 = 0.0f;
        const float dl_norm = 0.65f + 0.35f * ((float) r.term_hashes.size() / 12.0f);
        for (uint32_t h : r.term_hashes) {
            if (q_terms.find(h) != q_terms.end()) {
                const uint32_t df  = doc_freq.count(h) ? doc_freq.at(h) : 1u;
                const float    idf = std::log(1.0f + (n_docs - (float) df + 0.5f) / ((float) df + 0.5f));
                bm25 += (idf * 2.2f) / (1.0f + 1.2f * dl_norm);
            }
        }

        float ent_bonus = 0.0f;
        for (const auto & lhs : r.lhs_keys) {
            if (q_ents.find(lhs) != q_ents.end()) {
                ent_bonus += 5.5f;
            }
        }
        for (const auto & ent : r.ref_entities) {
            if (q_ents.find(ent) != q_ents.end()) {
                ent_bonus += 3.0f;
            }
        }

        if (bm25 <= 0.0f && ent_bonus <= 0.0f) {
            continue;
        }

        const float age       = (frontier_pos > r.true_pos_end) ? (float) (frontier_pos - r.true_pos_end) : 0.0f;
        const float recency   = 1.0f / (1.0f + 0.00015f * age);
        const float sal_prior = 0.15f * std::min(6.0f, r.mean_surprisal);

        float score = bm25 + ent_bonus + sal_prior + 0.45f * recency;
        if (r.retired && !wants_history) {
            score *= 0.28f; // strongly prefer active current version over retired facts
        }
        scores[idx] = score;
    }

    // Multi-hop entity & update-chain graph propagation (up to 4 hops)
    std::vector<uint32_t> order(records.size());
    std::iota(order.begin(), order.end(), 0u);
    const size_t n_seeds = std::min<size_t>(8, order.size());
    std::partial_sort(order.begin(), order.begin() + (ptrdiff_t) n_seeds, order.end(),
        [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

    std::vector<uint32_t> frontier;
    for (size_t i = 0; i < n_seeds; ++i) {
        if (scores[order[i]] > 0.5f) {
            frontier.push_back(order[i]);
        }
    }

    for (int hop = 1; hop <= 4 && !frontier.empty(); ++hop) {
        const float hop_decay = std::pow(0.84f, (float) hop);
        std::vector<uint32_t> next_frontier;

        for (uint32_t u : frontier) {
            const auto & ru = records[u];

            // If u was superseded by a newer update and user wants current state, boost newer version!
            if (ru.superseded_by >= 0 && !wants_history) {
                const uint32_t v = (uint32_t) ru.superseded_by;
                const float propagated = scores[u] * 1.15f;
                if (propagated > scores[v]) {
                    scores[v] = propagated;
                    next_frontier.push_back(v);
                }
            }
            // If user wants history, follow prev_version_id
            if (ru.prev_version_id >= 0 && wants_history) {
                const uint32_t v = (uint32_t) ru.prev_version_id;
                const float propagated = scores[u] * hop_decay;
                if (propagated > scores[v]) {
                    scores[v] = propagated;
                    next_frontier.push_back(v);
                }
            }
            // Follow RHS entity references -> active definitions (multi-hop variable chains!)
            for (const auto & ent : ru.ref_entities) {
                auto it = entity_latest_rec.find(ent);
                if (it != entity_latest_rec.end() && it->second != u) {
                    const uint32_t v = it->second;
                    if (!records[v].retired || wants_history) {
                        const float propagated = scores[u] * hop_decay;
                        if (propagated > scores[v]) {
                            scores[v] = propagated;
                            next_frontier.push_back(v);
                        }
                    }
                }
            }
            // Follow explicit co-reference links
            for (uint32_t v : ru.linked_ids) {
                if (v < records.size() && (!records[v].retired || wants_history)) {
                    const float propagated = scores[u] * (0.72f * hop_decay);
                    if (propagated > scores[v]) {
                        scores[v] = propagated;
                        next_frontier.push_back(v);
                    }
                }
            }
        }
        frontier = std::move(next_frontier);
    }

    // Rank all positive-scoring records and greedily pack within max_token_budget
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return scores[a] != scores[b] ? (scores[a] > scores[b]) : (records[a].true_pos_start > records[b].true_pos_start);
    });

    const float top_score   = order.empty() ? 0.0f : scores[order[0]];
    const float score_floor = std::max(0.55f, 0.22f * top_score);

    std::vector<uint32_t> selected;
    uint32_t used_tokens = 0;
    for (uint32_t id : order) {
        if (scores[id] < score_floor) {
            break;
        }
        const uint32_t rec_toks = std::max<uint32_t>(1u, records[id].n_tokens_meta);
        if (used_tokens + rec_toks > max_token_budget) {
            if (selected.empty() && rec_toks > max_token_budget) {
                selected.push_back(id);
                break;
            }
            continue;
        }
        selected.push_back(id);
        used_tokens += rec_toks;
        if (used_tokens + 4 >= max_token_budget) {
            break;
        }
    }

    // Sort selected records chronologically so state updates flow causally
    std::sort(selected.begin(), selected.end(), [&](uint32_t a, uint32_t b) {
        return records[a].true_pos_start < records[b].true_pos_start;
    });

    for (uint32_t id : selected) {
        page_in(id);
    }
    return selected;
}

uint64_t llama_sgf_orbital_store::count_in_ram() const {
    uint64_t c = 0;
    for (const auto & r : records) {
        if (r.in_ram) c++;
    }
    return c;
}

uint64_t llama_sgf_orbital_store::count_on_disk() const {
    uint64_t c = 0;
    for (const auto & r : records) {
        if (!r.in_ram) c++;
    }
    return c;
}

// ============================================================================
// GGML Graph Input for Per-Layer SGF Gravitational Mass Bias
// ============================================================================

void llm_graph_input_sgf_bias::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);
    if (!engine || !bias || !bias->buffer) {
        return;
    }
    const int64_t n_kv     = bias->ne[0];
    const int64_t n_slices = bias->ne[3];
    if (n_kv <= 0 || n_slices <= 0) {
        return;
    }
    const int32_t * rows_ptr = nullptr;
    if (kv_rows && kv_rows->buffer && ggml_backend_buffer_is_host(kv_rows->buffer) && kv_rows->data &&
        kv_rows->ne[0] == n_kv && kv_rows->ne[1] == n_slices) {
        rows_ptr = (const int32_t *) kv_rows->data;
    }
    if (ggml_backend_buffer_is_host(bias->buffer) && bias->data) {
        engine->fill_layer_col_bias(il_kv, (float *) bias->data, n_kv, rows_ptr, n_slices);
    } else {
        std::vector<float> tmp((size_t) (n_kv * n_slices));
        engine->fill_layer_col_bias(il_kv, tmp.data(), n_kv, rows_ptr, n_slices);
        ggml_backend_tensor_set(bias, tmp.data(), 0, tmp.size() * sizeof(float));
    }
}

bool llm_graph_input_sgf_bias::can_reuse(const llm_graph_params & params) {
    GGML_UNUSED(params);
    return bias != nullptr;
}

ggml_tensor * llama_sgf_build_attn_mask_bias(
               ggml_context * ctx0,
           llm_graph_result * res,
           llama_sgf_engine * sgf,
        const llama_hparams & hparams,
        const llama_cparams & cparams,
                ggml_tensor * kq_mask,
                ggml_tensor * kv_rows,
                    int32_t   il) {
    if (!sgf || !sgf->is_active() || !kq_mask || ggml_nelements(kq_mask) == 0 || il < 0) {
        return kq_mask;
    }
    const int32_t il_kv = hparams.has_kv(il) ? il : (int32_t) hparams.kv_source(il);
    if (il_kv < 0) {
        return kq_mask;
    }

    const int64_t n_slices = kq_mask->ne[3];
    auto inp = std::make_unique<llm_graph_input_sgf_bias>(sgf, il_kv, kv_rows);
    inp->bias = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, kq_mask->ne[0], 1, 1, n_slices);
    ggml_set_input(inp->bias);
    ggml_format_name(inp->bias, "sgf_col_bias_%d", il);

    ggml_tensor * col_bias = inp->bias;
    res->add_input(std::move(inp));

    ggml_tensor * mask_f32 = kq_mask->type == GGML_TYPE_F32 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
    mask_f32 = ggml_add(ctx0, mask_f32, col_bias);
    return cparams.flash_attn ? ggml_cast(ctx0, mask_f32, GGML_TYPE_F16) : mask_f32;
}

// ============================================================================
// Main Two-Tier SGF Runtime Engine Implementation
// ============================================================================

static void sgf_dequant_row_to_f32(ggml_type type, const void * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
    } else {
        const auto * traits = ggml_get_type_traits(type);
        GGML_ASSERT(traits && traits->to_float && "missing to_float for KV cache type");
        traits->to_float(src, dst, n);
    }
}

static void sgf_quant_row_from_f32(ggml_type type, const float * src, void * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
    } else if (ggml_is_quantized(type)) {
        ggml_quantize_chunk(type, src, dst, 0, 1, n, nullptr);
    } else {
        const auto * traits = ggml_get_type_traits(type);
        GGML_ASSERT(traits && traits->from_float_ref && "missing from_float_ref for KV cache type");
        traits->from_float_ref(src, dst, n);
    }
}

static float sgf_compute_token_surprisal(const float * logits, int32_t n_vocab, llama_token target_tok) {
    if (!logits || n_vocab <= 0 || target_tok < 0 || target_tok >= n_vocab) {
        return -1.0f;
    }
    float max_l = logits[0];
    for (int32_t v = 1; v < n_vocab; ++v) {
        if (logits[v] > max_l) {
            max_l = logits[v];
        }
    }
    // Terms with (logits[v] - max_l) < -18.0f contribute < 1.5e-8 to Z; pruning them skips ~99% of expf calls.
    const float cutoff = max_l - 18.0f;
    float sum_exp = 0.0f;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        if (lv > cutoff) {
            sum_exp += std::expf(lv - max_l);
        }
    }
    const float log_z = max_l + std::logf(std::max(1e-20f, sum_exp));
    return std::max(0.0f, log_z - logits[target_tok]);
}

llama_sgf_engine::llama_sgf_engine(llama_context & lctx)
    : lctx(lctx), model(lctx.get_model()), hparams(lctx.get_model().hparams) {}

llama_sgf_engine::~llama_sgf_engine() {
    if (ctx_orbital) {
        llama_free(ctx_orbital);
        ctx_orbital = nullptr;
    }
}

bool llama_sgf_engine::init(bool no_alloc) {
    no_alloc_mode = no_alloc;
    const auto & cp = lctx.get_cparams();
    if (!cp.sgf_enabled || cp.embeddings || !cp.causal_attn) {
        return false;
    }

    llama_memory_t mem = lctx.get_memory();
    if (!mem) {
        return false;
    }

    if (auto * kv_plain = dynamic_cast<llama_kv_cache *>(mem)) {
        kv_base = kv_plain;
    } else if (auto * kv_iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        kv_base = kv_iswa->get_base();
        kv_swa  = kv_iswa->get_swa();
    } else if (auto * mem_hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
        kv_base  = mem_hyb->get_mem_attn();
        mem_recr = mem_hyb->get_mem_recr();
    } else if (auto * mem_hyb_iswa = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        kv_base  = mem_hyb_iswa->get_mem_attn()->get_base();
        kv_swa   = mem_hyb_iswa->get_mem_attn()->get_swa();
        mem_recr = mem_hyb_iswa->get_mem_recr();
    } else {
        LLAMA_LOG_WARN("%s: memory module type is not supported by SGF, falling back to standard KV\n", __func__);
        return false;
    }

    if (!kv_base) {
        return false;
    }

    n_anchor_max   = cp.sgf_n_anchor;
    n_wells_max    = cp.sgf_n_wells;
    n_recalled_max = cp.sgf_n_recalled;
    n_bridge_cap   = std::max<uint32_t>(8u, cp.sgf_n_bridge);
    n_window_cap   = std::max<uint32_t>(16u, cp.sgf_n_window);
    kv_size_phys   = kv_base->get_size();
    mass_bias_beta = cp.sgf_mass_bias;
    orbital_on     = cp.sgf_orbital_enabled;

    const uint32_t reserved_band = n_wells_max + n_recalled_max;
    if (reserved_band + n_window_cap + n_bridge_cap >= kv_size_phys) {
        LLAMA_LOG_WARN("%s: physical KV size (%u) too small for SGF bands (%u)\n",
                __func__, kv_size_phys, reserved_band + n_window_cap + n_bridge_cap);
        return false;
    }

    // Exclusively partition [0 .. G - 1] for Gist Wells and [G .. G + R_max - 1] for Recalled Pool
    kv_base->set_cell_alloc_min(reserved_band);

    orbital.configure(cp.sgf_orbital_ram_bytes, cp.sgf_orbital_path);

    kv_layer_ids.clear();
    layer_fields.clear();

    for (uint32_t il_u : kv_base->get_layer_ids()) {
        const int32_t il = (int32_t) il_u;
        if (!hparams.has_kv(il)) {
            continue;
        }
        kv_layer_ids.push_back(il);

        auto & lf = layer_fields[il];
        lf.init(il,
                hparams.n_head_kv(il),
                hparams.n_embd_head_k(il),
                hparams.n_embd_head_v(il),
                n_wells_max,
                kv_size_phys,
                mass_bias_beta);

        const llama_rope_params rp = model.get_rope_params(cp, il);
        lf.rope_spec.n_dims         = hparams.has_rope(il) ? rp.n_rot : 0;
        lf.rope_spec.n_offs         = rp.n_offs;
        lf.rope_spec.rope_type      = rp.type;
        lf.rope_spec.n_ctx_orig     = rp.n_ctx_orig;
        lf.rope_spec.freq_base      = rp.freq_base;
        lf.rope_spec.freq_scale     = rp.freq_scale;
        lf.rope_spec.ext_factor     = rp.ext_factor;
        lf.rope_spec.attn_factor    = rp.attn_factor != 0.0f ? rp.attn_factor : 1.0f;
        lf.rope_spec.beta_fast      = rp.beta_fast;
        lf.rope_spec.beta_slow      = rp.beta_slow;
        lf.rope_spec.n_rot_hadamard = kv_base->get_n_rot_k();

        if (!no_alloc) {
            if (rp.factors && rp.factors->buffer) {
                const int64_t nf = ggml_nelements(rp.factors);
                lf.host_freq_factors.resize((size_t) nf);
                std::vector<uint8_t> raw(ggml_nbytes(rp.factors));
                ggml_backend_tensor_get(rp.factors, raw.data(), 0, raw.size());
                sgf_dequant_row_to_f32(rp.factors->type, raw.data(), lf.host_freq_factors.data(), nf);
                lf.rope_spec.freq_factors = lf.host_freq_factors.data();
            }
            if (rp.k_norm && rp.k_norm->buffer) {
                const int64_t nk = ggml_nelements(rp.k_norm);
                lf.host_k_norm.resize((size_t) nk);
                std::vector<uint8_t> raw(ggml_nbytes(rp.k_norm));
                ggml_backend_tensor_get(rp.k_norm, raw.data(), 0, raw.size());
                sgf_dequant_row_to_f32(rp.k_norm->type, raw.data(), lf.host_k_norm.data(), nk);
                lf.rope_spec.k_norm = lf.host_k_norm.data();
            }
            if (ggml_tensor * ks = kv_base->get_k_scale(il)) {
                if (ks->buffer && ggml_nelements(ks) >= 1) {
                    ggml_backend_tensor_get(ks, &lf.k_scale_val, 0, sizeof(float));
                }
            }
            if (ggml_tensor * vs = kv_base->get_v_scale(il)) {
                if (vs->buffer && ggml_nelements(vs) >= 1) {
                    ggml_backend_tensor_get(vs, &lf.v_scale_val, 0, sizeof(float));
                }
            }
        }
    }

    active = !kv_layer_ids.empty();
    if (active && !no_alloc) {
        LLAMA_LOG_INFO("%s: SGF active — phys_cells=%u (anchor<=%u, wells=%u, recalled=%u, bridge=%u, window=%u), beta=%.2f, orbital=%s (%zu global KV layers)\n",
                __func__, kv_size_phys, n_anchor_max, n_wells_max, n_recalled_max, n_bridge_cap, n_window_cap,
                mass_bias_beta, orbital_on ? "on" : "off", kv_layer_ids.size());
    }
    return active;
}

void llama_sgf_engine::fill_layer_col_bias(int32_t il_kv, float * dst, int64_t n_kv, const int32_t * rows, int64_t n_slices) const {
    const int64_t total = n_kv * n_slices;
    auto it = layer_fields.find(il_kv);
    if (it == layer_fields.end()) {
        std::fill(dst, dst + total, 0.0f);
        return;
    }
    const auto & cb = it->second.col_bias;
    if (!rows) {
        for (int64_t s = 0; s < n_slices; ++s) {
            float * out = dst + s * n_kv;
            const int64_t n_copy = std::min<int64_t>(n_kv, (int64_t) cb.size());
            std::memcpy(out, cb.data(), (size_t) n_copy * sizeof(float));
            if (n_copy < n_kv) {
                std::fill(out + n_copy, out + n_kv, 0.0f);
            }
        }
    } else {
        const int64_t cb_sz = (int64_t) cb.size();
        for (int64_t idx = 0; idx < total; ++idx) {
            const int32_t cell_j = rows[idx];
            dst[idx] = (cell_j >= 0 && cell_j < cb_sz) ? cb[(size_t) cell_j] : 0.0f;
        }
    }
}

void llama_sgf_engine::clear_recalled_pool() {
    if (!kv_base) {
        return;
    }
    for (uint32_t r = 0; r < n_recalled_max; ++r) {
        kv_base->clear_sgf_cell(n_wells_max + r, 0);
    }
    n_recalled_active = 0;
}

void llama_sgf_engine::reset(bool clear_data) {
    internal_mem_op = true;
    if (llama_memory_t mem = lctx.get_memory()) {
        mem->clear(clear_data);
    }
    internal_mem_op = false;

    if (kv_base) {
        kv_base->set_cell_alloc_min(n_wells_max + n_recalled_max);
    }
    for (auto & kv : layer_fields) {
        kv.second.clear();
    }
    orbital.clear();
    live_tokens.clear();
    prev_step_logits.clear();
    has_prev_step_logits  = false;
    in_gravity_regime     = false;
    in_generation_phase   = false;
    turn_just_started     = false;
    turn_pending          = false;
    anchor_locked         = false;
    n_anchor_pinned       = 0;
    n_recalled_active     = 0;
    true_pos_next         = 0;
    frame_pos_next        = 0;
    stat_absorptions      = 0;
    stat_well_merges      = 0;
    stat_monopoly_releases= 0;
    stat_orbital_recalls  = 0;
    stat_rehydrated_tokens= 0;
}

void llama_sgf_engine::on_turn_begin() {
    turn_pending = true;
}

void llama_sgf_engine::on_memory_clear(bool data) {
    if (internal_mem_op) {
        if (llama_memory_t mem = lctx.get_memory()) {
            mem->clear(data);
        }
        return;
    }
    reset(data);
}

bool llama_sgf_engine::on_memory_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    llama_memory_t mem = lctx.get_memory();
    if (!mem) {
        return true;
    }
    if (internal_mem_op) {
        return mem->seq_rm(seq_id, p0, p1);
    }
    if ((seq_id < 0 || seq_id == 0) && p0 <= 0 && p1 < 0) {
        reset(false);
        return true;
    }
    if (seq_id != 0) {
        return mem->seq_rm(seq_id, p0, p1);
    }
    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 >= 0 && p0 >= p1) {
        return true;
    }
    if (p1 < 0 && (uint64_t) p0 >= true_pos_next) {
        // Common server pre-batch call: slot.mem.seq_rm(slot.id, pos_next, -1)
        return true;
    }
    // Partial tail rollback (e.g. common_context_can_seq_rm or TAG_PROMPT_LOGITS n_past--)
    if (p1 < 0 && mem_recr == nullptr && !live_tokens.empty()) {
        // Verify every token with true_pos >= p0 is still live (not yet absorbed into wells)
        uint64_t earliest_non_anchor = std::numeric_limits<uint64_t>::max();
        for (const auto & e : live_tokens) {
            if (!e.is_anchor) {
                earliest_non_anchor = std::min(earliest_non_anchor, e.true_pos);
                break;
            }
        }
        const bool can_rewind_live = (!in_gravity_regime) || ((uint64_t) p0 >= earliest_non_anchor);
        if (can_rewind_live) {
            while (!live_tokens.empty() && live_tokens.back().true_pos >= (uint64_t) p0) {
                const auto back = live_tokens.back();
                kv_base->clear_sgf_cell(back.cell_idx, 0);
                if (kv_swa) {
                    kv_swa->seq_rm(0, back.frame_pos, back.frame_pos + 1);
                }
                if (back.is_anchor && n_anchor_pinned > 0) {
                    n_anchor_pinned--;
                }
                live_tokens.pop_back();
            }
            true_pos_next  = (uint64_t) p0;
            frame_pos_next = live_tokens.empty() ? 0 : (live_tokens.back().frame_pos + 1);
            if (in_gravity_regime && live_tokens.size() == n_anchor_pinned) {
                frame_pos_next = (llama_pos) (n_anchor_pinned + n_wells_max + n_recalled_max);
            }
            has_prev_step_logits = false;
            return true;
        }
    }
    return false;
}

llama_pos llama_sgf_engine::on_memory_seq_pos_min(llama_seq_id seq_id) const {
    if (seq_id == 0) {
        return true_pos_next > 0 ? 0 : -1;
    }
    llama_memory_t mem = lctx.get_memory();
    return mem ? mem->seq_pos_min(seq_id) : -1;
}

llama_pos llama_sgf_engine::on_memory_seq_pos_max(llama_seq_id seq_id) const {
    if (seq_id == 0) {
        return true_pos_next > 0 ? (llama_pos) (true_pos_next - 1) : -1;
    }
    llama_memory_t mem = lctx.get_memory();
    return mem ? mem->seq_pos_max(seq_id) : -1;
}

bool llama_sgf_engine::is_sink_or_structural_token(llama_token tok, const std::string & piece) const {
    const llama_vocab * vocab = &model.vocab;
    if (tok == LLAMA_TOKEN_NULL) {
        return true;
    }
    if (llama_vocab_is_control(vocab, tok) || llama_vocab_is_eog(vocab, tok)) {
        return true;
    }
    if (tok == llama_vocab_bos(vocab) || tok == llama_vocab_eos(vocab) ||
        tok == llama_vocab_eot(vocab) || tok == llama_vocab_pad(vocab)) {
        return true;
    }
    if (piece.size() >= 4 && piece.front() == '<' && piece.back() == '>' &&
        (piece.find('|') != std::string::npos || piece.find('/') != std::string::npos)) {
        return true;
    }
    bool has_alnum = false;
    for (unsigned char ch : piece) {
        if (std::isalnum(ch) || ch >= 0x80) {
            has_alnum = true;
            break;
        }
    }
    return !has_alnum;
}

void llama_sgf_engine::read_kv_cell_pre_rope(
        const llama_kv_cache        * kv,
              int32_t                 il,
              uint32_t                cell_idx,
              float                   pos_stored,
        const llama_sgf_layer_field & lf,
              float                 * out_k_pre,
              float                 * out_v) const {
    ggml_tensor * tk = kv->get_k_storage(il);
    ggml_tensor * tv = kv->get_v_storage(il);
    GGML_ASSERT(tk && tv);

    // 1. Read & dequantize K row -> undo k_scale -> undo Hadamard + k_norm + RoPE per head
    const size_t row_bytes_k = ggml_row_size(tk->type, lf.n_embd_k_gqa);
    std::vector<uint8_t> raw_k(row_bytes_k);
    ggml_backend_tensor_get(tk, raw_k.data(), (size_t) cell_idx * tk->nb[1], row_bytes_k);

    std::vector<float> k_post(lf.n_embd_k_gqa);
    sgf_dequant_row_to_f32(tk->type, raw_k.data(), k_post.data(), lf.n_embd_k_gqa);
    if (lf.k_scale_val != 1.0f) {
        for (uint32_t d = 0; d < lf.n_embd_k_gqa; ++d) {
            k_post[d] *= lf.k_scale_val;
        }
    }

    // Use kv's actual Hadamard rotation dim (ctx_orbital may use F16 unrotated KV while main uses Q4_0 Hadamard!)
    llama_sgf_rope_spec spec = lf.rope_spec;
    spec.n_rot_hadamard      = kv->get_n_rot_k();

    for (uint32_t h = 0; h < lf.n_head_kv; ++h) {
        llama_sgf_head_post_to_pre_rope(
                k_post.data() + (size_t) h * lf.head_dim_k,
                out_k_pre     + (size_t) h * lf.head_dim_k,
                lf.head_dim_k,
                pos_stored,
                spec);
    }

    // 2. Read & dequantize V row (supporting both !v_trans contiguous and v_trans strided layouts)
    if (!kv->get_is_v_trans()) {
        const size_t row_bytes_v = ggml_row_size(tv->type, lf.n_embd_v_gqa);
        std::vector<uint8_t> raw_v(row_bytes_v);
        ggml_backend_tensor_get(tv, raw_v.data(), (size_t) cell_idx * tv->nb[1], row_bytes_v);
        sgf_dequant_row_to_f32(tv->type, raw_v.data(), out_v, lf.n_embd_v_gqa);
    } else {
        const uint32_t kv_sz      = kv->get_size();
        const size_t   elem_bytes = ggml_type_size(tv->type);
        std::vector<uint8_t> elem_buf(elem_bytes);
        for (uint32_t d = 0; d < lf.n_embd_v_gqa; ++d) {
            const size_t off = ((size_t) d * kv_sz + cell_idx) * elem_bytes;
            ggml_backend_tensor_get(tv, elem_buf.data(), off, elem_bytes);
            sgf_dequant_row_to_f32(tv->type, elem_buf.data(), out_v + d, 1);
        }
    }

    if (lf.v_scale_val != 1.0f) {
        for (uint32_t d = 0; d < lf.n_embd_v_gqa; ++d) {
            out_v[d] *= lf.v_scale_val;
        }
    }
    const uint32_t v_rot_dim = kv->get_n_rot_v();
    if (v_rot_dim > 0) {
        for (uint32_t h = 0; h < lf.n_head_kv; ++h) {
            llama_sgf_fwht_block_inplace(out_v + (size_t) h * lf.head_dim_v, lf.head_dim_v, v_rot_dim);
        }
    }
}

void llama_sgf_engine::write_kv_cell_from_pre_rope(
              llama_kv_cache        * kv,
              int32_t                 il,
              uint32_t                cell_idx,
              float                   pos_target,
        const llama_sgf_layer_field & lf,
        const float                 * in_k_pre,
        const float                 * in_v) const {
    ggml_tensor * tk = kv->get_k_storage(il);
    ggml_tensor * tv = kv->get_v_storage(il);
    GGML_ASSERT(tk && tv);

    // 1. Forward RoPE at continuous pos_target -> k_norm -> Hadamard -> /k_scale -> quantize
    llama_sgf_rope_spec spec = lf.rope_spec;
    spec.n_rot_hadamard      = kv->get_n_rot_k();

    std::vector<float> k_post(lf.n_embd_k_gqa);
    for (uint32_t h = 0; h < lf.n_head_kv; ++h) {
        llama_sgf_head_pre_to_post_rope(
                in_k_pre      + (size_t) h * lf.head_dim_k,
                k_post.data() + (size_t) h * lf.head_dim_k,
                lf.head_dim_k,
                pos_target,
                spec);
    }
    if (lf.k_scale_val != 1.0f && std::fabs(lf.k_scale_val) > 1e-12f) {
        const float inv_s = 1.0f / lf.k_scale_val;
        for (uint32_t d = 0; d < lf.n_embd_k_gqa; ++d) {
            k_post[d] *= inv_s;
        }
    }

    const size_t row_bytes_k = ggml_row_size(tk->type, lf.n_embd_k_gqa);
    std::vector<uint8_t> raw_k(row_bytes_k);
    sgf_quant_row_from_f32(tk->type, k_post.data(), raw_k.data(), lf.n_embd_k_gqa);
    ggml_backend_tensor_set(tk, raw_k.data(), (size_t) cell_idx * tk->nb[1], row_bytes_k);

    // 2. Forward Hadamard on V -> /v_scale -> quantize & write
    std::vector<float> v_post(in_v, in_v + lf.n_embd_v_gqa);
    const uint32_t v_rot_dim = kv->get_n_rot_v();
    if (v_rot_dim > 0) {
        for (uint32_t h = 0; h < lf.n_head_kv; ++h) {
            llama_sgf_fwht_block_inplace(v_post.data() + (size_t) h * lf.head_dim_v, lf.head_dim_v, v_rot_dim);
        }
    }
    if (lf.v_scale_val != 1.0f && std::fabs(lf.v_scale_val) > 1e-12f) {
        const float inv_s = 1.0f / lf.v_scale_val;
        for (uint32_t d = 0; d < lf.n_embd_v_gqa; ++d) {
            v_post[d] *= inv_s;
        }
    }

    if (!kv->get_is_v_trans()) {
        const size_t row_bytes_v = ggml_row_size(tv->type, lf.n_embd_v_gqa);
        std::vector<uint8_t> raw_v(row_bytes_v);
        sgf_quant_row_from_f32(tv->type, v_post.data(), raw_v.data(), lf.n_embd_v_gqa);
        ggml_backend_tensor_set(tv, raw_v.data(), (size_t) cell_idx * tv->nb[1], row_bytes_v);
    } else {
        const uint32_t kv_sz      = kv->get_size();
        const size_t   elem_bytes = ggml_type_size(tv->type);
        std::vector<uint8_t> elem_buf(elem_bytes);
        for (uint32_t d = 0; d < lf.n_embd_v_gqa; ++d) {
            sgf_quant_row_from_f32(tv->type, v_post.data() + d, elem_buf.data(), 1);
            const size_t off = ((size_t) d * kv_sz + cell_idx) * elem_bytes;
            ggml_backend_tensor_set(tv, elem_buf.data(), off, elem_bytes);
        }
    }
}

void llama_sgf_engine::sync_live_cells_from_kv(llama_seq_id seq_id) {
    const auto & cells = kv_base->get_cells(seq_id);
    std::unordered_map<llama_pos, uint32_t> pos_to_cell;
    pos_to_cell.reserve(live_tokens.size() + 16);
    for (uint32_t c = kv_base->get_cell_alloc_min(); c < cells.size(); ++c) {
        if (!cells.is_empty(c) && cells.seq_has(c, seq_id)) {
            pos_to_cell[cells.pos_get(c)] = c;
        }
    }
    for (auto & e : live_tokens) {
        auto it = pos_to_cell.find(e.frame_pos);
        if (it != pos_to_cell.end()) {
            e.cell_idx = it->second;
        }
    }
}

bool llama_sgf_engine::absorb_overflow_and_shift(llama_seq_id seq_id) {
    if (live_tokens.size() <= n_anchor_pinned) {
        return true;
    }
    const size_t n_non_anchor = live_tokens.size() - n_anchor_pinned;
    if (n_non_anchor < (size_t) n_window_cap + n_bridge_cap) {
        return true;
    }

    lctx.synchronize();
    sync_live_cells_from_kv(seq_id);

    const size_t n_evict = n_non_anchor - n_window_cap;
    std::vector<live_tok_entry> evicted;
    evicted.reserve(n_evict);

    auto it_start = live_tokens.begin() + (ptrdiff_t) n_anchor_pinned;
    for (size_t i = 0; i < n_evict; ++i) {
        evicted.push_back(*(it_start + (ptrdiff_t) i));
    }
    live_tokens.erase(it_start, it_start + (ptrdiff_t) n_evict);

    // Detokenize pieces once for sink filtering & Tier 2 Orbital statement segmentation
    std::vector<std::string> pieces(n_evict);
    std::vector<bool>        is_sink(n_evict, false);
    for (size_t i = 0; i < n_evict; ++i) {
        char buf[128];
        const int32_t n = llama_token_to_piece(&model.vocab, evicted[i].tok, buf, sizeof(buf), 0, true);
        if (n > 0) {
            pieces[i].assign(buf, (size_t) std::min<int32_t>(n, (int32_t) sizeof(buf)));
        }
        is_sink[i] = is_sink_or_structural_token(evicted[i].tok, pieces[i]);
        if (orbital_on && !llama_vocab_is_control(&model.vocab, evicted[i].tok) &&
            !llama_vocab_is_eog(&model.vocab, evicted[i].tok)) {
            orbital.push_evicted_token(evicted[i].tok, pieces[i], evicted[i].true_pos, evicted[i].surprisal);
        }
    }

    const float g_far      = (float) n_anchor_pinned;
    const float g_near     = (float) (n_anchor_pinned + n_wells_max - 1);
    const float t_frontier = (float) true_pos_next;

    // 1. Read non-sink evicted KV rows sequentially from backend tensors into per-layer staging buffers
    std::vector<size_t> keep_ev_idxs;
    keep_ev_idxs.reserve(n_evict);
    for (size_t i = 0; i < n_evict; ++i) {
        if (!is_sink[i]) {
            keep_ev_idxs.push_back(i);
        }
    }

    const size_t n_layers_kv = kv_layer_ids.size();
    const size_t n_keep_ev   = keep_ev_idxs.size();
    std::vector<std::vector<float>> staged_k(n_layers_kv);
    std::vector<std::vector<float>> staged_v(n_layers_kv);

    for (size_t li = 0; li < n_layers_kv; ++li) {
        const int32_t il = kv_layer_ids[li];
        const auto &  lf = layer_fields.at(il);
        staged_k[li].resize(n_keep_ev * lf.n_embd_k_gqa);
        staged_v[li].resize(n_keep_ev * lf.n_embd_v_gqa);
        for (size_t ki = 0; ki < n_keep_ev; ++ki) {
            const size_t ev_i = keep_ev_idxs[ki];
            read_kv_cell_pre_rope(
                    kv_base, il, evicted[ev_i].cell_idx, (float) evicted[ev_i].frame_pos, lf,
                    staged_k[li].data() + ki * lf.n_embd_k_gqa,
                    staged_v[li].data() + ki * lf.n_embd_v_gqa);
        }
    }

    // 2. Absorb, merge, re-rotate, and quantize Gist Wells [0 .. n_w - 1] in parallel across CPU threads
    const bool bulk_v_contig = !kv_base->get_is_v_trans();
    std::vector<std::vector<uint8_t>> packed_wells_k(n_layers_kv);
    std::vector<std::vector<uint8_t>> packed_wells_v(n_layers_kv);
    std::vector<uint64_t>             layer_merges(n_layers_kv, 0);
    std::vector<uint64_t>             layer_monos (n_layers_kv, 0);

    auto process_layer_range = [&](size_t l_beg, size_t l_end) {
        for (size_t li = l_beg; li < l_end; ++li) {
            const int32_t il = kv_layer_ids[li];
            auto &        lf = layer_fields.at(il);

            for (size_t ki = 0; ki < n_keep_ev; ++ki) {
                const size_t ev_i = keep_ev_idxs[ki];
                lf.absorb_token(
                        staged_k[li].data() + ki * lf.n_embd_k_gqa,
                        staged_v[li].data() + ki * lf.n_embd_v_gqa,
                        (float) evicted[ev_i].true_pos);
            }

            auto [n_m, n_mono] = lf.reduce_to_budget(t_frontier);
            layer_merges[li]   = n_m;
            layer_monos[li]    = n_mono;

            lf.update_frame_and_bias(t_frontier, g_far, g_near);

            const uint32_t n_w = (uint32_t) lf.wells.size();
            if (n_w == 0) {
                continue;
            }

            ggml_tensor * tk = kv_base->get_k_storage(il);
            ggml_tensor * tv = kv_base->get_v_storage(il);
            const size_t stride_k = tk->nb[1];
            packed_wells_k[li].assign((size_t) n_w * stride_k, 0);

            llama_sgf_rope_spec spec = lf.rope_spec;
            spec.n_rot_hadamard      = kv_base->get_n_rot_k();
            const uint32_t v_rot_dim = kv_base->get_n_rot_v();

            std::vector<float> k_post(lf.n_embd_k_gqa);
            std::vector<float> v_post(lf.n_embd_v_gqa);

            size_t stride_v = 0;
            if (bulk_v_contig) {
                stride_v = tv->nb[1];
                packed_wells_v[li].assign((size_t) n_w * stride_v, 0);
            }

            for (uint32_t w = 0; w < n_w; ++w) {
                for (uint32_t h = 0; h < lf.n_head_kv; ++h) {
                    llama_sgf_head_pre_to_post_rope(
                            lf.wells[w].k_pre.data() + (size_t) h * lf.head_dim_k,
                            k_post.data()            + (size_t) h * lf.head_dim_k,
                            lf.head_dim_k,
                            lf.wells[w].x_frame,
                            spec);
                }
                if (lf.k_scale_val != 1.0f && std::fabs(lf.k_scale_val) > 1e-12f) {
                    const float inv_s = 1.0f / lf.k_scale_val;
                    for (uint32_t d = 0; d < lf.n_embd_k_gqa; ++d) {
                        k_post[d] *= inv_s;
                    }
                }
                sgf_quant_row_from_f32(tk->type, k_post.data(), packed_wells_k[li].data() + (size_t) w * stride_k, lf.n_embd_k_gqa);

                if (bulk_v_contig) {
                    std::memcpy(v_post.data(), lf.wells[w].v_vec.data(), lf.n_embd_v_gqa * sizeof(float));
                    if (v_rot_dim > 0) {
                        for (uint32_t h = 0; h < lf.n_head_kv; ++h) {
                            llama_sgf_fwht_block_inplace(v_post.data() + (size_t) h * lf.head_dim_v, lf.head_dim_v, v_rot_dim);
                        }
                    }
                    if (lf.v_scale_val != 1.0f && std::fabs(lf.v_scale_val) > 1e-12f) {
                        const float inv_s = 1.0f / lf.v_scale_val;
                        for (uint32_t d = 0; d < lf.n_embd_v_gqa; ++d) {
                            v_post[d] *= inv_s;
                        }
                    }
                    sgf_quant_row_from_f32(tv->type, v_post.data(), packed_wells_v[li].data() + (size_t) w * stride_v, lf.n_embd_v_gqa);
                }
            }
        }
    };

    const size_t n_workers = std::min<size_t>(n_layers_kv, std::max<size_t>(1, (size_t) std::min<int32_t>(8, lctx.get_cparams().n_threads_batch)));
    if (n_workers <= 1) {
        process_layer_range(0, n_layers_kv);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_workers);
        for (size_t t = 0; t < n_workers; ++t) {
            const size_t lb = (t * n_layers_kv) / n_workers;
            const size_t le = ((t + 1) * n_layers_kv) / n_workers;
            if (lb < le) {
                pool.emplace_back(process_layer_range, lb, le);
            }
        }
        for (auto & th : pool) {
            th.join();
        }
    }

    // 3. Bulk-commit packed Gist Wells [0 .. n_w - 1] to backend KV storage (1 tensor_set per tensor instead of n_w)
    for (size_t li = 0; li < n_layers_kv; ++li) {
        stat_well_merges       += layer_merges[li];
        stat_monopoly_releases += layer_monos[li];

        const int32_t  il  = kv_layer_ids[li];
        const auto &   lf  = layer_fields.at(il);
        const uint32_t n_w = (uint32_t) lf.wells.size();
        if (n_w == 0) {
            continue;
        }
        ggml_tensor * tk = kv_base->get_k_storage(il);
        ggml_tensor * tv = kv_base->get_v_storage(il);
        ggml_backend_tensor_set(tk, packed_wells_k[li].data(), 0, packed_wells_k[li].size());
        if (bulk_v_contig) {
            ggml_backend_tensor_set(tv, packed_wells_v[li].data(), 0, packed_wells_v[li].size());
        } else {
            for (uint32_t w = 0; w < n_w; ++w) {
                write_kv_cell_from_pre_rope(
                        kv_base, il, w, lf.wells[w].x_frame, lf,
                        lf.wells[w].k_pre.data(), lf.wells[w].v_vec.data());
            }
        }
    }

    // Update cell metadata for Gist Wells [0 .. n_wells_max - 1]
    if (!kv_layer_ids.empty()) {
        const auto & lf0 = layer_fields.at(kv_layer_ids[0]);
        const uint32_t n_w = (uint32_t) lf0.wells.size();
        for (uint32_t w = 0; w < n_wells_max; ++w) {
            if (w < n_w) {
                const llama_pos p_cell = std::max<llama_pos>(
                        (llama_pos) n_anchor_pinned,
                        std::min<llama_pos>((llama_pos) (n_anchor_pinned + n_wells_max - 1),
                                            (llama_pos) std::floor(lf0.wells[w].x_frame)));
                kv_base->set_sgf_cell(w, seq_id, p_cell, LLAMA_TOKEN_NULL);
            } else {
                kv_base->clear_sgf_cell(w, 0);
            }
        }
    }

    // Free evicted live cells from kv_base
    for (const auto & ev : evicted) {
        kv_base->clear_sgf_cell(ev.cell_idx, 0);
    }

    // Shift remaining live Window tokens to fixed bounded frame start: A + G + R_max
    in_gravity_regime = true;
    const llama_pos p_target_first = (llama_pos) (n_anchor_pinned + n_wells_max + n_recalled_max);
    if (live_tokens.size() > n_anchor_pinned) {
        const llama_pos p_old_first = live_tokens[n_anchor_pinned].frame_pos;
        const llama_pos delta       = p_target_first - p_old_first;

        if (delta != 0) {
            for (size_t i = n_anchor_pinned; i < live_tokens.size(); ++i) {
                kv_base->shift_sgf_cell(live_tokens[i].cell_idx, delta, 0);
                live_tokens[i].frame_pos += delta;
            }
            kv_base->apply_sgf_shift(&lctx);

            if (kv_swa) {
                const llama_pos p_min_keep = std::max<llama_pos>(p_old_first, delta < 0 ? (-delta) : 0);
                const llama_pos max_keep   = (llama_pos) std::max<uint32_t>(hparams.n_swa, n_window_cap + n_bridge_cap);
                kv_swa->shift_sgf_all(seq_id, p_min_keep, delta, max_keep);
                kv_swa->apply_sgf_shift(&lctx);
            }

            if (mem_recr) {
                const llama_pos p_recr_cur = mem_recr->seq_pos_max(seq_id);
                const llama_pos p_new_last = live_tokens.back().frame_pos;
                if (p_recr_cur >= 0 && p_new_last != p_recr_cur) {
                    mem_recr->seq_add(seq_id, 0, -1, p_new_last - p_recr_cur);
                }
            }
        }
        frame_pos_next = live_tokens.back().frame_pos + 1;
    } else {
        frame_pos_next = p_target_first;
    }

    stat_absorptions++;
    return true;
}

bool llama_sgf_engine::ensure_orbital_context() {
    if (ctx_orbital) {
        return true;
    }
    const auto & cp = lctx.get_cparams();
    llama_context_params p = llama_context_default_params();
    const uint32_t orb_ctx = GGML_PAD(32u + n_recalled_max + 32u, 256u);

    p.n_ctx               = orb_ctx;
    p.n_batch             = orb_ctx;
    p.n_ubatch            = orb_ctx;
    p.n_seq_max           = 1;
    p.n_threads           = cp.n_threads;
    p.n_threads_batch     = cp.n_threads_batch;
    p.rope_scaling_type   = cp.rope_scaling_type;
    p.rope_freq_base      = cp.rope_freq_base;
    p.rope_freq_scale     = cp.rope_freq_scale;
    p.yarn_ext_factor     = cp.yarn_ext_factor;
    p.yarn_attn_factor    = cp.yarn_attn_factor;
    p.yarn_beta_fast      = cp.yarn_beta_fast;
    p.yarn_beta_slow      = cp.yarn_beta_slow;
    p.yarn_orig_ctx       = cp.n_ctx_orig_yarn;
    p.type_k              = GGML_TYPE_F16;
    p.type_v              = GGML_TYPE_F16;
    p.offload_kqv         = cp.offload_kqv;
    p.op_offload          = cp.op_offload;
    p.flash_attn_type     = cp.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.sgf_enabled         = false;
    p.sgf_orbital_enabled = false;

    ctx_orbital = llama_init_from_model(const_cast<llama_model *>(&model), p);
    if (!ctx_orbital) {
        LLAMA_LOG_WARN("%s: failed to allocate secondary ctx_orbital for Tier 2 KV Rehydration\n", __func__);
        return false;
    }
    return true;
}

bool llama_sgf_engine::run_orbital_recall_and_rehydrate(
        const std::vector<llama_token> & query_tokens, llama_seq_id seq_id) {
    clear_recalled_pool();
    if (!orbital_on || orbital.size() == 0 || query_tokens.empty() || n_recalled_max == 0) {
        return false;
    }

    // Detokenize query text for multi-signal Orbital selection
    std::string q_text;
    q_text.reserve(query_tokens.size() * 5);
    for (llama_token t : query_tokens) {
        if (llama_vocab_is_control(&model.vocab, t) || llama_vocab_is_eog(&model.vocab, t)) {
            continue;
        }
        char buf[128];
        const int32_t n = llama_token_to_piece(&model.vocab, t, buf, sizeof(buf), 0, false);
        if (n > 0) {
            q_text.append(buf, (size_t) std::min<int32_t>(n, (int32_t) sizeof(buf)));
        }
    }
    if (q_text.empty()) {
        return false;
    }

    const auto selected_ids = orbital.select_for_query(q_text, n_recalled_max, true_pos_next);
    if (selected_ids.empty()) {
        return false;
    }

    // Assemble recalled token sequence within [0 .. n_recalled_max]
    std::vector<llama_token> recalled_toks;
    recalled_toks.reserve(n_recalled_max);
    const llama_token nl_tok = llama_vocab_nl(&model.vocab);

    for (uint32_t id : selected_ids) {
        const auto & rec = orbital.get_record(id);
        if (!recalled_toks.empty() && recalled_toks.size() + rec.tokens.size() > n_recalled_max) {
            continue;
        }
        for (llama_token t : rec.tokens) {
            if (recalled_toks.size() >= n_recalled_max) {
                break;
            }
            recalled_toks.push_back(t);
        }
        if (recalled_toks.size() < n_recalled_max && nl_tok != LLAMA_TOKEN_NULL &&
            (recalled_toks.empty() || recalled_toks.back() != nl_tok)) {
            recalled_toks.push_back(nl_tok);
        }
        if (recalled_toks.size() >= n_recalled_max) {
            break;
        }
    }
    if (recalled_toks.empty()) {
        return false;
    }

    // Ensure main context has transitioned to bounded gravity frame so [A+G .. A+G+R_max-1] is free!
    if (!in_gravity_regime) {
        lctx.synchronize();
        sync_live_cells_from_kv(seq_id);
        in_gravity_regime = true;
        const llama_pos p_target_first = (llama_pos) (n_anchor_pinned + n_wells_max + n_recalled_max);
        if (live_tokens.size() > n_anchor_pinned) {
            const llama_pos p_old_first = live_tokens[n_anchor_pinned].frame_pos;
            const llama_pos delta       = p_target_first - p_old_first;
            if (delta != 0) {
                for (size_t i = n_anchor_pinned; i < live_tokens.size(); ++i) {
                    kv_base->shift_sgf_cell(live_tokens[i].cell_idx, delta, 0);
                    live_tokens[i].frame_pos += delta;
                }
                kv_base->apply_sgf_shift(&lctx);
                if (kv_swa) {
                    const llama_pos p_min_keep = std::max<llama_pos>(p_old_first, delta < 0 ? (-delta) : 0);
                    const llama_pos max_keep   = (llama_pos) std::max<uint32_t>(hparams.n_swa, n_window_cap + n_bridge_cap);
                    kv_swa->shift_sgf_all(seq_id, p_min_keep, delta, max_keep);
                    kv_swa->apply_sgf_shift(&lctx);
                }
                if (mem_recr) {
                    const llama_pos p_recr_cur = mem_recr->seq_pos_max(seq_id);
                    const llama_pos p_new_last = live_tokens.back().frame_pos;
                    if (p_recr_cur >= 0 && p_new_last != p_recr_cur) {
                        mem_recr->seq_add(seq_id, 0, -1, p_new_last - p_recr_cur);
                    }
                }
            }
            frame_pos_next = live_tokens.back().frame_pos + 1;
        } else {
            frame_pos_next = p_target_first;
        }
    }

    if (!ensure_orbital_context()) {
        return false;
    }

    // Evaluate [small anchor/BOS prefix + recalled_toks] at contiguous positions 0 .. n_pref + n_rec - 1
    // through unmodified model weights in ctx_orbital!
    llama_memory_t orb_mem = llama_get_memory(ctx_orbital);
    llama_memory_clear(orb_mem, false);

    std::vector<llama_token> prefix_toks;
    const uint32_t n_pref_cap = std::min<uint32_t>(8u, n_anchor_pinned);
    for (uint32_t i = 0; i < n_pref_cap; ++i) {
        prefix_toks.push_back(live_tokens[i].tok);
    }
    if (prefix_toks.empty()) {
        const llama_token bos = llama_vocab_bos(&model.vocab);
        if (bos != LLAMA_TOKEN_NULL) {
            prefix_toks.push_back(bos);
        }
    }

    const uint32_t n_pref = (uint32_t) prefix_toks.size();
    const uint32_t n_rec  = (uint32_t) recalled_toks.size();
    const uint32_t n_tot  = n_pref + n_rec;

    llama_batch_ext orb_batch(ctx_orbital);
    for (uint32_t i = 0; i < n_tot; ++i) {
        const llama_token tid = (i < n_pref) ? prefix_toks[i] : recalled_toks[i - n_pref];
        const int32_t b_idx   = orb_batch.add_token(0);
        orb_batch.set_token_id(b_idx, tid);

        const llama_pos fp = (llama_pos) i;
        llama_pos pos_arr[GGML_MROPE_SECTIONS] = { fp, fp, fp, orb_batch.n_pos_per_embd >= 4 ? 0 : fp };
        orb_batch.set_token_pos(b_idx, pos_arr);
        orb_batch.set_output(b_idx, i + 1 == n_tot);
    }

    const int rc = ctx_orbital->decode_internal(orb_batch);
    if (rc != 0) {
        return false;
    }
    ctx_orbital->synchronize();

    // Locate kv_base inside ctx_orbital
    llama_kv_cache * orb_kv = nullptr;
    if (auto * p = dynamic_cast<llama_kv_cache *>(orb_mem)) {
        orb_kv = p;
    } else if (auto * p = dynamic_cast<llama_kv_cache_iswa *>(orb_mem)) {
        orb_kv = p->get_base();
    } else if (auto * p = dynamic_cast<llama_memory_hybrid *>(orb_mem)) {
        orb_kv = p->get_mem_attn();
    } else if (auto * p = dynamic_cast<llama_memory_hybrid_iswa *>(orb_mem)) {
        orb_kv = p->get_mem_attn()->get_base();
    }
    if (!orb_kv) {
        return false;
    }

    // Map position -> cell in orb_kv
    const auto & orb_cells = orb_kv->get_cells(0);
    std::vector<int32_t> pos_to_orb_cell(n_tot, -1);
    for (uint32_t c = 0; c < orb_cells.size(); ++c) {
        if (!orb_cells.is_empty(c) && orb_cells.seq_has(c, 0)) {
            const llama_pos p = orb_cells.pos_get(c);
            if (p >= 0 && (uint32_t) p < n_tot) {
                pos_to_orb_cell[(size_t) p] = (int32_t) c;
            }
        }
    }

    // Copy rehydrated (K_pre, V) from ctx_orbital -> main kv_base Recalled Pool [G .. G + n_rec - 1]
    // rotated to target bounded-frame positions [A + G .. A + G + n_rec - 1]!
    const llama_pos p_rec_base = (llama_pos) (n_anchor_pinned + n_wells_max);

    for (int32_t il : kv_layer_ids) {
        const auto & lf = layer_fields.at(il);
        std::vector<float> k_pre(lf.n_embd_k_gqa);
        std::vector<float> v_vec(lf.n_embd_v_gqa);

        for (uint32_t r = 0; r < n_rec; ++r) {
            const uint32_t src_pos  = n_pref + r;
            const int32_t  src_cell = pos_to_orb_cell[src_pos];
            if (src_cell < 0) {
                continue;
            }
            read_kv_cell_pre_rope(orb_kv, il, (uint32_t) src_cell, (float) src_pos,
                                  lf, k_pre.data(), v_vec.data());
            write_kv_cell_from_pre_rope(kv_base, il, n_wells_max + r, (float) (p_rec_base + (llama_pos) r),
                                        lf, k_pre.data(), v_vec.data());
        }
    }

    for (uint32_t r = 0; r < n_rec; ++r) {
        kv_base->set_sgf_cell(n_wells_max + r, seq_id, p_rec_base + (llama_pos) r, recalled_toks[r]);
    }
    n_recalled_active       = n_rec;
    stat_orbital_recalls   += 1;
    stat_rehydrated_tokens += n_rec;
    return true;
}

int llama_sgf_engine::decode_stream_span(
              llama_context   * ctx,
        const llama_batch_ext & batch_inp,
              size_t            idx_begin,
              size_t            idx_end,
              bool              capture_chunk_surprisal,
              std::vector<std::pair<int32_t, std::vector<float>>> & saved_outputs) {
    const llama_seq_id seq_id = 0;
    const int32_t n_vocab = model.vocab.n_tokens();

    size_t cursor = idx_begin;
    while (cursor < idx_end) {
        // Compress overflow before inserting new chunk if live window + bridge reached threshold
        if (live_tokens.size() > n_anchor_pinned &&
            (live_tokens.size() - n_anchor_pinned) >= (size_t) n_window_cap + n_bridge_cap) {
            absorb_overflow_and_shift(seq_id);
        }

        // Determine safe chunk size within bounded frame and ubatch capacity
        const size_t n_non_anchor = live_tokens.size() > n_anchor_pinned ? (live_tokens.size() - n_anchor_pinned) : 0;
        size_t max_step = n_bridge_cap;
        if (!in_gravity_regime && live_tokens.size() < (size_t) n_anchor_max + n_window_cap) {
            const size_t room_to_window = ((size_t) n_anchor_max + n_window_cap) - live_tokens.size();
            max_step = std::min<size_t>(ctx->n_ubatch(), std::max<size_t>(n_bridge_cap, room_to_window));
        } else {
            const size_t cap_before_absorb = (size_t) n_window_cap + n_bridge_cap;
            const size_t room = cap_before_absorb > n_non_anchor ? (cap_before_absorb - n_non_anchor) : n_bridge_cap;
            max_step = std::min<size_t>({ (size_t) ctx->n_ubatch(), (size_t) n_bridge_cap, std::max<size_t>(1, room) });
        }

        const size_t chunk_end = std::min(idx_end, cursor + max_step);
        const size_t chunk_len = chunk_end - cursor;

        const bool is_final_overall_chunk = (chunk_end == batch_inp.tokens.size());
        const bool want_surprisal_logits  =
            capture_chunk_surprisal &&
            orbital_on &&
            !is_final_overall_chunk &&
            (chunk_len >= 2) &&
            (chunk_len <= (size_t) ctx->get_cparams().n_outputs_max);

        llama_batch_ext sub(ctx);
        for (size_t i = cursor; i < chunk_end; ++i) {
            const auto & src_tok = batch_inp.tokens[i];
            const int32_t b_idx  = sub.add_token(seq_id);
            sub.set_token_id(b_idx, src_tok.id);

            const llama_pos fp = frame_pos_next + (llama_pos) (i - cursor);
            llama_pos pos_arr[GGML_MROPE_SECTIONS] = { fp, fp, fp, fp };
            if (batch_inp.n_pos_per_embd >= 4) {
                pos_arr[3] = 0;
            }
            sub.set_token_pos(b_idx, pos_arr);

            const bool req_out = src_tok.output || (want_surprisal_logits && (i + 1 < chunk_end));
            sub.set_output(b_idx, req_out);
        }

        // If 1-token autoregressive step and we cached logits from previous step, compute exact token surprisal at 0 GPU cost!
        float first_tok_surprisal = -1.0f;
        if (has_prev_step_logits && (int32_t) prev_step_logits.size() == n_vocab) {
            first_tok_surprisal = sgf_compute_token_surprisal(prev_step_logits.data(), n_vocab, batch_inp.tokens[cursor].id);
            has_prev_step_logits = false;
        }

        const int rc = ctx->decode_internal(sub);
        if (rc != 0) {
            return rc;
        }

        // Record live tokens & lock anchor boundary (leading system prompt or initial sink tokens <= n_anchor_max)
        for (size_t i = cursor; i < chunk_end; ++i) {
            const llama_token tid = batch_inp.tokens[i].id;
            bool pin_as_anchor = false;
            if (!anchor_locked) {
                if (n_anchor_pinned < n_anchor_max) {
                    pin_as_anchor = true;
                    n_anchor_pinned++;
                    // Lock anchor early if we hit an explicit end-of-turn / im_end delimiter after >= 4 tokens
                    if (n_anchor_pinned >= 4 && tid == llama_vocab_eot(&model.vocab)) {
                        anchor_locked = true;
                    }
                    if (n_anchor_pinned >= n_anchor_max) {
                        anchor_locked = true;
                    }
                } else {
                    anchor_locked = true;
                }
            }

            live_tok_entry ent;
            ent.tok       = tid;
            ent.true_pos  = true_pos_next;
            ent.frame_pos = frame_pos_next;
            ent.cell_idx  = 0;
            ent.surprisal = (i == cursor) ? first_tok_surprisal : -1.0f;
            ent.is_anchor = pin_as_anchor;
            live_tokens.push_back(ent);

            true_pos_next++;
            frame_pos_next++;
        }

        // Extract surprisal from intermediate chunk logits & save any caller-requested outputs
        bool any_caller_out_in_chunk = false;
        for (size_t i = cursor; i < chunk_end; ++i) {
            if (batch_inp.tokens[i].output) {
                any_caller_out_in_chunk = true;
                break;
            }
        }

        if (want_surprisal_logits || any_caller_out_in_chunk) {
            ctx->synchronize();
            const size_t live_base = live_tokens.size() - chunk_len;

            if (want_surprisal_logits) {
                for (size_t k = 0; k + 1 < chunk_len; ++k) {
                    const float * row = ctx->get_logits_ith((int32_t) k);
                    if (row) {
                        const llama_token next_tok = batch_inp.tokens[cursor + k + 1].id;
                        live_tokens[live_base + k + 1].surprisal = sgf_compute_token_surprisal(row, n_vocab, next_tok);
                    }
                }
            }

            for (size_t k = 0; k < chunk_len; ++k) {
                const size_t orig_idx = cursor + k;
                if (batch_inp.tokens[orig_idx].output) {
                    const float * row = ctx->get_logits_ith((int32_t) k);
                    if (row) {
                        saved_outputs.emplace_back((int32_t) orig_idx, std::vector<float>(row, row + n_vocab));
                    }
                }
            }
        }

        // Cache last output logits row so the next token's surprisal is known immediately!
        if (sub.tokens.back().output) {
            ctx->synchronize();
            const float * last_row = ctx->get_logits_ith((int32_t) chunk_len - 1);
            if (last_row) {
                prev_step_logits.assign(last_row, last_row + n_vocab);
                has_prev_step_logits = true;
            }
        }

        cursor = chunk_end;
    }

    return 0;
}

int llama_sgf_engine::decode_managed(llama_context * ctx, const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty() || batch_inp.n_embd > 0 ||
        batch_inp.tokens[0].embd_row >= 0 || batch_inp.tokens[0].state_row >= 0) {
        return ctx->decode_internal(batch_inp);
    }

    // Only manage primary sequence 0; pass multi-sequence batches through untouched
    for (const auto & t : batch_inp.tokens) {
        if (t.seq_ids.size() != 1 || *t.seq_ids.begin() != 0) {
            return ctx->decode_internal(batch_inp);
        }
    }

    const size_t n_inp = batch_inp.tokens.size();
    std::vector<std::pair<int32_t, std::vector<float>>> saved_outputs;

    bool any_caller_output = false;
    for (const auto & t : batch_inp.tokens) {
        if (t.output) {
            any_caller_output = true;
            break;
        }
    }

    // Detect turn boundary: explicit llama_sgf_on_turn_begin() OR multi-token prompt batch arriving after generation
    const bool is_new_turn = (true_pos_next > 0) && (turn_pending || (in_generation_phase && n_inp > 1));
    if (is_new_turn) {
        turn_pending        = false;
        in_generation_phase = false;
        turn_just_started   = true;
        if (!anchor_locked && n_anchor_pinned > 0) {
            anchor_locked = true;
        }
        clear_recalled_pool();
    }

    // Check if this batch completes a prompt prefill (caller requested output logits while not yet in generation phase).
    // Works identically for single-call prompts (e.g. 1500 tokens at once), multi-chunk prompts (2048 + 2048 + 36 tokens),
    // and multi-turn conversations!
    if (!in_generation_phase && any_caller_output && orbital_on) {
        const size_t tail_cap = std::min<size_t>(96, std::max<size_t>(32, n_bridge_cap));
        const size_t split_idx = (n_inp > tail_cap + 32) ? (n_inp - tail_cap) : 0;

        if (split_idx > 0) {
            const int rc_body = decode_stream_span(ctx, batch_inp, 0, split_idx,
                                                   /*capture_chunk_surprisal=*/true, saved_outputs);
            if (rc_body != 0) {
                return rc_body;
            }
            turn_just_started = false;
        }

        // Flush any bridge overflow and pending statement into Tier 2 Orbital Memory before querying!
        if (live_tokens.size() > n_anchor_pinned &&
            (live_tokens.size() - n_anchor_pinned) >= (size_t) n_window_cap + n_bridge_cap) {
            absorb_overflow_and_shift(0);
        }
        orbital.flush_pending_statement();
        orbital.refresh_document_summary(&model.vocab, true_pos_next);

        if (orbital.size() > 0) {
            std::vector<llama_token> query_toks;
            query_toks.reserve(160);
            const size_t rem_tail = n_inp - split_idx;
            // If prompt was split across multiple llama_decode calls and final chunk is short, prepend trailing live tokens
            if (!turn_just_started && split_idx == 0 && rem_tail < 48 && live_tokens.size() > n_anchor_pinned) {
                const size_t live_avail = live_tokens.size() - n_anchor_pinned;
                const size_t n_take_live = std::min<size_t>(48 - rem_tail, live_avail);
                for (size_t k = live_tokens.size() - n_take_live; k < live_tokens.size(); ++k) {
                    query_toks.push_back(live_tokens[k].tok);
                }
            }
            for (size_t i = split_idx; i < n_inp; ++i) {
                query_toks.push_back(batch_inp.tokens[i].id);
            }
            run_orbital_recall_and_rehydrate(query_toks, 0);
        }

        const int rc_tail = decode_stream_span(ctx, batch_inp, split_idx, n_inp,
                                               /*capture_chunk_surprisal=*/false, saved_outputs);
        if (rc_tail != 0) {
            return rc_tail;
        }
        turn_just_started   = false;
        in_generation_phase = true;
    } else {
        // Pure prefill body chunk (no output requested yet) OR 1-token autoregressive generation step
        const bool capture_surprisal = !in_generation_phase && (n_inp >= 8);
        const int rc = decode_stream_span(ctx, batch_inp, 0, n_inp, capture_surprisal, saved_outputs);
        if (rc != 0) {
            return rc;
        }
        if (n_inp > 0) {
            turn_just_started = false;
        }
        if (any_caller_output) {
            in_generation_phase = true;
        }
    }

    // Remap output_ids & logits rows so llama_get_logits_ith(ctx, -1) and llama_get_logits_ith(ctx, orig_idx)
    // work transparently for any logical batch size (even n_inp >> cparams.n_batch)!
    if (!saved_outputs.empty()) {
        ctx->set_managed_outputs(n_inp, saved_outputs);
    }

    return 0;
}

llama_sgf_stats llama_sgf_engine::get_stats() const {
    llama_sgf_stats st = {};
    st.enabled         = active;
    st.orbital_enabled = active && orbital_on;
    st.kv_cells_phys   = kv_size_phys;
    st.frame_span      = n_anchor_max + n_wells_max + n_recalled_max + n_bridge_cap + n_window_cap;
    st.n_anchor_active = n_anchor_pinned;
    st.n_window_active = live_tokens.size() > n_anchor_pinned ? (uint32_t) (live_tokens.size() - n_anchor_pinned) : 0;

    uint32_t max_w = 0;
    for (const auto & kv : layer_fields) {
        max_w = std::max<uint32_t>(max_w, (uint32_t) kv.second.wells.size());
    }
    st.n_wells_active_max      = max_w;
    st.n_recalled_active       = n_recalled_active;
    st.total_tokens_seen       = true_pos_next;
    st.total_absorptions       = stat_absorptions;
    st.total_well_merges       = stat_well_merges;
    st.total_monopoly_rel      = stat_monopoly_releases;
    st.orbital_records_total   = orbital.size();
    st.orbital_records_ram     = orbital.count_in_ram();
    st.orbital_records_disk    = orbital.count_on_disk();
    st.orbital_recalls         = stat_orbital_recalls;
    st.orbital_rehydrated_toks = stat_rehydrated_tokens;
    st.orbital_ram_mib         = (double) orbital.ram_used_bytes() / (1024.0 * 1024.0);

    size_t kv_bytes = 0;
    if (llama_memory_t mem = lctx.get_memory()) {
        for (const auto & kv : mem->memory_breakdown()) {
            kv_bytes += kv.second;
        }
    }
    st.kv_resident_mib = (double) kv_bytes / (1024.0 * 1024.0);
    return st;
}

// ============================================================================
// Public LLAMA_API C Functions
// ============================================================================

bool llama_sgf_is_enabled(const struct llama_context * ctx) {
    if (!ctx) {
        return false;
    }
    const auto * eng = ctx->get_sgf_engine();
    return eng && eng->is_active();
}

struct llama_sgf_stats llama_sgf_get_stats(const struct llama_context * ctx) {
    llama_sgf_stats empty = {};
    if (!ctx || !ctx->get_sgf_engine()) {
        return empty;
    }
    return ctx->get_sgf_engine()->get_stats();
}

void llama_sgf_on_turn_begin(struct llama_context * ctx) {
    if (ctx && ctx->get_sgf_engine()) {
        ctx->get_sgf_engine()->on_turn_begin();
    }
}

void llama_sgf_reset(struct llama_context * ctx) {
    if (ctx && ctx->get_sgf_engine()) {
        ctx->get_sgf_engine()->reset(true);
    }
}
