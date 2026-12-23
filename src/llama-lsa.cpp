#include "llama-lsa.h"
#include "llama-impl.h"
#include "ggml.h"
#include "gguf.h"

// Compact Q8_0 block definition for CPU key vector synchronization
#pragma pack(push, 1)
struct lsa_block_q8_0 {
    ggml_fp16_t d;
    int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(lsa_block_q8_0) == sizeof(ggml_fp16_t) + 32, "wrong lsa_block_q8_0 size");

#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <stdexcept>

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#if defined(__AVX2__)
static inline float llama_lsa_hsum256_ps(__m256 v) {
    __m128 vlow  = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(vlow);
    __m128 sums = _mm_add_ps(vlow, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

// Fast in-place normalized Walsh-Hadamard transform (H^-1 = H for orthogonal Hadamard rotation)
static inline void llama_lsa_fwht_inplace(float * x, uint32_t n) {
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
    const float scale = 1.0f / sqrtf((float) n);
    for (uint32_t i = 0; i < n; ++i) {
        x[i] *= scale;
    }
}

// Block-diagonal inverse FWHT matching BeeLlama's llama_mul_mat_hadamard(x, rot)
// where rot has shape [k_rot_dim, k_rot_dim] (e.g. 64, 128, or 256).
static inline void llama_lsa_fwht_block_inplace(float * x, uint32_t head_dim, uint32_t k_rot_dim) {
    if (k_rot_dim == 0) {
        return;
    }
    const uint32_t blk = (k_rot_dim <= head_dim && (k_rot_dim & (k_rot_dim - 1)) == 0) ? k_rot_dim : head_dim;
    for (uint32_t off = 0; off + blk <= head_dim; off += blk) {
        llama_lsa_fwht_inplace(x + off, blk);
    }
}

// Vectorized L2 normalization of 64-dim float vector
void llama_lsa_l2_norm_64(const float * in, float * out) {
#if defined(__ARM_NEON)
    float32x4_t sum_v = vdupq_n_f32(0.0f);
    for (int i = 0; i < 64; i += 4) {
        float32x4_t v = vld1q_f32(in + i);
        sum_v = vmlaq_f32(sum_v, v, v);
    }
    float sum_sq = vaddvq_f32(sum_v);
    float inv_norm = sum_sq > 1e-12f ? 1.0f / sqrtf(sum_sq) : 0.0f;
    float32x4_t inv_norm_v = vdupq_n_f32(inv_norm);
    for (int i = 0; i < 64; i += 4) {
        float32x4_t v = vld1q_f32(in + i);
        vst1q_f32(out + i, vmulq_f32(v, inv_norm_v));
    }
#elif defined(__AVX512F__)
    __m512 v0 = _mm512_loadu_ps(in +  0);
    __m512 v1 = _mm512_loadu_ps(in + 16);
    __m512 v2 = _mm512_loadu_ps(in + 32);
    __m512 v3 = _mm512_loadu_ps(in + 48);
    __m512 s0 = _mm512_fmadd_ps(v0, v0, _mm512_mul_ps(v1, v1));
    __m512 s1 = _mm512_fmadd_ps(v2, v2, _mm512_mul_ps(v3, v3));
    float sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    float inv_norm = sum_sq > 1e-12f ? 1.0f / sqrtf(sum_sq) : 0.0f;
    __m512 inv_v = _mm512_set1_ps(inv_norm);
    _mm512_storeu_ps(out +  0, _mm512_mul_ps(v0, inv_v));
    _mm512_storeu_ps(out + 16, _mm512_mul_ps(v1, inv_v));
    _mm512_storeu_ps(out + 32, _mm512_mul_ps(v2, inv_v));
    _mm512_storeu_ps(out + 48, _mm512_mul_ps(v3, inv_v));
#elif defined(__AVX2__)
    __m256 sum_v = _mm256_setzero_ps();
    for (int i = 0; i < 64; i += 8) {
        __m256 v = _mm256_loadu_ps(in + i);
        sum_v = _mm256_fmadd_ps(v, v, sum_v);
    }
    float sum_sq = llama_lsa_hsum256_ps(sum_v);
    float inv_norm = sum_sq > 1e-12f ? 1.0f / sqrtf(sum_sq) : 0.0f;
    __m256 inv_norm_v = _mm256_set1_ps(inv_norm);
    for (int i = 0; i < 64; i += 8) {
        __m256 v = _mm256_loadu_ps(in + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(v, inv_norm_v));
    }
#else
    float sum_sq = 0.0f;
    for (int i = 0; i < 64; ++i) {
        sum_sq += in[i] * in[i];
    }
    float inv_norm = sum_sq > 1e-12f ? 1.0f / sqrtf(sum_sq) : 0.0f;
    for (int i = 0; i < 64; ++i) {
        out[i] = in[i] * inv_norm;
    }
#endif
}

// Vectorized dot product of two 64-dim float vectors
float llama_lsa_dot_64(const float * a, const float * b) {
#if defined(__ARM_NEON)
    float32x4_t sum_v = vdupq_n_f32(0.0f);
    for (int i = 0; i < 64; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        sum_v = vmlaq_f32(sum_v, va, vb);
    }
    return vaddvq_f32(sum_v);
#elif defined(__AVX512F__)
    __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(a +  0), _mm512_loadu_ps(b +  0));
    __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(a + 16), _mm512_loadu_ps(b + 16));
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 32), _mm512_loadu_ps(b + 32), s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 48), _mm512_loadu_ps(b + 48), s1);
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
#elif defined(__AVX2__)
    __m256 sum_v = _mm256_setzero_ps();
    for (int i = 0; i < 64; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        sum_v = _mm256_fmadd_ps(va, vb, sum_v);
    }
    return llama_lsa_hsum256_ps(sum_v);
#else
    float dot = 0.0f;
    for (int i = 0; i < 64; ++i) {
        dot += a[i] * b[i];
    }
    return dot;
#endif
}

// Score all visible centroids with a unit query vector
void llama_lsa_score_centroids(const float * q_hat, const float * centroids, float * scores, size_t n_centroids) {
    if (n_centroids == 0) {
        return;
    }
#if defined(__APPLE__)
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int) n_centroids, 64, 1.0f, centroids, 64, q_hat, 1, 0.0f, scores, 1);
#elif defined(__AVX512F__)
    const __m512 q0 = _mm512_loadu_ps(q_hat +  0);
    const __m512 q1 = _mm512_loadu_ps(q_hat + 16);
    const __m512 q2 = _mm512_loadu_ps(q_hat + 32);
    const __m512 q3 = _mm512_loadu_ps(q_hat + 48);
    for (size_t b = 0; b < n_centroids; ++b) {
        const float * c = centroids + b * 64;
        __m512 s0 = _mm512_mul_ps(q0, _mm512_loadu_ps(c +  0));
        __m512 s1 = _mm512_mul_ps(q1, _mm512_loadu_ps(c + 16));
        s0 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(c + 32), s0);
        s1 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(c + 48), s1);
        scores[b] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    }
#else
    for (size_t b = 0; b < n_centroids; ++b) {
        scores[b] = llama_lsa_dot_64(q_hat, centroids + b * 64);
    }
#endif
}

// Matrix-vector projection: out = W * in
void llama_lsa_project_vec(const float * w, const float * in, float * out, uint32_t d_idx, uint32_t in_dim) {
#if defined(__APPLE__)
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int) d_idx, (int) in_dim, 1.0f, w, (int) in_dim, in, 1, 0.0f, out, 1);
#elif defined(__AVX512F__)
    for (uint32_t r = 0; r < d_idx; ++r) {
        const float * row = w + (size_t) r * in_dim;
        __m512 sum0 = _mm512_setzero_ps();
        __m512 sum1 = _mm512_setzero_ps();
        uint32_t c = 0;
        for (; c + 32 <= in_dim; c += 32) {
            sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(row + c),      _mm512_loadu_ps(in + c),      sum0);
            sum1 = _mm512_fmadd_ps(_mm512_loadu_ps(row + c + 16), _mm512_loadu_ps(in + c + 16), sum1);
        }
        for (; c + 16 <= in_dim; c += 16) {
            sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(row + c), _mm512_loadu_ps(in + c), sum0);
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
        for (; c < in_dim; ++c) {
            sum += row[c] * in[c];
        }
        out[r] = sum;
    }
#elif defined(__AVX2__)
    for (uint32_t r = 0; r < d_idx; ++r) {
        const float * row = w + (size_t) r * in_dim;
        __m256 sum_v = _mm256_setzero_ps();
        uint32_t c = 0;
        for (; c + 8 <= in_dim; c += 8) {
            __m256 vr = _mm256_loadu_ps(row + c);
            __m256 vi = _mm256_loadu_ps(in + c);
            sum_v = _mm256_fmadd_ps(vr, vi, sum_v);
        }
        float sum = llama_lsa_hsum256_ps(sum_v);
        for (; c < in_dim; ++c) {
            sum += row[c] * in[c];
        }
        out[r] = sum;
    }
#else
    for (uint32_t r = 0; r < d_idx; ++r) {
        float sum = 0.0f;
        const float * row = w + r * in_dim;
        for (uint32_t c = 0; c < in_dim; ++c) {
            sum += row[c] * in[c];
        }
        out[r] = sum;
    }
#endif
}

bool llama_lsa_bucket_cache::load_from_gguf(const char * path, int32_t override_top_k) {
    if (!path || strlen(path) == 0) {
        enabled = false;
        return false;
    }

    LLAMA_LOG_INFO("%s: Loading D-LSA sidecar weights from '%s'...\n", __func__, path);

    struct ggml_context * ctx_data = nullptr;
    struct gguf_init_params params = {
        /*.no_alloc = */ false,
        /*.ctx      = */ &ctx_data,
    };

    struct gguf_context * ctx_gguf = gguf_init_from_file(path, params);
    if (!ctx_gguf) {
        LLAMA_LOG_ERROR("%s: Failed to load GGUF file '%s'\n", __func__, path);
        enabled = false;
        return false;
    }

    // Read hyperparameters from GGUF metadata
    auto read_u32 = [&](const char * key, uint32_t dflt) -> uint32_t {
        int idx = gguf_find_key(ctx_gguf, key);
        return idx >= 0 ? gguf_get_val_u32(ctx_gguf, idx) : dflt;
    };

    hparams.n_cluster = read_u32("lsa.n_cluster", 512);
    hparams.n_sink    = read_u32("lsa.n_sink",    4);
    hparams.n_b_bar   = read_u32("lsa.n_b_bar",   8);
    hparams.n_b_max   = read_u32("lsa.n_b_max",   16);
    hparams.d_idx     = read_u32("lsa.d_idx",     64);
    hparams.n_window  = read_u32("lsa.n_window",  512);
    hparams.top_k     = read_u32("lsa.top_k",     2048);
    hparams.top_p     = read_u32("lsa.top_p",     512);
    hparams.pool_size = read_u32("lsa.pool_size", 4);

    if (override_top_k > 0) {
        hparams.top_k = override_top_k;
        hparams.top_p = std::min(hparams.top_p, (uint32_t) override_top_k / 4);
        LLAMA_LOG_INFO("%s: Overridden top_k=%u, top_p=%u\n", __func__, hparams.top_k, hparams.top_p);
    }

    // Experiment overrides (stage-0 controls): LLAMA_LSA_TOP_P, LLAMA_LSA_WINDOW
    if (const char * e = getenv("LLAMA_LSA_TOP_P"))  { hparams.top_p    = (uint32_t) atoi(e); }
    if (const char * e = getenv("LLAMA_LSA_WINDOW")) { hparams.n_window = (uint32_t) atoi(e); }

    LLAMA_LOG_INFO("%s: LSA config: n_cluster=%u, n_sink=%u, n_b_bar=%u, n_b_max=%u, d_idx=%u, n_window=%u, top_k=%u, top_p=%u\n",
        __func__, hparams.n_cluster, hparams.n_sink, hparams.n_b_bar, hparams.n_b_max, hparams.d_idx, hparams.n_window, hparams.top_k, hparams.top_p);

    weights.clear();
    caches.clear();

    const int n_tensors = gguf_get_n_tensors(ctx_gguf);
    for (int i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        // Format: blk.<layer_id>.lsa_proj_<q|k>.weight
        int il = -1;
        char type_ch = '\0';
        if (sscanf(name, "blk.%d.lsa_proj_%c.weight", &il, &type_ch) == 2) {
            if (il < 0) {
                continue;
            }
            auto & lw = weights[il];
            lw.il = il;

            struct ggml_tensor * t = ctx_data ? ggml_get_tensor(ctx_data, name) : nullptr;
            if (!t || !t->data) {
                LLAMA_LOG_ERROR("%s: Missing tensor data for %s\n", __func__, name);
                continue;
            }

            const uint32_t tensor_in_dim = (uint32_t) t->ne[0];
            const uint32_t tensor_d_idx  = (uint32_t) t->ne[1];
            lw.in_dim = tensor_in_dim;
            hparams.d_idx = tensor_d_idx;

            const size_t n_elems = (size_t) tensor_in_dim * tensor_d_idx;
            std::vector<float> & target = (type_ch == 'q') ? lw.w_q : lw.w_k;
            target.resize(n_elems);

            const void * raw_data = t->data;
            if (t->type == GGML_TYPE_F16) {
                const ggml_fp16_t * fp16_data = (const ggml_fp16_t *) raw_data;
                for (size_t j = 0; j < n_elems; ++j) {
                    target[j] = ggml_fp16_to_fp32(fp16_data[j]);
                }
            } else if (t->type == GGML_TYPE_F32) {
                const float * fp32_data = (const float *) raw_data;
                std::memcpy(target.data(), fp32_data, n_elems * sizeof(float));
            } else {
                LLAMA_LOG_ERROR("%s: Unsupported tensor type for %s\n", __func__, name);
                if (ctx_data) {
                    ggml_free(ctx_data);
                }
                gguf_free(ctx_gguf);
                return false;
            }

            // Initialize layer cache
            auto & lc = caches[il];
            lc.il = il;
            lc.clear();
        }
    }

    if (ctx_data) {
        ggml_free(ctx_data);
    }
    gguf_free(ctx_gguf);

    sidecar_path = path;
    enabled = !weights.empty();
    LLAMA_LOG_INFO("%s: Loaded projections for %zu full-attention layers. LSA enabled: %d\n",
        __func__, weights.size(), (int) enabled);

    return enabled;
}

void llama_lsa_bucket_cache::clear() {
    for (auto & pair : caches) {
        pair.second.clear();
    }
}

void llama_lsa_bucket_cache::add_key_vector(int32_t il, int32_t pos, const float * k_idx_64) {
    if (!enabled) return;
    auto it = caches.find(il);
    if (it == caches.end()) return;

    auto & lc = it->second;
    lc.unfinalized_positions.push_back(pos);
    size_t offset = lc.unfinalized_k_idx.size();
    lc.unfinalized_k_idx.resize(offset + 64);
    llama_lsa_l2_norm_64(k_idx_64, lc.unfinalized_k_idx.data() + offset);

    // If accumulated block is full (n_cluster = 512 keys), trigger Algorithm 1 Ward clustering
    if (lc.unfinalized_positions.size() >= hparams.n_cluster) {
        check_and_cluster_block(il);
    }
}

// Algorithm 1: Ward's hierarchical agglomerative clustering for a block of n_cluster keys
void llama_lsa_bucket_cache::check_and_cluster_block(int32_t il) {
    auto it = caches.find(il);
    if (it == caches.end()) return;
    auto & lc = it->second;

    if (lc.unfinalized_positions.size() < hparams.n_cluster) {
        return;
    }

    const uint32_t n_keys   = hparams.n_cluster; // 512
    const uint32_t p_size   = hparams.pool_size; // 4
    const uint32_t n_pools  = n_keys / p_size;   // 128
    const uint32_t n_target = n_keys / hparams.n_b_bar; // 512 / 8 = 64 buckets
    const uint32_t cap      = hparams.n_b_max;   // 16

    alignas(64) float pool_keys[128][64] = {{0.0f}};
    uint32_t pool_sizes[128];
    std::vector<int32_t> members[128];
    bool alive[128];
    float alignments[128];
    float dot_cache[128][128];

    for (uint32_t p = 0; p < n_pools; ++p) {
        pool_sizes[p] = p_size;
        alive[p] = true;
        members[p].reserve(cap);
        for (uint32_t k = 0; k < p_size; ++k) {
            uint32_t key_idx = p * p_size + k;
            members[p].push_back(lc.unfinalized_positions[key_idx]);
            const float * k_vec = lc.unfinalized_k_idx.data() + key_idx * 64;
            for (int d = 0; d < 64; ++d) {
                pool_keys[p][d] += k_vec[d];
            }
        }
        alignments[p] = sqrtf(std::max(0.0f, llama_lsa_dot_64(pool_keys[p], pool_keys[p])));
    }

    // Precompute pairwise dot products
    for (uint32_t i = 0; i < n_pools; ++i) {
        dot_cache[i][i] = alignments[i] * alignments[i];
        for (uint32_t j = 0; j < i; ++j) {
            float d = llama_lsa_dot_64(pool_keys[i], pool_keys[j]);
            dot_cache[i][j] = d;
            dot_cache[j][i] = d;
        }
    }

    // Step 2: Incremental Ward greedy merge loop down to n_target (64) buckets
    int32_t best_partner[128];
    float   best_cost[128];

    auto update_pool_partner = [&](uint32_t i) {
        best_partner[i] = -1;
        best_cost[i] = 1e30f;
        if (!alive[i]) return;
        const float align_i = alignments[i];
        const float align_i_sq = align_i * align_i;
        for (uint32_t j = 0; j < n_pools; ++j) {
            if (i == j || !alive[j]) continue;
            if (pool_sizes[i] + pool_sizes[j] > cap) continue;

            float sum_sq = align_i_sq + alignments[j] * alignments[j] + 2.0f * dot_cache[i][j];
            float union_align = sqrtf(std::max(0.0f, sum_sq));
            float cost = align_i + alignments[j] - union_align;

            if (cost < best_cost[i]) {
                best_cost[i] = cost;
                best_partner[i] = (int32_t) j;
            }
        }
    };

    for (uint32_t i = 0; i < n_pools; ++i) {
        update_pool_partner(i);
    }

    uint32_t active_count = n_pools;
    while (active_count > n_target) {
        struct MergePair {
            uint32_t i;
            uint32_t j;
            float cost;
        };
        std::vector<MergePair> mutual_pairs;
        mutual_pairs.reserve(32);

        for (uint32_t i = 0; i < n_pools; ++i) {
            if (!alive[i] || best_partner[i] < 0) continue;
            uint32_t j = (uint32_t) best_partner[i];
            if (i < j && best_partner[j] == (int32_t) i) {
                mutual_pairs.push_back({ i, j, best_cost[i] });
            }
        }

        if (mutual_pairs.empty()) {
            break;
        }

        std::sort(mutual_pairs.begin(), mutual_pairs.end(), [](const MergePair & a, const MergePair & b) {
            return a.cost < b.cost;
        });

        bool merged_any = false;
        std::vector<uint32_t> affected_pools;
        affected_pools.reserve(64);

        for (const auto & mp : mutual_pairs) {
            if (active_count <= n_target) break;
            if (!alive[mp.i] || !alive[mp.j]) continue;
            if (pool_sizes[mp.i] + pool_sizes[mp.j] > cap) continue;

            for (int d = 0; d < 64; ++d) {
                pool_keys[mp.i][d] += pool_keys[mp.j][d];
            }
            pool_sizes[mp.i] += pool_sizes[mp.j];
            members[mp.i].insert(members[mp.i].end(), members[mp.j].begin(), members[mp.j].end());

            alive[mp.j] = false;
            active_count--;
            merged_any = true;

            // Update alignments and dot products for merged pool mp.i
            alignments[mp.i] = sqrtf(std::max(0.0f, llama_lsa_dot_64(pool_keys[mp.i], pool_keys[mp.i])));
            dot_cache[mp.i][mp.i] = alignments[mp.i] * alignments[mp.i];
            for (uint32_t k = 0; k < n_pools; ++k) {
                if (k != mp.i && alive[k]) {
                    float d = llama_lsa_dot_64(pool_keys[mp.i], pool_keys[k]);
                    dot_cache[mp.i][k] = d;
                    dot_cache[k][mp.i] = d;
                }
            }

            affected_pools.push_back(mp.i);
            // Any other pool that had mp.i or mp.j as best partner must update
            for (uint32_t k = 0; k < n_pools; ++k) {
                if (alive[k] && (best_partner[k] == (int32_t) mp.i || best_partner[k] == (int32_t) mp.j)) {
                    affected_pools.push_back(k);
                }
            }
        }

        if (!merged_any) {
            break;
        }

        std::sort(affected_pools.begin(), affected_pools.end());
        affected_pools.erase(std::unique(affected_pools.begin(), affected_pools.end()), affected_pools.end());
        for (uint32_t k : affected_pools) {
            update_pool_partner(k);
        }
    }

    // Step 3: Compute final unit-norm centroids c_b and append to layer cache
    for (uint32_t b = 0; b < n_pools; ++b) {
        if (!alive[b]) continue;

        alignas(64) float c_b[64];
        llama_lsa_l2_norm_64(pool_keys[b], c_b);

        std::sort(members[b].begin(), members[b].end());
        lc.all_centroids.insert(lc.all_centroids.end(), c_b, c_b + 64);
        lc.bucket_indices.insert(lc.bucket_indices.end(), members[b].begin(), members[b].end());
        lc.bucket_ptrs.push_back((int32_t) lc.bucket_indices.size());
    }

    lc.n_blocks_clustered++;

    lc.unfinalized_positions.erase(lc.unfinalized_positions.begin(), lc.unfinalized_positions.begin() + n_keys);
    lc.unfinalized_k_idx.erase(lc.unfinalized_k_idx.begin(), lc.unfinalized_k_idx.begin() + n_keys * 64);
}

// Select sparse KV indices for a query at query_pos
uint32_t llama_lsa_bucket_cache::select_indices(
    int32_t il,
    int32_t query_pos,
    const float * q_idx_64,
    int32_t * out_indices,
    uint32_t max_indices) {

    // Stage-0 control: bypass selection, feed identity indices 0..pos through the sparse FA path
    if (getenv("LLAMA_LSA_FORCE_IDENTITY")) {
        const uint32_t cnt = std::min((uint32_t) (query_pos + 1), max_indices);
        for (uint32_t i = 0; i < cnt; ++i) out_indices[i] = (int32_t) i;
        return cnt;
    }

    auto it = caches.find(il);
    if (it == caches.end() || !enabled) {
        // Fallback: dense sequential indices up to query_pos
        uint32_t count = std::min((uint32_t)(query_pos + 1), max_indices);
        for (uint32_t i = 0; i < count; ++i) {
            out_indices[i] = (int32_t) i;
        }
        return count;
    }

    auto & lc = it->second;

    int32_t window_start = std::max(0, query_pos + 1 - (int32_t) hparams.n_window);
    int32_t visible_blocks = std::max(0, window_start / (int32_t) hparams.n_cluster);
    visible_blocks = std::min((uint32_t) visible_blocks, lc.n_blocks_clustered);

    // Fast path when no query vector is supplied: select [sinks] + [most recent top_k] + [window]
    // directly without requiring GPU -> CPU key sync or Ward clustering.
    if (q_idx_64 == nullptr) {
        uint32_t count = 0;
        const int32_t sink_end = std::min({ (int32_t) hparams.n_sink, window_start, query_pos + 1 });
        for (int32_t s = 0; s < sink_end && count < max_indices; ++s) {
            out_indices[count++] = s;
        }
        const int32_t recent_start = std::max(sink_end, window_start - (int32_t) hparams.top_k);
        for (int32_t t = recent_start; t <= query_pos && count < max_indices; ++t) {
            out_indices[count++] = t;
        }
        return count;
    }

    // If no closed blocks precede the window, all tokens are in window / unclustered
    if (visible_blocks == 0 || lc.all_centroids.empty()) {
        uint32_t count = std::min((uint32_t)(query_pos + 1), max_indices);
        for (uint32_t i = 0; i < count; ++i) {
            out_indices[i] = (int32_t) i;
        }
        return count;
    }

    if (getenv("LLAMA_LSA_DEBUG") && (query_pos % 16) == 0) {
        fprintf(stderr, "[lsa-dbg] il=%d pos=%d blocks=%u total_buckets=%zu expected_buckets=%u window_start=%d clustered_tokens=%zu\n",
                il, query_pos, lc.n_blocks_clustered, lc.bucket_ptrs.size() - 1,
                visible_blocks * (hparams.n_cluster / hparams.n_b_bar), window_start, lc.bucket_indices.size());
    }
    const uint32_t buckets_per_block = hparams.n_cluster / hparams.n_b_bar; // 64
    const uint32_t n_visible_buckets = visible_blocks * buckets_per_block;

    // Pick top-P buckets
    uint32_t p_pick = std::min(hparams.top_p, n_visible_buckets);

    // Zero-alloc scratch buffers across all platforms (Linux/Zen 5, macOS/Metal, Windows)
    auto & bucket_tokens = lc.scratch_bucket_tokens;
    bucket_tokens.clear();
    if (bucket_tokens.capacity() < hparams.top_k + hparams.n_cluster) {
        bucket_tokens.reserve(hparams.top_k + hparams.n_cluster);
    }

    auto & bucket_order = lc.scratch_bucket_order;
    bucket_order.resize(n_visible_buckets);
    std::iota(bucket_order.begin(), bucket_order.end(), 0);

    // Unit normalize query vector
    alignas(64) float q_hat[64];
    llama_lsa_l2_norm_64(q_idx_64, q_hat);

    // Compute dot-product scores for visible centroids (stays in 96 MB 3D V-Cache on 9800X3D)
    auto & scores = lc.scratch_scores;
    scores.resize(n_visible_buckets);
    llama_lsa_score_centroids(q_hat, lc.all_centroids.data(), scores.data(), n_visible_buckets);

    std::partial_sort(bucket_order.begin(), bucket_order.begin() + p_pick, bucket_order.end(),
        [&scores](uint32_t a, uint32_t b) {
            return scores[a] > scores[b];
        });

    for (uint32_t bi = 0; bi < p_pick; ++bi) {
        uint32_t b = bucket_order[bi];
        int32_t start_idx = lc.bucket_ptrs[b];
        int32_t end_idx   = lc.bucket_ptrs[b + 1];

        for (int32_t idx = start_idx; idx < end_idx; ++idx) {
            int32_t tok = lc.bucket_indices[idx];
            if (tok >= (int32_t) hparams.n_sink && tok < window_start) {
                bucket_tokens.push_back(tok);
                if (bucket_tokens.size() >= hparams.top_k) {
                    break;
                }
            }
        }
        if (bucket_tokens.size() >= hparams.top_k) {
            break;
        }
    }

    // Tokens between the last fully clustered visible block and the window start sit in the open
    // (not yet clustered) block and belong to no bucket. They are the most recent out-of-window
    // keys, so keep them unconditionally (counted against the top_k budget).
    {
        const int32_t gap_start = std::max((int32_t) hparams.n_sink, (int32_t) (visible_blocks * hparams.n_cluster));
        const int32_t gap_n     = std::max(0, window_start - gap_start);
        if (gap_n > 0) {
            const size_t keep = (size_t) std::max(0, (int32_t) hparams.top_k - gap_n);
            if (bucket_tokens.size() > keep) {
                bucket_tokens.resize(keep);
            }
            for (int32_t t = gap_start; t < window_start; ++t) {
                bucket_tokens.push_back(t);
            }
        }
    }

    // Zero-alloc 3-interval monotonic assembly on ALL platforms:
    // [0, sink_end) < [n_sink, window_start) < [window_start, query_pos]
    std::sort(bucket_tokens.begin(), bucket_tokens.end());
    bucket_tokens.erase(std::unique(bucket_tokens.begin(), bucket_tokens.end()), bucket_tokens.end());

    uint32_t count = 0;
    const int32_t sink_end = std::min({ (int32_t) hparams.n_sink, window_start, query_pos + 1 });
    for (int32_t s = 0; s < sink_end && count < max_indices; ++s) {
        out_indices[count++] = s;
    }

    for (int32_t tok : bucket_tokens) {
        if (count >= max_indices) break;
        out_indices[count++] = tok;
    }

    for (int32_t w = window_start; w <= query_pos && count < max_indices; ++w) {
        out_indices[count++] = w;
    }

    return count;
}

ggml_tensor * llama_lsa_bucket_cache::build_q_tail_capture(
    ggml_context * ctx0,
    ggml_cgraph * gf,
    int32_t il,
    ggml_tensor * Qcur,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim) {
    if (!enabled || !Qcur || n_head == 0 || n_head_kv == 0 || head_dim == 0) {
        return nullptr;
    }
    auto it_w = weights.find(il);
    if (it_w == weights.end()) {
        return nullptr;
    }
    const uint32_t dim_per_head = it_w->second.in_dim / n_head_kv;
    if (dim_per_head == 0 || dim_per_head > head_dim) {
        return nullptr;
    }
    const uint32_t rot_offset = head_dim - dim_per_head;
    const int64_t last_tok = Qcur->ne[2] > 0 ? (Qcur->ne[2] - 1) : 0;

    // Qcur has shape [head_dim, n_head, n_tokens] (F32, post-RoPE, pre-Hadamard)
    const size_t base_offs = (size_t) last_tok * Qcur->nb[2] + (size_t) rot_offset * ggml_element_size(Qcur);
    ggml_tensor * q_tail_view = ggml_view_2d(ctx0, Qcur, dim_per_head, n_head, Qcur->nb[1], base_offs);
    ggml_tensor * q_tail_out  = ggml_cont(ctx0, q_tail_view);
    ggml_build_forward_expand(gf, q_tail_out);

    auto & lc = caches[il];
    lc.n_head_q     = n_head;
    lc.n_head_kv    = n_head_kv;
    lc.dim_per_head = dim_per_head;
    return q_tail_out;
}

void llama_lsa_bucket_cache::update_query_from_q_tail(
    int32_t il,
    const float * q_tail_heads,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t dim_per_head) {
    if (!enabled || !q_tail_heads || n_head == 0 || n_head_kv == 0 || dim_per_head == 0) {
        return;
    }
    auto it_w = weights.find(il);
    auto it_c = caches.find(il);
    if (it_w == weights.end() || it_c == caches.end()) {
        return;
    }
    const auto & lw = it_w->second;
    auto & lc = it_c->second;
    const uint32_t in_dim = n_head_kv * dim_per_head;
    if (in_dim != lw.in_dim || n_head % n_head_kv != 0) {
        return;
    }

    if (lc.scratch_in_vec.size() < in_dim) {
        lc.scratch_in_vec.resize(in_dim);
    }
    const uint32_t gqa_ratio = n_head / n_head_kv;
    const float inv_gqa = 1.0f / (float) gqa_ratio;

    for (uint32_t h = 0; h < n_head_kv; ++h) {
        float * dst = lc.scratch_in_vec.data() + (size_t) h * dim_per_head;
        std::fill(dst, dst + dim_per_head, 0.0f);
        for (uint32_t g = 0; g < gqa_ratio; ++g) {
            const float * src = q_tail_heads + (size_t) (h * gqa_ratio + g) * dim_per_head;
            for (uint32_t d = 0; d < dim_per_head; ++d) {
                dst[d] += src[d];
            }
        }
        for (uint32_t d = 0; d < dim_per_head; ++d) {
            dst[d] *= inv_gqa;
        }
    }

    alignas(64) float raw_q_idx[64];
    alignas(64) float norm_q_idx[64];
    llama_lsa_project_vec(lw.w_q.data(), lc.scratch_in_vec.data(), raw_q_idx, hparams.d_idx, lw.in_dim);
    llama_lsa_l2_norm_64(raw_q_idx, norm_q_idx);

    static const float q_ema = []() {
        const char * env = getenv("LLAMA_LSA_Q_EMA");
        if (env && *env) {
            float v = (float) atof(env);
            if (v > 0.0f && v <= 1.0f) return v;
        }
        return 1.0f;
    }();

    if (lc.has_last_q && q_ema < 0.999f) {
        alignas(64) float blended[64];
        const float keep = 1.0f - q_ema;
        for (int d = 0; d < 64; ++d) {
            blended[d] = q_ema * norm_q_idx[d] + keep * lc.last_q_idx[d];
        }
        llama_lsa_l2_norm_64(blended, lc.last_q_idx);
    } else {
        std::memcpy(lc.last_q_idx, norm_q_idx, 64 * sizeof(float));
    }
    lc.has_last_q = true;
}

void llama_lsa_bucket_cache::sync_keys_from_kv_cache(
    int32_t il,
    const void * k_data,
    enum ggml_type k_type,
    uint32_t n_kv,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t buf_start_tok,
    uint32_t k_rot_dim) {

    if (!enabled || !k_data || weights.find(il) == weights.end()) {
        return;
    }

    auto & lc = caches[il];
    const auto & lw = weights[il];

    uint32_t start_tok = lc.n_blocks_clustered * hparams.n_cluster + (uint32_t) lc.unfinalized_positions.size();
    if (start_tok > n_kv) {
        lc.truncate(n_kv, hparams.n_cluster, hparams.n_b_bar, hparams.d_idx);
        start_tok = lc.n_blocks_clustered * hparams.n_cluster;
    }
    if (start_tok >= n_kv) {
        return;
    }

    GGML_ASSERT(n_head_kv > 0 && head_dim > 0);
    const uint32_t dim_per_head = lw.in_dim / n_head_kv;
    GGML_ASSERT(dim_per_head <= head_dim);
    const uint32_t rot_offset = head_dim - dim_per_head;

    const ggml_to_float_t to_float = ggml_get_type_traits(k_type)->to_float;
    const size_t head_bytes = ggml_row_size(k_type, head_dim);

    auto extract_token_heads = [&](uint32_t t, float * dst_row, float * head_f32) {
        const size_t tok_idx = (size_t) (t - buf_start_tok);
        for (uint32_t h = 0; h < n_head_kv; ++h) {
            if (k_rot_dim == 0 && k_type == GGML_TYPE_F16) {
                const ggml_fp16_t * p16 = ((const ggml_fp16_t *) k_data) + (tok_idx * n_head_kv + h) * head_dim + rot_offset;
                for (uint32_t d = 0; d < dim_per_head; ++d) {
                    dst_row[h * dim_per_head + d] = ggml_fp16_to_fp32(p16[d]);
                }
            } else if (k_rot_dim == 0 && k_type == GGML_TYPE_F32) {
                const float * p32 = ((const float *) k_data) + (tok_idx * n_head_kv + h) * head_dim + rot_offset;
                std::memcpy(dst_row + h * dim_per_head, p32, dim_per_head * sizeof(float));
            } else {
                const char * src_head = (const char *) k_data + (tok_idx * n_head_kv + h) * head_bytes;
                if (k_type == GGML_TYPE_F32) {
                    std::memcpy(head_f32, src_head, head_dim * sizeof(float));
                } else if (to_float) {
                    to_float(src_head, head_f32, head_dim);
                } else {
                    std::fill(head_f32, head_f32 + head_dim, 0.0f);
                }
                if (k_rot_dim > 0) {
                    llama_lsa_fwht_block_inplace(head_f32, head_dim, k_rot_dim);
                }
                std::memcpy(dst_row + h * dim_per_head, head_f32 + rot_offset, dim_per_head * sizeof(float));
            }
        }
    };

    const uint32_t n_to_sync = n_kv - start_tok;

    if (n_to_sync > 1) {
        // Fast chunked batch projection to keep memory within CPU cache (max 4096 tokens per chunk)
        const uint32_t chunk_size = 4096;
        std::vector<float> in_mat((size_t) chunk_size * lw.in_dim);
        std::vector<float> k_mat((size_t) chunk_size * hparams.d_idx);

        for (uint32_t chunk_start = start_tok; chunk_start < n_kv; chunk_start += chunk_size) {
            const uint32_t cur_batch = std::min(chunk_size, n_kv - chunk_start);

#if defined(_OPENMP) && !defined(__APPLE__)
            #pragma omp parallel for schedule(static) if(cur_batch >= 256)
            for (int32_t i = 0; i < (int32_t) cur_batch; ++i) {
                std::vector<float> head_f32(head_dim);
                uint32_t t = chunk_start + (uint32_t) i;
                float * in_row = in_mat.data() + (size_t) i * lw.in_dim;
                extract_token_heads(t, in_row, head_f32.data());
                llama_lsa_project_vec(lw.w_k.data(), in_row,
                                      k_mat.data() + (size_t) i * hparams.d_idx, hparams.d_idx, lw.in_dim);
            }
#else
            std::vector<float> head_f32(head_dim);
            for (uint32_t i = 0; i < cur_batch; ++i) {
                uint32_t t = chunk_start + i;
                float * in_row = in_mat.data() + (size_t) i * lw.in_dim;
                extract_token_heads(t, in_row, head_f32.data());
            }

#if defined(__APPLE__)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int) cur_batch, (int) hparams.d_idx, (int) lw.in_dim,
                        1.0f, in_mat.data(), (int) lw.in_dim,
                        lw.w_k.data(), (int) lw.in_dim,
                        0.0f, k_mat.data(), (int) hparams.d_idx);
#else
            for (uint32_t i = 0; i < cur_batch; ++i) {
                llama_lsa_project_vec(lw.w_k.data(), in_mat.data() + (size_t) i * lw.in_dim,
                                      k_mat.data() + (size_t) i * hparams.d_idx, hparams.d_idx, lw.in_dim);
            }
#endif
#endif

            for (uint32_t i = 0; i < cur_batch; ++i) {
                add_key_vector(il, (int32_t) (chunk_start + i), k_mat.data() + (size_t) i * hparams.d_idx);
            }
        }
    } else {
        if (lc.scratch_in_vec.size() < lw.in_dim) lc.scratch_in_vec.resize(lw.in_dim);
        if (lc.scratch_k_idx.size() < hparams.d_idx) lc.scratch_k_idx.resize(hparams.d_idx);
        std::vector<float> head_f32(head_dim);
        uint32_t t = start_tok;
        extract_token_heads(t, lc.scratch_in_vec.data(), head_f32.data());
        llama_lsa_project_vec(lw.w_k.data(), lc.scratch_in_vec.data(), lc.scratch_k_idx.data(), hparams.d_idx, lw.in_dim);
        add_key_vector(il, (int32_t) t, lc.scratch_k_idx.data());
    }
}

void llama_lsa_bucket_cache::sync_keys_from_kv_tensor(
    int32_t il,
    const ggml_tensor * k,
    uint32_t n_kv,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t k_rot_dim) {
    if (!enabled || !k || n_kv == 0) return;

    const ggml_tensor * base_k = k;
    size_t view_offs = 0;
    while (base_k && base_k->view_src) {
        view_offs += base_k->view_offs;
        base_k = base_k->view_src;
    }
    if (!base_k || !base_k->buffer) return;

    auto it_c = caches.find(il);
    auto it_w = weights.find(il);
    if (it_c == caches.end() || it_w == weights.end()) return;

    auto & lc = it_c->second;
    uint32_t start_tok = lc.n_blocks_clustered * hparams.n_cluster + (uint32_t) lc.unfinalized_positions.size();
    if (n_kv < start_tok) {
        lc.truncate(n_kv, hparams.n_cluster, hparams.n_b_bar, hparams.d_idx);
        start_tok = lc.n_blocks_clustered * hparams.n_cluster;
    }
    if (start_tok >= n_kv) {
        return;
    }

    if (ggml_backend_buffer_is_host(base_k->buffer) && base_k->data) {
        const void * ptr = (const char *) base_k->data + view_offs;
        sync_keys_from_kv_cache(il, ptr, base_k->type, n_kv, n_head_kv, head_dim, 0, k_rot_dim);
    } else {
        const size_t row_bytes = ggml_row_size(base_k->type, (int64_t) n_head_kv * head_dim);
        const uint32_t n_to_sync = n_kv - start_tok;
        const size_t copy_bytes = (size_t) n_to_sync * row_bytes;
        std::vector<uint8_t> host_buf(copy_bytes);
        ggml_backend_tensor_get(base_k, host_buf.data(), view_offs + (size_t) start_tok * row_bytes, copy_bytes);
        sync_keys_from_kv_cache(il, host_buf.data(), base_k->type, n_kv, n_head_kv, head_dim, start_tok, k_rot_dim);
    }
}

void llm_graph_input_lsa::set_input(const llama_ubatch * ubatch) {
    if (!lsa_cache || !lsa_cache->enabled || !ubatch || !ubatch->pos || ubatch->n_tokens == 0) {
        return;
    }
    const int32_t pos = ubatch->pos[0];
    auto & lc = lsa_cache->caches[il];
    const bool disable_cluster = getenv("LLAMA_LSA_DISABLE_CLUSTER") != nullptr;
    const bool disable_query   = getenv("LLAMA_LSA_NO_QUERY") != nullptr;

    if (pos == 0) {
        lc.clear();
    } else if (!disable_cluster && pos > 0 && k_cache && n_head_kv > 0 && head_dim > 0) {
        // Handle prompt-cache rewind without discarding still-valid clustered blocks
        const uint32_t synced_toks = lc.n_blocks_clustered * lsa_cache->hparams.n_cluster + (uint32_t) lc.unfinalized_positions.size();
        if ((uint32_t) pos < synced_toks) {
            lc.truncate((uint32_t) pos, lsa_cache->hparams.n_cluster, lsa_cache->hparams.n_b_bar, lsa_cache->hparams.d_idx);
        }
        // Incrementally sync closed blocks (< window_start) during both chunked prefill and decode
        const int32_t window_start = std::max(0, pos + 1 - (int32_t) lsa_cache->hparams.n_window);
        const uint32_t needed_blocks = (uint32_t) std::max(0, window_start / (int32_t) lsa_cache->hparams.n_cluster);
        if (lc.n_blocks_clustered < needed_blocks) {
            lsa_cache->sync_keys_from_kv_tensor(il, k_cache, needed_blocks * lsa_cache->hparams.n_cluster, n_head_kv, head_dim, k_rot_dim);
        }
    }
    if (!selected_indices || !selected_indices->buffer) {
        return;
    }
    const float * q_ptr = (!disable_query && !disable_cluster && lc.has_last_q) ? lc.last_q_idx : nullptr;
    if (ggml_backend_buffer_is_host(selected_indices->buffer) && selected_indices->data) {
        int32_t * out = (int32_t *) selected_indices->data;
        std::fill(out, out + n_sparse_padded, -1);
        lsa_cache->select_indices(il, pos, q_ptr, out, n_sparse);
    } else {
        lsa_cache->selected_indices_scratch.assign(n_sparse_padded, -1);
        lsa_cache->select_indices(il, pos, q_ptr, lsa_cache->selected_indices_scratch.data(), n_sparse);
        ggml_backend_tensor_set(selected_indices, lsa_cache->selected_indices_scratch.data(), 0, n_sparse_padded * sizeof(int32_t));
    }
}

