#pragma once

#include "ggml.h"
#include "llama-graph.h"
#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

// Hyperparameters for Latent Sparse Attention (D-LSA)
struct llama_lsa_hyperparams {
    uint32_t n_cluster  = 512;   // tokens per cluster block
    uint32_t n_sink     = 4;     // initial sink tokens always retained
    uint32_t n_b_bar    = 8;     // average tokens per bucket (512 / 8 = 64 buckets/block)
    uint32_t n_b_max    = 16;    // max tokens per bucket
    uint32_t d_idx      = 64;    // index projection dimension
    uint32_t n_window   = 512;   // local sliding window size
    uint32_t top_k      = 2048;  // long-range tokens gathered
    uint32_t top_p      = 512;   // number of top buckets selected
    uint32_t pool_size  = 4;     // consecutive keys grouped before Ward merge
};

// Projection weights for one full-attention layer
struct llama_lsa_layer_weights {
    int32_t il = -1;
    uint32_t in_dim = 768;
    // Projection matrices stored row-major in FP32 on CPU host for fast BLAS/NEON
    // Shape: [d_idx=64, in_dim]
    std::vector<float> w_q; // [d_idx * in_dim]
    std::vector<float> w_k; // [d_idx * in_dim]
};

// Centroids and CSR bucket membership for one layer
struct llama_lsa_layer_cache {
    int32_t il = -1;
    uint32_t n_blocks_clustered = 0;

    // Unit-norm centroids c_b for all finalized blocks:
    // Shape: [total_buckets, d_idx=64]
    std::vector<float> all_centroids;

    // CSR token index lists:
    // bucket_ptrs has size (total_buckets + 1)
    // bucket_indices has size (total_keys_in_buckets)
    std::vector<int32_t> bucket_ptrs;
    std::vector<int32_t> bucket_indices;

    // Temporary storage for keys in the current (open) cluster block:
    // Stores unit-normalized k^(idx) (64 floats each)
    std::vector<float> unfinalized_k_idx;
    std::vector<int32_t> unfinalized_positions;

    // Pre-allocated zero-alloc scratch buffers (all platforms: Linux/Zen5, macOS/Metal, Windows)
    std::vector<float>    scratch_scores;
    std::vector<uint32_t> scratch_bucket_order;
    std::vector<int32_t>  scratch_bucket_tokens;
    std::vector<float>    scratch_in_vec;
    std::vector<float>    scratch_k_idx;
    std::vector<float>    q_tail_staging;

    // Latest GPU-captured unit-normalized query vector for query-aware bucket selection
    alignas(64) float last_q_idx[64] = {0.0f};
    bool has_last_q = false;
    uint32_t n_head_q = 0;
    uint32_t n_head_kv = 0;
    uint32_t dim_per_head = 0;

    void clear() {
        n_blocks_clustered = 0;
        all_centroids.clear();
        bucket_ptrs.clear();
        bucket_ptrs.push_back(0);
        bucket_indices.clear();
        unfinalized_k_idx.clear();
        unfinalized_positions.clear();
        has_last_q = false;
    }

    // Preserve completed Ward blocks up to n_keep (for llama-server --cache-prompt)
    void truncate(uint32_t n_keep, uint32_t n_cluster, uint32_t n_b_bar, uint32_t d_idx) {
        const uint32_t keep_blocks = n_cluster > 0 ? (n_keep / n_cluster) : 0;
        if (keep_blocks < n_blocks_clustered) {
            const uint32_t buckets_per_block = n_b_bar > 0 ? (n_cluster / n_b_bar) : 64;
            const uint32_t keep_buckets = keep_blocks * buckets_per_block;
            n_blocks_clustered = keep_blocks;
            all_centroids.resize((size_t) keep_buckets * d_idx);
            if (bucket_ptrs.size() > (size_t) keep_buckets + 1) {
                bucket_ptrs.resize((size_t) keep_buckets + 1);
            }
            if (!bucket_ptrs.empty()) {
                bucket_indices.resize((size_t) bucket_ptrs.back());
            } else {
                bucket_ptrs.push_back(0);
                bucket_indices.clear();
            }
        }
        unfinalized_positions.clear();
        unfinalized_k_idx.clear();
        has_last_q = false;
    }
};

// Global LSA bucket cache managing all 16 attention layers
struct llama_lsa_bucket_cache {
    llama_lsa_hyperparams hparams;
    std::string sidecar_path;
    bool enabled = false;

    // 16 global attention layers for Qwen 3.8 27B:
    // (layer + 1) % 4 == 0 (3, 7, 11, 15, ..., 63)
    std::unordered_map<int32_t, llama_lsa_layer_weights> weights;
    std::unordered_map<int32_t, llama_lsa_layer_cache>   caches;

    // Reusable scratch buffer for selected indices (zero-copy with Metal)
    std::vector<int32_t> selected_indices_scratch;

#if defined(__APPLE__)
    // Metal zero-alloc scratch buffers to eliminate per-token heap allocations
    std::vector<float> metal_scratch_in_vec;
    std::vector<float> metal_scratch_k_idx;
    std::vector<int32_t> metal_scratch_bucket_tokens;
#endif

    llama_lsa_bucket_cache() = default;
    ~llama_lsa_bucket_cache() = default;

    bool load_from_gguf(const char * path, int32_t override_top_k = 0);
    void clear();

    // Key accumulation and clustering
    void add_key_vector(int32_t il, int32_t pos, const float * k_idx_64);
    void check_and_cluster_block(int32_t il);

    // Bucket selection: fills selected_indices with sorted unique token positions
    uint32_t select_indices(
        int32_t il,
        int32_t query_pos,
        const float * q_idx_64,
        int32_t * out_indices,
        uint32_t max_indices);

    // Build lightweight GPU-side capture of the last token's post-RoPE pre-Hadamard Q tail
    // (shape: [dim_per_head, n_head]) without breaking CUDA Graph capture.
    ggml_tensor * build_q_tail_capture(
        ggml_context * ctx0,
        ggml_cgraph * gf,
        int32_t il,
        ggml_tensor * Qcur,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim);

    // Project captured Q tail [dim_per_head, n_head] into unit-norm 64-dim last_q_idx
    void update_query_from_q_tail(
        int32_t il,
        const float * q_tail_heads,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t dim_per_head);

    // Sync accumulated KV cache keys into LSA bucket indexer
    // k_rot_dim: Hadamard rotation block size (0 = unrotated, else 64/128/256)
    void sync_keys_from_kv_cache(
        int32_t il,
        const void * k_data,
        enum ggml_type k_type,
        uint32_t n_kv,
        uint32_t n_head_kv,
        uint32_t head_dim,
        uint32_t buf_start_tok = 0,
        uint32_t k_rot_dim = 0);

    // Backend-aware KV key synchronization (zero-copy on CPU/Metal host buffers,
    // incremental ggml_backend_tensor_get staging on discrete CUDA GPUs)
    void sync_keys_from_kv_tensor(
        int32_t il,
        const ggml_tensor * k,
        uint32_t n_kv,
        uint32_t n_head_kv,
        uint32_t head_dim,
        uint32_t k_rot_dim = 0);
};

// Input descriptor for LSA sparse index gathering in GGML graph
class llm_graph_input_lsa : public llm_graph_input_i {
public:
    llm_graph_input_lsa(
        llama_lsa_bucket_cache * lsa_cache,
        int32_t il,
        ggml_tensor * selected_indices,
        uint32_t n_sparse,
        uint32_t n_sparse_padded = 0,
        ggml_tensor * k_cache = nullptr,
        uint32_t n_head_kv = 0,
        uint32_t head_dim = 0,
        uint32_t k_rot_dim = 0)
        : lsa_cache(lsa_cache), il(il), selected_indices(selected_indices), n_sparse(n_sparse),
          n_sparse_padded(n_sparse_padded ? n_sparse_padded : n_sparse),
          k_cache(k_cache), n_head_kv(n_head_kv), head_dim(head_dim), k_rot_dim(k_rot_dim) {}
    virtual ~llm_graph_input_lsa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        if (!lsa_cache || !lsa_cache->enabled) {
            return selected_indices == nullptr;
        }
        const int32_t cur_pos = (params.ubatch.pos && params.ubatch.n_tokens > 0) ? params.ubatch.pos[0] : 0;
        const int32_t lsa_min_pos = getenv("LLAMA_LSA_FORCE_SPARSE")
            ? (int32_t) lsa_cache->hparams.n_window
            : (int32_t) (lsa_cache->hparams.n_sink + lsa_cache->hparams.top_k + lsa_cache->hparams.n_window);
        const bool new_use_lsa = (params.ubatch.pos != nullptr) &&
                                 (params.ubatch.n_tokens == 1) &&
                                 (cur_pos >= lsa_min_pos);
        const bool old_use_lsa = (selected_indices != nullptr);
        if (new_use_lsa != old_use_lsa) {
            return false;
        }
        if (!new_use_lsa) {
            return true;
        }
        const uint32_t max_sparse = lsa_cache->hparams.n_sink +
                                    lsa_cache->hparams.top_k +
                                    lsa_cache->hparams.n_window;
        const uint32_t new_n_sparse = std::min((uint32_t) (cur_pos + 1), max_sparse);
        const uint32_t new_n_sparse_padded = GGML_PAD(max_sparse, 128);
        if (selected_indices->ne[0] != (int64_t) new_n_sparse_padded || n_sparse_padded != new_n_sparse_padded) {
            return false;
        }
        this->n_sparse = new_n_sparse;
        return true;
    }

    llama_lsa_bucket_cache * lsa_cache;
    int32_t il;
    ggml_tensor * selected_indices;
    uint32_t n_sparse;
    uint32_t n_sparse_padded;
    ggml_tensor * k_cache;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t k_rot_dim;
};

// Fast vector math routines optimized with Apple Accelerate and ARM NEON
void llama_lsa_l2_norm_64(const float * in, float * out);
float llama_lsa_dot_64(const float * a, const float * b);
void llama_lsa_score_centroids(const float * q_hat, const float * centroids, float * scores, size_t n_centroids);
void llama_lsa_project_vec(const float * w, const float * in, float * out, uint32_t d_idx, uint32_t in_dim);

