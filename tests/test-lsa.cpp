#include "llama-lsa.h"
#include "gguf.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <string>

static std::string create_synthetic_lsa_gguf(const char * out_path) {
    struct gguf_context * ctx = gguf_init_empty();
    gguf_set_val_u32(ctx, "lsa.n_cluster", 512);
    gguf_set_val_u32(ctx, "lsa.n_sink",    4);
    gguf_set_val_u32(ctx, "lsa.n_b_bar",   8);
    gguf_set_val_u32(ctx, "lsa.n_b_max",   16);
    gguf_set_val_u32(ctx, "lsa.d_idx",     64);
    gguf_set_val_u32(ctx, "lsa.n_window",  512);
    gguf_set_val_u32(ctx, "lsa.top_k",     2048);
    gguf_set_val_u32(ctx, "lsa.top_p",     512);
    gguf_set_val_u32(ctx, "lsa.pool_size", 4);

    const int n_layers = 16;
    const int in_dim = 768;
    const int d_idx = 64;

    struct ggml_init_params params = {
        /* .mem_size   = */ (size_t) n_layers * 2 * (in_dim * d_idx * sizeof(float) + 1024),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(params);
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 0.05f);

    for (int i = 0; i < n_layers; ++i) {
        int il = i * 4 + 3;
        for (char c : {'q', 'k'}) {
            char name[64];
            snprintf(name, sizeof(name), "blk.%d.lsa_proj_%c.weight", il, c);
            struct ggml_tensor * t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, in_dim, d_idx);
            ggml_set_name(t, name);
            float * d = (float *) t->data;
            for (int j = 0; j < in_dim * d_idx; ++j) {
                d[j] = dist(rng);
            }
            gguf_add_tensor(ctx, t);
        }
    }

    gguf_write_to_file(ctx, out_path, false);
    gguf_free(ctx);
    ggml_free(gctx);
    return std::string(out_path);
}

int main(int argc, char ** argv) {
    const char * lsa_path = argc > 1 ? argv[1] : "qwen38_27b_lsa.gguf";
    llama_lsa_bucket_cache cache;
    bool loaded = cache.load_from_gguf(lsa_path);
    if (!loaded && argc <= 1) {
        lsa_path = "../qwen38_27b_lsa.gguf";
        loaded = cache.load_from_gguf(lsa_path);
    }
    std::string temp_gguf;
    if (!loaded && argc <= 1) {
        temp_gguf = create_synthetic_lsa_gguf("/tmp/test_synthetic_lsa.gguf");
        lsa_path = temp_gguf.c_str();
        loaded = cache.load_from_gguf(lsa_path);
    }
    if (!loaded) {
        printf("FAIL: Failed to load LSA weights from %s\n", lsa_path);
        return 1;
    }
    printf("Testing D-LSA with sidecar file: '%s'\n", lsa_path);

    assert(cache.enabled);
    assert(cache.weights.size() >= 1);
    assert(cache.hparams.n_cluster == 512);
    assert(cache.hparams.n_sink == 4);
    assert(cache.hparams.d_idx == 64);
    assert(cache.hparams.n_window == 512);
    assert(cache.hparams.top_k == 2048);
    assert(cache.hparams.top_p == 512);
    assert(cache.hparams.pool_size == 4);
    printf("PASS: Loaded %zu attention layers and hyperparameters match LSA_SPEC.md\n", cache.weights.size());

    // Test first available layer
    int32_t test_layer = cache.weights.begin()->first;
    assert(cache.weights.find(test_layer) != cache.weights.end());
    uint32_t in_dim = cache.weights[test_layer].in_dim;
    assert(cache.weights[test_layer].w_q.size() == 64 * in_dim);
    assert(cache.weights[test_layer].w_k.size() == 64 * in_dim);
    printf("PASS: Layer %d projection weights verified (shape: [64, %u])\n", test_layer, in_dim);

    // Simulate key vector insertion for 1024 tokens (two full 512-token cluster blocks)
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    printf("Simulating streaming keys for 1024 tokens...\n");
    for (int pos = 0; pos < 1024; ++pos) {
        float raw_k[64];
        for (int d = 0; d < 64; ++d) {
            raw_k[d] = dist(rng);
        }
        cache.add_key_vector(test_layer, pos, raw_k);
    }

    auto & lc = cache.caches[test_layer];
    assert(lc.n_blocks_clustered == 2);
    assert(lc.all_centroids.size() == 128 * 64); // 2 blocks * 64 centroids * 64 dims
    assert(lc.bucket_ptrs.size() == 129);        // 128 buckets + 1
    assert(lc.bucket_indices.size() == 1024);    // Exactly 1024 keys clustered
    printf("PASS: Algorithm 1 Ward clustering produced exactly 128 buckets for 1024 tokens\n");

    // Verify all centroids are unit-norm
    for (size_t b = 0; b < 128; ++b) {
        float norm_sq = 0.0f;
        for (int d = 0; d < 64; ++d) {
            float v = lc.all_centroids[b * 64 + d];
            norm_sq += v * v;
        }
        if (std::abs(norm_sq - 1.0f) > 1e-3f) {
            printf("FAIL: Centroid %zu norm squared = %f (expected 1.0)\n", b, norm_sq);
            return 1;
        }
    }
    printf("PASS: All 128 centroids verified unit-norm ||c_b||_2 == 1.0\n");

    // Test bucket selection at query position 1600
    int32_t query_pos = 1600;
    float q_idx[64];
    for (int d = 0; d < 64; ++d) {
        q_idx[d] = dist(rng);
    }

    std::vector<int32_t> selected_indices(4096);
    auto t0 = std::chrono::high_resolution_clock::now();
    uint32_t n_selected = cache.select_indices(test_layer, query_pos, q_idx, selected_indices.data(), (uint32_t) selected_indices.size());
    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    printf("Selected %u sparse tokens in %.2f microseconds\n", n_selected, elapsed_us);
    assert(n_selected > 0);

    // Verify sink tokens (0, 1, 2, 3) are present
    for (int s = 0; s < 4; ++s) {
        assert(std::binary_search(selected_indices.begin(), selected_indices.begin() + n_selected, s));
    }
    printf("PASS: Attention sinks (0..3) guaranteed present\n");

    // Verify sliding window tokens are present (query_pos - 511 .. query_pos)
    for (int w = query_pos - 511; w <= query_pos; ++w) {
        assert(std::binary_search(selected_indices.begin(), selected_indices.begin() + n_selected, w));
    }
    printf("PASS: Local sliding window tokens (%d..%d) guaranteed present\n", query_pos - 511, query_pos);

    // Verify strictly monotonic ordering
    for (uint32_t i = 1; i < n_selected; ++i) {
        assert(selected_indices[i] > selected_indices[i - 1]);
    }
    printf("PASS: Selected indices strictly monotonic ascending\n");

    // Test sync_keys_from_kv_tensor via CPU backend buffer
    lc.clear();
    struct ggml_init_params k_params = { 1024 * 1024, nullptr, true };
    struct ggml_context * k_ctx = ggml_init(k_params);
    const uint32_t n_head_kv = 4;
    const uint32_t head_dim = 256;
    const uint32_t n_kv_test = 512;
    struct ggml_tensor * k_tensor = ggml_new_tensor_3d(k_ctx, GGML_TYPE_F32, head_dim, n_head_kv, n_kv_test);
    ggml_backend_buffer_t k_buf = ggml_backend_alloc_ctx_tensors_from_buft(k_ctx, ggml_backend_cpu_buffer_type());
    std::vector<float> host_k(head_dim * n_head_kv * n_kv_test, 0.1f);
    for (size_t i = 0; i < host_k.size(); ++i) {
        host_k[i] = dist(rng);
    }
    ggml_backend_tensor_set(k_tensor, host_k.data(), 0, host_k.size() * sizeof(float));
    cache.sync_keys_from_kv_tensor(test_layer, k_tensor, n_kv_test, n_head_kv, head_dim);
    assert(lc.n_blocks_clustered == 1);
    printf("PASS: sync_keys_from_kv_tensor clustered 512 KV-cache rows into 64 buckets\n");

    // Test block-diagonal Hadamard inverse FWHT (k_rot_dim = 64 on head_dim = 256)
    {
        std::vector<float> orig_k(head_dim * n_head_kv * n_kv_test);
        for (size_t i = 0; i < orig_k.size(); ++i) orig_k[i] = dist(rng);
        std::vector<float> rot_k = orig_k;
        const uint32_t k_rot_dim = 64;
        for (size_t h = 0; h < (size_t) n_head_kv * n_kv_test; ++h) {
            for (uint32_t off = 0; off < head_dim; off += k_rot_dim) {
                float * blk = rot_k.data() + h * head_dim + off;
                for (uint32_t len = 1; len < k_rot_dim; len <<= 1) {
                    for (uint32_t i = 0; i < k_rot_dim; i += (len << 1)) {
                        for (uint32_t j = 0; j < len; ++j) {
                            float u = blk[i + j], v = blk[i + len + j];
                            blk[i + j] = u + v;
                            blk[i + len + j] = u - v;
                        }
                    }
                }
                const float inv_s = 1.0f / sqrtf((float) k_rot_dim);
                for (uint32_t i = 0; i < k_rot_dim; ++i) blk[i] *= inv_s;
            }
        }
        lc.clear();
        cache.sync_keys_from_kv_cache(test_layer, orig_k.data(), GGML_TYPE_F32, n_kv_test, n_head_kv, head_dim, 0, 0);
        std::vector<float> ref_centroids = lc.all_centroids;

        lc.clear();
        cache.sync_keys_from_kv_cache(test_layer, rot_k.data(), GGML_TYPE_F32, n_kv_test, n_head_kv, head_dim, 0, k_rot_dim);
        assert(lc.all_centroids.size() == ref_centroids.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref_centroids.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(lc.all_centroids[i] - ref_centroids[i]));
        }
        assert(max_diff < 1e-4f);
        printf("PASS: Block-diagonal Hadamard FWHT (k_rot_dim=64) exact inversion verified (max_diff=%.2e)\n", max_diff);
    }

    // Test truncate(n_keep) preserves completed blocks for --cache-prompt
    {
        lc.clear();
        for (int pos = 0; pos < 1536; ++pos) {
            float raw_k[64];
            for (int d = 0; d < 64; ++d) raw_k[d] = dist(rng);
            cache.add_key_vector(test_layer, pos, raw_k);
        }
        assert(lc.n_blocks_clustered == 3);
        lc.truncate(1100, cache.hparams.n_cluster, cache.hparams.n_b_bar, cache.hparams.d_idx);
        assert(lc.n_blocks_clustered == 2);
        assert(lc.all_centroids.size() == 128 * 64);
        assert(lc.bucket_ptrs.size() == 129);
        assert(lc.bucket_indices.size() == 1024);
        printf("PASS: truncate(1100) preserved 2 completed Ward blocks (128 centroids, 1024 tokens)\n");
    }

    // Test Query-Aware needle retrieval vs StreamingLLM (q_idx == nullptr)
    {
        lc.clear();
        const int needle_pos = 100; // Far outside window and outside recent top_k=256!
        float needle_vec[64] = {0.0f};
        needle_vec[0] = 1.0f; // Pure e_0 direction
        // Temporarily narrow top_k/top_p to verify selective far-range retrieval
        const uint32_t saved_top_k = cache.hparams.top_k;
        const uint32_t saved_top_p = cache.hparams.top_p;
        cache.hparams.top_k = 128;
        cache.hparams.top_p = 16;

        for (int pos = 0; pos < 2048; ++pos) {
            float raw_k[64] = {0.0f};
            if (pos >= needle_pos && pos < needle_pos + 4) {
                raw_k[0] = 1.0f; // 4-token pool aligned with e_0
            } else {
                raw_k[1 + (pos % 62)] = 1.0f; // Orthogonal to e_0
            }
            cache.add_key_vector(test_layer, pos, raw_k);
        }

        std::vector<int32_t> idx_query(1024), idx_null(1024);
        uint32_t n_q = cache.select_indices(test_layer, 2600, needle_vec, idx_query.data(), 1024);
        uint32_t n_n = cache.select_indices(test_layer, 2600, nullptr,    idx_null.data(),  1024);
        bool found_q = std::binary_search(idx_query.begin(), idx_query.begin() + n_q, needle_pos);
        bool found_n = std::binary_search(idx_null.begin(),  idx_null.begin()  + n_n, needle_pos);
        assert(found_q && !found_n);
        printf("PASS: Query-Aware D-LSA retrieved far needle pos=%d (found_query=%d, found_null=%d)\n",
               needle_pos, (int) found_q, (int) found_n);

        cache.hparams.top_k = saved_top_k;
        cache.hparams.top_p = saved_top_p;
    }

    ggml_backend_buffer_free(k_buf);
    ggml_free(k_ctx);

    printf("\nALL LSA UNIT TESTS PASSED SUCCESSFULLY!\n");
    return 0;
}
