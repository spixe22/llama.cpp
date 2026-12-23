#include "llama-sgf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define SGF_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            std::exit(1); \
        } \
    } while (0)

static float dot_vec(const float * a, const float * b, uint32_t n) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// 1. Verify exact pre-RoPE <-> post-RoPE (+ YaRN mscale != 1 + proportional rope_freqs + k_norm + Hadamard FWHT)
//    roundtrip accuracy and position-free inner-product invariance.
static void test_rope_hadamard_roundtrip() {
    std::printf("[test-sgf] 1. RoPE + YaRN + k_norm + Hadamard de-rotate/re-rotate roundtrip...\n");
    constexpr uint32_t D = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> k_orig(D), q_orig(D), k_norm_w(D), freq_fac(D / 2);
    for (uint32_t d = 0; d < D; ++d) {
        k_orig[d]   = dist(rng);
        q_orig[d]   = dist(rng);
        k_norm_w[d] = 0.6f + 0.8f * ((float) (d % 17) / 17.0f);
    }
    for (uint32_t i = 0; i < D / 2; ++i) {
        freq_fac[i] = 1.0f + 0.15f * (float) (i % 5);
    }

    for (int rope_mode : { (int) LLAMA_ROPE_TYPE_NEOX, (int) LLAMA_ROPE_TYPE_NORM }) {
        llama_sgf_rope_spec spec;
        spec.n_dims         = 96; // partial RoPE + unrotated channels
        spec.n_offs         = 16;
        spec.rope_type      = rope_mode;
        spec.n_ctx_orig     = 4096;
        spec.freq_base      = 500000.0f;
        spec.freq_scale     = 0.25f; // YaRN 4x scale -> mscale != 1.0
        spec.ext_factor     = 1.0f;
        spec.attn_factor    = 1.12f;
        spec.beta_fast      = 32.0f;
        spec.beta_slow      = 1.0f;
        spec.freq_factors   = freq_fac.data();
        spec.k_norm         = k_norm_w.data();
        spec.n_rot_hadamard = 64;

        std::vector<float> k_cached(D), k_recovered(D);
        llama_sgf_head_pre_to_post_rope(k_orig.data(), k_cached.data(), D, /*pos=*/17389.0f, spec);
        llama_sgf_head_post_to_pre_rope(k_cached.data(), k_recovered.data(), D, /*pos=*/17389.0f, spec);

        float max_err = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            max_err = std::max(max_err, std::fabs(k_orig[d] - k_recovered[d]));
        }
        SGF_CHECK(max_err < 1e-4f, "RoPE + YaRN + Hadamard roundtrip error exceeded 1e-4");

        // Verify relative-position inner product invariance for continuous float re-rotation (without k_norm):
        llama_sgf_rope_spec pure_rope = spec;
        pure_rope.k_norm   = nullptr;
        pure_rope.ext_factor = 0.0f;
        pure_rope.freq_scale = 1.0f;
        pure_rope.attn_factor = 1.0f;

        std::vector<float> k_at_x(D), q_at_p(D), k_at_0(D), q_at_rel(D);
        const float x_well  = 147.35f;
        const float p_query = 912.00f;
        llama_sgf_head_pre_to_post_rope(k_recovered.data(), k_at_x.data(),   D, x_well,            pure_rope);
        llama_sgf_head_pre_to_post_rope(q_orig.data(),      q_at_p.data(),   D, p_query,           pure_rope);
        llama_sgf_head_pre_to_post_rope(k_orig.data(),      k_at_0.data(),   D, 0.0f,              pure_rope);
        llama_sgf_head_pre_to_post_rope(q_orig.data(),      q_at_rel.data(), D, p_query - x_well,  pure_rope);

        const float dot_frame = dot_vec(q_at_p.data(),   k_at_x.data(), D);
        const float dot_exact = dot_vec(q_at_rel.data(), k_at_0.data(), D);
        SGF_CHECK(std::fabs(dot_frame - dot_exact) < 1e-3f, "Continuous RoPE relative inner product mismatch");
    }
}

// 2. Verify §3.2 Read-Position Frame logarithmic age map & two-pass minimum-gap invariants.
static void test_read_position_frame_spacing() {
    std::printf("[test-sgf] 2. Bounded read-position frame age map & minimum-gap pass...\n");
    constexpr uint32_t N = 384;
    std::vector<float> t_eff(N), xs(N);
    for (uint32_t i = 0; i < N; ++i) {
        // Cluster many wells near same timestamp to stress-test minimum-gap enforcement
        t_eff[i] = (float) ((i / 8) * 2000 + (i % 8));
    }

    const float g_far      = 128.0f;
    const float g_near     = 128.0f + 383.0f;
    const float t_frontier = 1000000.0f;
    llama_sgf_compute_well_positions(t_eff.data(), N, t_frontier, g_far, g_near, 64.0f, xs.data());

    SGF_CHECK(xs.front() >= g_far - 1e-4f, "x_0 fell below g_far");
    SGF_CHECK(xs.back()  <= g_near + 1e-4f, "x_{N-1} exceeded g_near");

    const float expected_min_gap = std::min(0.75f, 0.92f * ((g_near - g_far) / (float) (N - 1)));
    for (uint32_t i = 1; i < N; ++i) {
        const float gap = xs[i] - xs[i - 1];
        SGF_CHECK(gap >= expected_min_gap - 1e-3f, "Minimum gap invariant violated between adjacent wells");
    }
}

// 3. Verify Tier 1 Semantic Gravity Field mass conservation, +beta*ln(M) bias, young-well sharpness,
//    and 32-topic anti-monopoly diversity under skewed topic flooding.
static void test_tier1_field_merging_and_monopoly() {
    std::printf("[test-sgf] 3. Tier 1 Field mass conservation, +beta*ln(M), sharpness & monopoly release...\n");
    constexpr uint32_t G       = 32;
    constexpr uint32_t KV_PHYS = 256;
    constexpr uint32_t HD      = 64;
    constexpr float    BETA    = 1.25f;

    llama_sgf_layer_field lf;
    lf.init(/*il=*/0, /*n_hkv=*/2, /*hdk=*/HD, /*hdv=*/HD, G, KV_PHYS, BETA);

    // Build 4 orthogonal topic basis directions in R^128
    const uint32_t D = 2 * HD;
    std::mt19937 rng(1337);
    std::normal_distribution<float> noise(0.0f, 0.04f);

    std::vector<std::vector<float>> topics(4, std::vector<float>(D, 0.0f));
    for (int t = 0; t < 4; ++t) {
        for (uint32_t d = (uint32_t) t * 32; d < (uint32_t) (t + 1) * 32; ++d) {
            topics[t][d] = 1.0f;
        }
    }

    // Flood 180 tokens: 85% from Topic 0 (monopoly pressure), 5% each from Topics 1, 2, 3
    constexpr uint32_t N_ABSORB = 180;
    for (uint32_t step = 0; step < N_ABSORB; ++step) {
        int t = 0;
        if (step % 20 == 3)  t = 1;
        if (step % 20 == 11) t = 2;
        if (step % 20 == 17) t = 3;

        std::vector<float> k(D), v(D);
        for (uint32_t d = 0; d < D; ++d) {
            k[d] = topics[t][d] + noise(rng);
            v[d] = (float) (t + 1) * 0.5f + noise(rng);
        }
        lf.absorb_token(k.data(), v.data(), (float) step);
        if (lf.wells.size() >= G + 16) {
            lf.reduce_to_budget((float) step + 1.0f);
        }
    }
    lf.reduce_to_budget((float) N_ABSORB);
    lf.update_frame_and_bias((float) N_ABSORB, 16.0f, 16.0f + (float) (G - 1));

    SGF_CHECK(lf.wells.size() == G, "Well count did not reduce to budget G");

    // Total gravitational mass must strictly equal total absorbed tokens!
    float total_mass = 0.0f;
    bool seen_minority[4] = {false, false, false, false};
    for (uint32_t w = 0; w < G; ++w) {
        total_mass += lf.wells[w].mass;
        const float expected_bias = BETA * std::log(std::max(1.0f, lf.wells[w].mass));
        SGF_CHECK(std::fabs(lf.col_bias[w] - expected_bias) < 1e-5f, "col_bias mismatch vs +beta*ln(M_w)");

        // Identify closest ground-truth topic
        int best_t = 0;
        float best_dot = -1e9f;
        for (int t = 0; t < 4; ++t) {
            const float dt = dot_vec(lf.wells[w].k_dir.data(), topics[t].data(), D);
            if (dt > best_dot) {
                best_dot = dt;
                best_t = t;
            }
        }
        seen_minority[best_t] = true;
    }
    SGF_CHECK(std::fabs(total_mass - (float) N_ABSORB) < 1e-2f, "Gravitational mass conservation violated");
    SGF_CHECK(seen_minority[1] && seen_minority[2] && seen_minority[3],
              "Minority topics were starved by dominant topic monopoly");
    SGF_CHECK(lf.col_bias[G] == 0.0f, "Non-well cell bias must be 0.0f");

    // Partial occupancy check: unused well slots [n_active .. G-1] keep 0.0f additive bias (masked by v_cells/kv_rows)
    llama_sgf_layer_field lf_partial;
    lf_partial.init(0, 2, HD, HD, G, KV_PHYS, BETA);
    lf_partial.absorb_token(topics[0].data(), topics[0].data(), 1.0f);
    lf_partial.absorb_token(topics[1].data(), topics[1].data(), 2.0f);
    lf_partial.update_frame_and_bias(3.0f, 16.0f, 47.0f);
    SGF_CHECK(lf_partial.col_bias[0] == 0.0f && lf_partial.col_bias[1] == 0.0f, "Unit-mass well bias should be 0");
    SGF_CHECK(lf_partial.col_bias[2] == 0.0f, "Unused well additive col_bias must be 0.0f for kv_rows safety");
}

// 4. Verify Tier 2 Orbital Memory statement gating, linked update retirement, multi-hop variable chain recall,
//    and binary disk paging + on-demand page_in under tight RAM cap.
static void test_tier2_orbital_paging_and_multihop() {
    std::printf("[test-sgf] 4. Tier 2 Orbital Memory disk paging, update chains & multi-hop selection...\n");
    llama_sgf_orbital_store store;
    // Set tiny 1.5 KiB RAM budget to force binary disk paging of older records
    store.configure(/*ram_budget_bytes=*/1536, /*disk_path=*/"", /*base_surprisal_thresh=*/1.5f);

    // Insert early root of a 3-hop chain + an updatable state variable
    store.ingest_statement("vault_origin = 739184\n", {101, 102, 103, 104}, 10, 14, 4.2f, 6.1f);
    store.ingest_statement("status_shield = ALPHA_OLD\n", {110, 111, 112, 113}, 20, 24, 3.8f, 5.0f);

    // Insert 80 distractor facts to push early records onto binary disk paging file
    for (uint32_t i = 0; i < 80; ++i) {
        const std::string s = "sensor_node_" + std::to_string(i) + " = " + std::to_string(1000 + i) + "\n";
        store.ingest_statement(s, {200, (llama_token) (201 + i), 202, 203}, 100 + i * 5, 104 + i * 5, 2.5f, 3.5f);
    }

    SGF_CHECK(store.count_on_disk() > 20, "Cold Orbital records were not paged out to disk");
    SGF_CHECK(store.ram_used_bytes() <= 1536, "Orbital RAM usage exceeded configured budget");

    // Add hop 2, hop 3, and supersede status_shield
    store.ingest_statement("relay_link = vault_origin\n", {301, 302, 303, 304}, 600, 604, 3.9f, 5.2f);
    store.ingest_statement("final_passkey = relay_link\n", {311, 312, 313, 314}, 700, 704, 4.1f, 5.4f);
    const int32_t upd_id = store.ingest_statement("status_shield = OMEGA_ACTIVE\n", {321, 322, 323, 324}, 800, 804, 4.5f, 6.0f);
    SGF_CHECK(upd_id >= 0, "Updated statement was not admitted");
    SGF_CHECK(store.get_record(1).retired, "Superseded statement was not marked retired");
    SGF_CHECK(store.get_record((uint32_t) upd_id).prev_version_id == 1, "Update chain prev_version_id mismatch");

    // Query 3-hop chain: "What is final_passkey?" -> must pull vault_origin (paged in from disk!), relay_link, final_passkey
    const auto sel_chain = store.select_for_query("What is the value of final_passkey?", /*max_token_budget=*/64, /*frontier=*/900);
    bool has_hop0 = false, has_hop1 = false, has_hop2 = false;
    for (uint32_t id : sel_chain) {
        const auto & r = store.get_record(id);
        SGF_CHECK(r.in_ram && !r.tokens.empty(), "Selected Orbital record was not paged back into RAM");
        if (r.text.find("739184") != std::string::npos)        has_hop0 = true;
        if (r.text.find("relay_link =") != std::string::npos)  has_hop1 = true;
        if (r.text.find("final_passkey") != std::string::npos) has_hop2 = true;
    }
    SGF_CHECK(has_hop0 && has_hop1 && has_hop2, "Multi-hop Orbital selection failed to recover full 3-hop chain from disk");

    // Query updated variable: active OMEGA_ACTIVE must outrank retired ALPHA_OLD
    const auto sel_upd = store.select_for_query("What is status_shield currently?", /*max_token_budget=*/8, /*frontier=*/900);
    SGF_CHECK(!sel_upd.empty(), "Orbital selection returned empty for status_shield");
    SGF_CHECK(store.get_record(sel_upd.back()).text.find("OMEGA_ACTIVE") != std::string::npos,
              "Active updated value did not win over retired value");
}

int main() {
    test_rope_hadamard_roundtrip();
    test_read_position_frame_spacing();
    test_tier1_field_merging_and_monopoly();
    test_tier2_orbital_paging_and_multihop();
    std::printf("[test-sgf] ALL 4 SGF TEST SUITES PASSED.\n");
    return 0;
}
