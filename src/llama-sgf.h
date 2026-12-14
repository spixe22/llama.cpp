#pragma once

#include "llama.h"
#include "llama-graph.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_context;
struct llama_model;
struct llama_hparams;
struct llama_cparams;
struct llama_rope_params;
struct llama_batch_ext;
class  llama_kv_cache;
class  llama_memory_recurrent;

//
// Math & Frame Primitives (exposed for deterministic unit tests in test-sgf)
//

struct llama_sgf_rope_spec {
    int32_t n_dims      = 0;
    int32_t n_offs      = 0;
    int32_t rope_type   = LLAMA_ROPE_TYPE_NEOX;
    int32_t n_ctx_orig  = 4096;
    float   freq_base   = 10000.0f;
    float   freq_scale  = 1.0f;
    float   ext_factor  = 0.0f;
    float   attn_factor = 1.0f;
    float   beta_fast   = 32.0f;
    float   beta_slow   = 1.0f;
    const float * freq_factors = nullptr; // optional [n_dims / 2]
    const float * k_norm       = nullptr; // optional post-RoPE RMS weight [head_dim]
    uint32_t n_rot_hadamard    = 0;       // 0 = none, else power-of-2 block FWHT size
};

// In-place orthonormal block Walsh-Hadamard transform (H^-1 == H)
void llama_sgf_fwht_block_inplace(float * x, uint32_t head_dim, uint32_t block_dim);

// Convert cached post-RoPE (+ optional post-RoPE k_norm + Hadamard) head vector -> position-free pre-RoPE k_pre
void llama_sgf_head_post_to_pre_rope(
        const float * src_post,
              float * dst_pre,
           uint32_t   head_dim,
              float   pos_stored,
        const llama_sgf_rope_spec & spec);

// Convert position-free pre-RoPE k_pre -> cached post-RoPE (+ optional k_norm + Hadamard) at continuous float pos
void llama_sgf_head_pre_to_post_rope(
        const float * src_pre,
              float * dst_post,
           uint32_t   head_dim,
              float   pos_target,
        const llama_sgf_rope_spec & spec);

// Section 3.2 Bounded Read-Position Frame: logarithmic age map + two-pass minimum-gap enforcement
// Maps effective creation steps t_eff[0..n-1] (sorted ascending) into strictly increasing x_out[0..n-1] in [g_far, g_near].
void llama_sgf_compute_well_positions(
        const float * t_eff,
           uint32_t   n_wells,
              float   t_frontier,
              float   g_far,
              float   g_near,
              float   tau_age,
              float * x_out);

//
// Tier 1: Per-Layer Semantic Gravity Field State
//

struct llama_sgf_well {
    std::vector<float> k_pre;     // [n_embd_k_gqa] position-free pre-RoPE key centroid
    std::vector<float> v_vec;     // [n_embd_v_gqa] value centroid
    std::vector<float> k_dir;     // [n_embd_k_gqa] L2-unit key direction for cosine merge cost
    float    mass       = 1.0f;   // M_w >= 1.0 (sum of absorbed token masses)
    float    t_birth    = 0.0f;   // step of initial creation
    float    t_eff      = 0.0f;   // mass-weighted effective step
    float    x_frame    = 0.0f;   // assigned continuous position in [g_far, g_near]
    uint32_t merges     = 0;      // merge count
    uint32_t topic_id   = 0;      // assigned topic prototype in [0..31]
};

struct llama_sgf_layer_field {
    static constexpr uint32_t N_TOPICS = 32;

    int32_t  il           = -1;
    uint32_t n_head_kv    = 0;
    uint32_t head_dim_k   = 0;
    uint32_t head_dim_v   = 0;
    uint32_t n_embd_k_gqa = 0;
    uint32_t n_embd_v_gqa = 0;
    uint32_t max_wells    = 384;
    float    mass_bias    = 1.0f;

    llama_sgf_rope_spec rope_spec;
    std::vector<float>  host_freq_factors;
    std::vector<float>  host_k_norm;
    float               k_scale_val = 1.0f;
    float               v_scale_val = 1.0f;

    std::vector<llama_sgf_well> wells; // size <= max_wells after reduce_to_budget()

    // Online 32-prototype spherical topic codebook
    uint32_t           n_topics_init = 0;
    std::vector<float> topic_protos; // [N_TOPICS * n_embd_k_gqa]
    float              topic_mass[N_TOPICS] = {0.0f};

    // Cached column bias [kv_size_phys]: +beta*ln(M_w) for active wells [0..n_active-1], 0 elsewhere
    // (empty cells are already masked to -INF or omitted via kv_rows by llama_kv_cache::set_input_attn_mask)
    std::vector<float> col_bias;

    void init(int32_t layer_il, uint32_t n_hkv, uint32_t hdk, uint32_t hdv,
              uint32_t g_max, uint32_t kv_phys, float beta);
    void clear();

    uint32_t assign_and_update_topic(const float * k_dir, float mass);
    void     recompute_topic_masses();

    // Absorb one pre-RoPE token (K, V) at step t_step
    void absorb_token(const float * k_pre_in, const float * v_in, float t_step);

    // Reduce wells down to max_wells using gravitational merge cost, young-well sharpness rule,
    // and anti-monopoly topic release; returns {merges_done, monopoly_compressions}.
    std::pair<uint64_t, uint64_t> reduce_to_budget(float t_frontier);

    // Sort wells by t_eff, compute §3.2 positions in [g_far, g_near], and refresh col_bias
    void update_frame_and_bias(float t_frontier, float g_far, float g_near);
};

//
// Tier 2: Orbital Memory Record Store (Surprisal-Gated + RAM Budget + Binary Disk Paging + Multi-Hop Links)
//

struct llama_sgf_orbital_record {
    uint32_t    id              = 0;
    uint64_t    true_pos_start  = 0;
    uint64_t    true_pos_end    = 0;
    uint64_t    last_access_seq = 0;
    float       mean_surprisal  = 0.0f;
    float       max_surprisal   = 0.0f;
    float       content_density = 0.0f;
    bool        retired         = false;  // superseded by a newer update to the same key/entity
    bool        is_summary      = false;  // document word-frequency overview sketch
    bool        in_ram          = true;
    int32_t     prev_version_id = -1;     // linked update history (older retired copy)
    int32_t     superseded_by   = -1;     // newer record that updated this entity/variable
    uint64_t    disk_offset     = 0;
    uint32_t    disk_byte_len   = 0;
    uint32_t    n_tokens_meta   = 0;

    std::vector<uint32_t> term_hashes;    // normalized content word hashes for BM25/IDF
    std::vector<std::string> lhs_keys;    // updated/defined variable or entity handles
    std::vector<std::string> ref_entities;// all referenced entity/variable handles (for multi-hop traversal)
    std::vector<uint32_t> linked_ids;     // bounded co-reference / update graph neighbors

    // Resident payload (cleared when paged out to disk_file; restored on demand by page_in)
    std::string              text;
    std::vector<llama_token> tokens;

    size_t ram_payload_bytes() const {
        return in_ram ? (text.capacity() + tokens.capacity() * sizeof(llama_token)) : 0;
    }
};

class llama_sgf_orbital_store {
public:
    llama_sgf_orbital_store() = default;
    ~llama_sgf_orbital_store();

    void configure(size_t ram_budget_bytes, const std::string & disk_path, float base_surprisal_thresh = 1.65f);
    void clear();

    // Streaming token ingestion from Bridge -> Orbital statement segmenter
    void push_evicted_token(llama_token tok, const std::string & piece, uint64_t true_pos, float surprisal);
    void flush_pending_statement();

    // Direct statement ingestion (also used by unit tests)
    int32_t ingest_statement(
            const std::string              & text,
            const std::vector<llama_token> & tokens,
                  uint64_t                   pos_start,
                  uint64_t                   pos_end,
                  float                      mean_surprisal,
                  float                      max_surprisal);

    // Refresh synthetic per-document word-frequency summary record
    void refresh_document_summary(const llama_vocab * vocab, uint64_t frontier_pos);

    // Multi-signal Orbital selection (BM25/IDF + entity handle match + 1..4-hop update/alias links + recency)
    // Returns selected record IDs ordered chronologically, packed within max_token_budget.
    std::vector<uint32_t> select_for_query(
            const std::string & query_text,
                     uint32_t   max_token_budget,
                     uint64_t   frontier_pos);

    // Ensure record payload is resident in RAM (reads from binary paging file if paged out)
    bool page_in(uint32_t rec_id);

    size_t   size()            const { return records.size(); }
    size_t   ram_used_bytes()  const { return cur_ram_bytes; }
    uint64_t count_in_ram()    const;
    uint64_t count_on_disk()   const;
    const llama_sgf_orbital_record & get_record(uint32_t id) const { return records.at(id); }

private:
    size_t      ram_budget        = 64ull * 1024ull * 1024ull;
    size_t      cur_ram_bytes     = 0;
    std::string paging_path;
    bool        owns_temp_file    = false;
    FILE *      paging_fp         = nullptr;
    uint64_t    access_clock      = 0;

    float       surprisal_thresh  = 1.65f;
    float       ema_surprisal     = 2.20f;
    bool        ema_initialized   = false;

    std::vector<llama_sgf_orbital_record>          records;
    std::unordered_map<uint32_t, uint32_t>         doc_freq;           // term_hash -> record DF
    std::unordered_map<std::string, uint32_t>      global_word_freq;   // word -> document count for summary sketch
    std::unordered_map<std::string, uint32_t>      entity_latest_rec;  // entity/LHS key -> latest active record id
    std::unordered_map<std::string, std::vector<uint32_t>> entity_all_recs; // entity -> all mentioning records
    int32_t                                        summary_record_id = -1;

    // Pending statement accumulator
    std::string              pend_text;
    std::vector<llama_token> pend_tokens;
    std::vector<float>       pend_surprisals;
    uint64_t                 pend_pos_start = 0;
    uint64_t                 pend_pos_end   = 0;

    bool ensure_paging_file();
    void enforce_ram_budget(int32_t protected_id = -1);
    bool page_out_record(uint32_t rec_id);
};

//
// GGML Graph Input for Per-Layer SGF Gravitational Mass Bias (+beta * ln M_w)
//

class llm_graph_input_sgf_bias : public llm_graph_input_i {
public:
    llm_graph_input_sgf_bias(llama_sgf_engine * engine, int32_t il_kv, ggml_tensor * kv_rows)
        : engine(engine), il_kv(il_kv), kv_rows(kv_rows) {}
    ~llm_graph_input_sgf_bias() override = default;

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    llama_sgf_engine * engine  = nullptr;
    int32_t            il_kv   = -1;
    ggml_tensor *      kv_rows = nullptr; // optional I32 [n_kv_rows, n_slices]
    ggml_tensor *      bias    = nullptr; // F32 [n_kv, 1, 1, n_slices]
};

ggml_tensor * llama_sgf_build_attn_mask_bias(
               ggml_context * ctx0,
           llm_graph_result * res,
           llama_sgf_engine * sgf,
        const llama_hparams & hparams,
        const llama_cparams & cparams,
                ggml_tensor * kq_mask,
                ggml_tensor * kv_rows,
                    int32_t   il);

//
// Main Two-Tier SGF Runtime Engine (attached to llama_context)
//

struct llama_sgf_engine {
    explicit llama_sgf_engine(llama_context & lctx);
    ~llama_sgf_engine();

    bool init(bool no_alloc);
    bool is_active() const { return active; }

    void reset(bool clear_data);
    void on_turn_begin();

    // Memory virtualization hooks invoked by llama_memory_* C API
    void      on_memory_clear(bool data);
    bool      on_memory_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
    llama_pos on_memory_seq_pos_min(llama_seq_id seq_id) const;
    llama_pos on_memory_seq_pos_max(llama_seq_id seq_id) const;

    // Managed bounded-frame decode pipeline
    int decode_managed(llama_context * lctx, const llama_batch_ext & batch_inp);

    // Fill [n_kv * n_slices] F32 column bias for KV-owning layer il_kv (mapping through rows if non-null)
    void fill_layer_col_bias(int32_t il_kv, float * dst, int64_t n_kv, const int32_t * rows = nullptr, int64_t n_slices = 1) const;

    llama_sgf_stats get_stats() const;

private:
    struct live_tok_entry {
        llama_token tok        = LLAMA_TOKEN_NULL;
        uint64_t    true_pos   = 0;
        llama_pos   frame_pos  = 0;
        uint32_t    cell_idx   = 0;
        float       surprisal  = -1.0f;
        bool        is_anchor  = false;
    };

    llama_context       & lctx;
    const llama_model   & model;
    const llama_hparams & hparams;

    llama_kv_cache         * kv_base  = nullptr; // non-SWA global attention KV cache
    llama_kv_cache         * kv_swa   = nullptr; // optional SWA KV cache
    llama_memory_recurrent * mem_recr = nullptr; // optional recurrent / linear-attn memory

    bool active          = false;
    bool no_alloc_mode   = false;
    bool internal_mem_op = false;

    // Fixed SGF zone capacities
    uint32_t n_anchor_max   = 128;
    uint32_t n_wells_max    = 384;
    uint32_t n_recalled_max = 128;
    uint32_t n_bridge_cap   = 64;
    uint32_t n_window_cap   = 512;
    uint32_t kv_size_phys   = 1536;
    float    mass_bias_beta = 1.0f;
    bool     orbital_on     = true;

    // Per-KV-layer Tier 1 fields (keyed by KV-owning layer index il)
    std::vector<int32_t>                                   kv_layer_ids;
    std::unordered_map<int32_t, llama_sgf_layer_field>     layer_fields;

    // Sequence state (primary stream / seq 0)
    bool                       in_gravity_regime   = false;
    bool                       in_generation_phase = false;
    bool                       turn_just_started   = false;
    bool                       turn_pending        = false;
    bool                       anchor_locked       = false;
    uint32_t                   n_anchor_pinned   = 0;
    uint32_t                   n_recalled_active = 0;
    uint64_t                   true_pos_next     = 0;
    llama_pos                  frame_pos_next    = 0;
    std::deque<live_tok_entry> live_tokens;

    // Cached last logits vector for zero-cost surprisal on 1-token autoregressive steps
    std::vector<float> prev_step_logits;
    bool               has_prev_step_logits = false;

    // Tier 2 Orbital Memory + Lazy Weight-Sharing Rehydration Context
    llama_sgf_orbital_store orbital;
    llama_context *         ctx_orbital = nullptr;

    // Telemetry counters
    uint64_t stat_absorptions       = 0;
    uint64_t stat_well_merges       = 0;
    uint64_t stat_monopoly_releases = 0;
    uint64_t stat_orbital_recalls   = 0;
    uint64_t stat_rehydrated_tokens = 0;

    // Internal helpers
    bool is_sink_or_structural_token(llama_token tok, const std::string & piece) const;
    void sync_live_cells_from_kv(llama_seq_id seq_id);
    bool absorb_overflow_and_shift(llama_seq_id seq_id);
    void clear_recalled_pool();
    bool run_orbital_recall_and_rehydrate(const std::vector<llama_token> & query_tokens, llama_seq_id seq_id);
    bool ensure_orbital_context();

    void read_kv_cell_pre_rope(
            const llama_kv_cache        * kv,
                  int32_t                 il,
                  uint32_t                cell_idx,
                  float                   pos_stored,
            const llama_sgf_layer_field & lf,
                  float                 * out_k_pre,
                  float                 * out_v) const;

    void write_kv_cell_from_pre_rope(
                  llama_kv_cache        * kv,
                  int32_t                 il,
                  uint32_t                cell_idx,
                  float                   pos_target,
            const llama_sgf_layer_field & lf,
            const float                 * in_k_pre,
            const float                 * in_v) const;

    int decode_stream_span(
                  llama_context   * ctx,
            const llama_batch_ext & batch_inp,
                  size_t            idx_begin,
                  size_t            idx_end,
                  bool              capture_chunk_surprisal,
                  std::vector<std::pair<int32_t, std::vector<float>>> & saved_outputs);
};
