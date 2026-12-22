#include "llama.h"
#include "llama-ext.h"
#include "common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

struct sgf_eval_cfg {
    std::string           model_path;
    std::vector<uint32_t> lengths      = { 2048, 4096 };
    uint32_t              n_anchor     = 32;
    uint32_t              n_wells      = 128;
    uint32_t              n_recalled   = 96;
    uint32_t              n_bridge     = 64;
    uint32_t              n_window     = 256;
    float                 mass_bias    = 1.0f;
    int32_t               n_gpu_layers = 99;
    int32_t               n_threads    = 8;
    ggml_type             type_k       = GGML_TYPE_Q4_0;
    ggml_type             type_v       = GGML_TYPE_Q4_0;
    std::string           modes        = "all"; // all, window, field, sgf
};

static inline uint32_t sgf_pad_256(uint32_t x) {
    return (x + 255u) & ~255u;
}

static ggml_type parse_kv_type(const std::string & s) {
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    return GGML_TYPE_Q4_0;
}

static std::vector<uint32_t> parse_csv_u32(const std::string & s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back((uint32_t) std::stoul(item));
        }
    }
    return out;
}

static std::vector<llama_token> tokenize_str(const llama_vocab * vocab, const std::string & text, bool add_special) {
    std::vector<llama_token> toks(text.size() + 16);
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                               toks.data(), (int32_t) toks.size(), add_special, true);
    if (n < 0) {
        toks.resize((size_t) (-n));
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                           toks.data(), (int32_t) toks.size(), add_special, true);
    }
    toks.resize((size_t) std::max(0, n));
    return toks;
}

static std::string detok_tokens(const llama_vocab * vocab, const std::vector<llama_token> & toks) {
    std::string out;
    for (llama_token t : toks) {
        if (llama_vocab_is_eog(vocab, t)) {
            break;
        }
        char buf[128];
        const int32_t n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, false);
        if (n > 0) {
            out.append(buf, (size_t) std::min<int32_t>(n, (int32_t) sizeof(buf)));
        }
    }
    return out;
}

// Build filler prose of diverse realistic technical paragraphs up to target token count
static std::string make_filler_block(uint32_t idx) {
    static const char * topics[] = {
        "Distributed consensus engines rely on monotonic quorum leases to prevent split-brain writes across regional replicas. ",
        "Photonic waveguide resonators minimize group-velocity dispersion when clad in low-loss silicon nitride dielectrics. ",
        "Oceanic thermohaline circulation transports surface heat poleward before deep convective sinking in subpolar basins. ",
        "Compiler register allocators color interference graphs and spill low-frequency live ranges onto aligned stack slots. ",
        "Mycorrhizal fungal networks exchange mineral phosphorus with forest root systems for photosynthetically fixed carbon. ",
        "Turbopump cavitation margins depend on inlet net positive suction head and cryogenic propellant subcooling levels. "
    };
    return std::string(topics[idx % 6]);
}

struct eval_case {
    std::string name;
    std::string system_header;
    std::vector<std::string> turns; // size 1 = single-pass long context; size > 1 = multi-turn chat
    std::string expected_substr;
};

static std::vector<eval_case> build_cases(const llama_vocab * vocab, uint32_t target_tokens) {
    std::vector<eval_case> cases;

    // Precompute token counts of each filler block so prompt construction is O(N) instead of O(N^2)
    size_t topic_toks[6];
    for (uint32_t i = 0; i < 6; ++i) {
        topic_toks[i] = std::max<size_t>(1, tokenize_str(vocab, make_filler_block(i), false).size());
    }
    auto append_filler_tokens = [&](std::string & dst, size_t budget, uint32_t & blk) {
        size_t acc = 0;
        dst.reserve(dst.size() + budget * 6);
        while (acc < budget) {
            const uint32_t idx = blk++;
            dst += make_filler_block(idx);
            acc += topic_toks[idx % 6];
        }
    };

    auto pad_to_tokens = [&](const std::string & prefix, const std::string & needle1,
                             const std::string & needle2, const std::string & question) -> std::string {
        const size_t base_toks = tokenize_str(vocab, prefix + needle1 + needle2 + question, true).size();
        const size_t filler_budget = target_tokens > base_toks + 64 ? (target_tokens - base_toks) : 64;

        std::string seg_a, seg_b, seg_c;
        uint32_t blk = 0;
        append_filler_tokens(seg_a, filler_budget / 5, blk);
        append_filler_tokens(seg_b, (filler_budget * 2) / 5, blk);
        append_filler_tokens(seg_c, (filler_budget * 2) / 5, blk);
        return prefix + seg_a + "\n" + needle1 + "\n" + seg_b + "\n" + needle2 + "\n" + seg_c + "\n" + question;
    };

    // Task 1: Deep Passkey Retrieval (needle at ~20% depth, far outside the recent window!)
    {
        eval_case c;
        c.name = "deep_passkey";
        c.expected_substr = "739184";
        std::string doc = pad_to_tokens(
            "System Log Archive. Answer factual queries concisely with the exact number.\n",
            "IMPORTANT RECORD: vault_access_code = 739184.",
            "NOTE: backup_region_status = NOMINAL.",
            "Question: What is the exact numeric value of vault_access_code?\nAnswer: vault_access_code = ");
        c.turns.push_back(std::move(doc));
        cases.push_back(std::move(c));
    }

    // Task 2: Chained State Update & 2-Hop Alias Tracking (early value superseded mid-stream + alias hop)
    {
        eval_case c;
        c.name = "state_update_2hop";
        c.expected_substr = "948215";
        std::string doc = pad_to_tokens(
            "Configuration Ledger. Track variable updates carefully; newer assignments override older ones in chronological order.\n"
            "System Session Initialization: telemetry routing tables online and checksum verified across cluster nodes.\n"
            "INITIAL: primary_beacon_id = 112233\n",
            "UPDATE: primary_beacon_id = 948215",
            "ALIAS: active_dispatch_key = primary_beacon_id",
            "Question: After all updates, what is the exact numeric value of active_dispatch_key?\nAnswer: active_dispatch_key = ");
        c.turns.push_back(std::move(doc));
        cases.push_back(std::move(c));
    }

    // Task 3: Multi-Turn Long Session Fact Recall (Turn 1 fact buried under subsequent long turns)
    {
        eval_case c;
        c.name = "multiturn_recall";
        c.expected_substr = "582907";
        c.turns.push_back(
            "System: You are a technical engineering assistant maintaining long-horizon session state across turns. "
            "Answer factual recall questions concisely with the exact recorded identifier.\n"
            "User: Please remember my project calibration token: calib_token_omega = 582907.\n"
            "Assistant: Understood, recorded calib_token_omega = 582907.\n");

        const uint32_t per_turn = std::max<uint32_t>(256u, target_tokens / 4u);
        uint32_t blk = 10;
        for (int t = 0; t < 4; ++t) {
            std::string turn_txt = "User: Summarize engineering log batch " + std::to_string(t + 1) + ":\n";
            append_filler_tokens(turn_txt, per_turn, blk);
            turn_txt += "\nAssistant: Batch " + std::to_string(t + 1) + " logged.\n";
            c.turns.push_back(std::move(turn_txt));
        }
        c.turns.push_back("User: What was the exact numeric value of calib_token_omega from the start of our session?\nAssistant: calib_token_omega = ");
        cases.push_back(std::move(c));
    }

    return cases;
}

struct mode_result {
    std::string mode_name;
    uint32_t    target_len      = 0;
    uint32_t    actual_tokens   = 0;
    uint32_t    kv_cells_phys   = 0;
    double      kv_mib          = 0.0;
    uint32_t    passed          = 0;
    uint32_t    total           = 0;
    double      prefill_tps     = 0.0;
    uint64_t    merges          = 0;
    uint64_t    orb_records     = 0;
    uint64_t    rehydrated_toks = 0;
};

static mode_result run_mode(
        llama_model * model,
        const sgf_eval_cfg & cfg,
        const std::string & mode,
        uint32_t target_len,
        const std::vector<eval_case> & cases) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const uint32_t equal_cells = sgf_pad_256(
            cfg.n_wells + cfg.n_recalled + cfg.n_anchor + cfg.n_window + cfg.n_bridge + 128u);

    llama_context_params cp = llama_context_default_params();
    cp.n_threads         = cfg.n_threads;
    cp.n_threads_batch   = cfg.n_threads;
    cp.type_k            = cfg.type_k;
    cp.type_v            = cfg.type_v;
    cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    if (mode == "equal_mem_window") {
        cp.n_ctx         = equal_cells;
        cp.n_batch       = equal_cells;
        cp.n_ubatch      = std::min<uint32_t>(256u, equal_cells);
        cp.sgf_enabled   = false;
    } else {
        cp.n_ctx               = std::max<uint32_t>(target_len * 2u, 32768u);
        cp.n_batch             = 2048;
        cp.n_ubatch            = 256;
        cp.sgf_enabled         = true;
        cp.sgf_orbital_enabled = (mode == "sgf_full");
        cp.sgf_n_anchor        = cfg.n_anchor;
        cp.sgf_n_wells         = cfg.n_wells;
        cp.sgf_n_recalled      = cfg.n_recalled;
        cp.sgf_n_bridge        = cfg.n_bridge;
        cp.sgf_n_window        = cfg.n_window;
        cp.sgf_mass_bias       = cfg.mass_bias;
    }

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create llama_context for mode=%s\n", mode.c_str());
        std::exit(1);
    }

    mode_result res;
    res.mode_name = mode;
    res.target_len = target_len;
    res.total = (uint32_t) cases.size();

    double total_prefill_sec = 0.0;
    uint64_t total_prefill_toks = 0;

    for (const auto & tc : cases) {
        if (cp.sgf_enabled) {
            llama_sgf_reset(ctx);
        } else {
            llama_memory_clear(llama_get_memory(ctx), true);
        }

        llama_pos cur_pos = 0;
        const auto t0 = std::chrono::steady_clock::now();

        if (!cp.sgf_enabled) {
            // Equal-memory anchor + recent sliding truncation baseline
            std::string full_prompt;
            for (const auto & t : tc.turns) {
                full_prompt += t;
            }
            auto all_toks = tokenize_str(vocab, full_prompt, true);
            res.actual_tokens = std::max<uint32_t>(res.actual_tokens, (uint32_t) all_toks.size());

            const uint32_t keep_budget = equal_cells - 32u;
            std::vector<llama_token> kept;
            if (all_toks.size() <= keep_budget) {
                kept = std::move(all_toks);
            } else {
                const uint32_t anc = std::min<uint32_t>(cfg.n_anchor, keep_budget / 4u);
                const uint32_t win = keep_budget - anc;
                kept.insert(kept.end(), all_toks.begin(), all_toks.begin() + anc);
                kept.insert(kept.end(), all_toks.end() - win, all_toks.end());
            }

            for (size_t off = 0; off < kept.size(); off += 256) {
                const size_t n_chunk = std::min<size_t>(256, kept.size() - off);
                llama_batch b = llama_batch_init((int32_t) n_chunk, 0, 1);
                b.n_tokens = (int32_t) n_chunk;
                for (size_t i = 0; i < n_chunk; ++i) {
                    b.token[i]     = kept[off + i];
                    b.pos[i]       = cur_pos++;
                    b.n_seq_id[i]  = 1;
                    b.seq_id[i][0] = 0;
                    b.logits[i]    = (off + i + 1 == kept.size()) ? 1 : 0;
                }
                if (llama_decode(ctx, b) != 0) {
                    std::fprintf(stderr, "Baseline decode failed\n");
                    llama_batch_free(b);
                    break;
                }
                llama_batch_free(b);
            }
            total_prefill_toks += kept.size();
        } else {
            // SGF mode: feed ALL tokens at true monotonic positions 0 .. L-1 without truncation!
            uint32_t case_toks = 0;
            for (size_t ti = 0; ti < tc.turns.size(); ++ti) {
                if (ti > 0) {
                    llama_sgf_on_turn_begin(ctx);
                }
                auto toks = tokenize_str(vocab, tc.turns[ti], ti == 0);
                case_toks += (uint32_t) toks.size();

                // Submit up to n_batch = 2048 per call; SGF streams & compresses internally
                for (size_t off = 0; off < toks.size(); off += 2048) {
                    const size_t n_chunk = std::min<size_t>(2048, toks.size() - off);
                    llama_batch b = llama_batch_init((int32_t) n_chunk, 0, 1);
                    b.n_tokens = (int32_t) n_chunk;
                    for (size_t i = 0; i < n_chunk; ++i) {
                        b.token[i]     = toks[off + i];
                        b.pos[i]       = cur_pos++;
                        b.n_seq_id[i]  = 1;
                        b.seq_id[i][0] = 0;
                        b.logits[i]    = (off + i + 1 == toks.size()) ? 1 : 0;
                    }
                    const int rc = llama_decode(ctx, b);
                    llama_batch_free(b);
                    if (rc != 0) {
                        std::fprintf(stderr, "SGF decode failed with rc=%d\n", rc);
                        break;
                    }
                }
            }
            res.actual_tokens = std::max(res.actual_tokens, case_toks);
            total_prefill_toks += case_toks;
        }

        const auto t1 = std::chrono::steady_clock::now();
        total_prefill_sec += std::chrono::duration<double>(t1 - t0).count();

        // Greedy decode up to 20 tokens
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        std::vector<llama_token> gen_toks;
        for (int step = 0; step < 20; ++step) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            if (!logits) {
                break;
            }
            llama_token best_t = 0;
            float best_l = logits[0];
            for (int32_t v = 1; v < n_vocab; ++v) {
                if (logits[v] > best_l) {
                    best_l = logits[v];
                    best_t = v;
                }
            }
            if (llama_vocab_is_eog(vocab, best_t)) {
                break;
            }
            gen_toks.push_back(best_t);

            llama_batch b = llama_batch_init(1, 0, 1);
            b.n_tokens     = 1;
            b.token[0]     = best_t;
            b.pos[0]       = cur_pos++;
            b.n_seq_id[0]  = 1;
            b.seq_id[0][0] = 0;
            b.logits[0]    = 1;
            if (llama_decode(ctx, b) != 0) {
                llama_batch_free(b);
                break;
            }
            llama_batch_free(b);
        }

        const std::string out_txt = detok_tokens(vocab, gen_toks);
        const bool ok = (out_txt.find(tc.expected_substr) != std::string::npos);
        if (ok) {
            res.passed++;
        }

        if (cp.sgf_enabled) {
            const auto st       = llama_sgf_get_stats(ctx);
            res.kv_cells_phys   = st.kv_cells_phys;
            res.kv_mib          = st.kv_resident_mib;
            res.merges         += st.total_well_merges;
            res.orb_records     = std::max<uint64_t>(res.orb_records, st.orbital_records_total);
            res.rehydrated_toks+= st.orbital_rehydrated_toks;
        } else {
            res.kv_cells_phys = equal_cells;
            double mib = 0.0;
            for (const auto & kv : llama_get_memory_breakdown(ctx)) {
                mib += (double) kv.second.context / (1024.0 * 1024.0);
            }
            res.kv_mib = mib;
        }

        std::string clean_out = out_txt;
        for (char & ch : clean_out) {
            if (ch == '\n' || ch == '\r') ch = ' ';
        }
        if (clean_out.size() > 48) clean_out.resize(48);
        std::printf("  [%s | L~%u | %-18s] %s | expected='%s' | got='%s'\n",
                mode.c_str(), res.actual_tokens, tc.name.c_str(),
                ok ? "PASS" : "MISS", tc.expected_substr.c_str(), clean_out.c_str());
        std::fflush(stdout);
    }

    res.prefill_tps = total_prefill_sec > 1e-6 ? ((double) total_prefill_toks / total_prefill_sec) : 0.0;
    llama_free(ctx);
    return res;
}

int main(int argc, char ** argv) {
    sgf_eval_cfg cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc)        cfg.model_path   = argv[++i];
        else if (a == "--lengths" && i + 1 < argc)                cfg.lengths      = parse_csv_u32(argv[++i]);
        else if (a == "--anchor" && i + 1 < argc)                 cfg.n_anchor     = (uint32_t) std::stoul(argv[++i]);
        else if (a == "--wells" && i + 1 < argc)                  cfg.n_wells      = (uint32_t) std::stoul(argv[++i]);
        else if (a == "--recalled" && i + 1 < argc)               cfg.n_recalled   = (uint32_t) std::stoul(argv[++i]);
        else if (a == "--bridge" && i + 1 < argc)                 cfg.n_bridge     = (uint32_t) std::stoul(argv[++i]);
        else if (a == "--window" && i + 1 < argc)                 cfg.n_window     = (uint32_t) std::stoul(argv[++i]);
        else if (a == "--mass-bias" && i + 1 < argc)              cfg.mass_bias    = std::stof(argv[++i]);
        else if ((a == "-ngl" || a == "--n-gpu-layers") && i + 1 < argc) cfg.n_gpu_layers = std::stoi(argv[++i]);
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) cfg.n_threads    = std::stoi(argv[++i]);
        else if (a == "-ctk" && i + 1 < argc)                     cfg.type_k       = parse_kv_type(argv[++i]);
        else if (a == "-ctv" && i + 1 < argc)                     cfg.type_v       = parse_kv_type(argv[++i]);
        else if (a == "--modes" && i + 1 < argc)                  cfg.modes        = argv[++i];
    }

    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m <model.gguf> [--lengths 2048,4096] [--wells 128] [--window 256] [-ctk q4_0] [-ctv q4_0]\n", argv[0]);
        return 1;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = cfg.n_gpu_layers;
    llama_model * model = llama_model_load_from_file(cfg.model_path.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", cfg.model_path.c_str());
        return 1;
    }

    std::vector<std::string> run_modes;
    if (cfg.modes == "all") {
        run_modes = { "equal_mem_window", "sgf_field_only", "sgf_full" };
    } else if (cfg.modes == "sgf") {
        run_modes = { "sgf_full" };
    } else {
        run_modes = { cfg.modes };
    }

    std::vector<mode_result> summary;
    for (uint32_t L : cfg.lengths) {
        const auto cases = build_cases(llama_model_get_vocab(model), L);
        for (const auto & m : run_modes) {
            summary.push_back(run_mode(model, cfg, m, L, cases));
        }
    }

    std::printf("\n=== Semantic Gravity Fields (SGF) Evaluation Summary ===\n");
    std::printf("| Mode               | Tokens | Phys KV Cells | Compression | KV Mem (MiB) | Accuracy | Prefill (tok/s) | Merges | Orbital Recs | Rehydrated |\n");
    std::printf("| :---               |  ---:  |          ---: |        ---: |         ---: |     ---: |            ---: |   ---: |         ---: |       ---: |\n");
    for (const auto & r : summary) {
        const double comp = r.kv_cells_phys > 0 ? ((double) r.actual_tokens / (double) r.kv_cells_phys) : 1.0;
        const double acc  = r.total > 0 ? (100.0 * (double) r.passed / (double) r.total) : 0.0;
        std::printf("| %-18s | %6u | %13u | %10.2fx | %12.2f | %6.1f%% (%u/%u) | %15.1f | %6llu | %12llu | %10llu |\n",
                r.mode_name.c_str(), r.actual_tokens, r.kv_cells_phys, comp, r.kv_mib,
                acc, r.passed, r.total, r.prefill_tps,
                (unsigned long long) r.merges,
                (unsigned long long) r.orb_records,
                (unsigned long long) r.rehydrated_toks);
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
