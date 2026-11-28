#include "models.h"
#include "llama-kv-cache.h"
#include "llama-lsa.h"

#include <sstream>
#include <fstream>
#include <iostream>
#include <vector>
#include <array>
#include <unordered_map>
#include <cmath>
#include <algorithm>
#include <mutex>
#include <nlohmann/json.hpp>

struct granite_loop_rule {
    int count = 0;
    float alpha = 0.15f;

    bool operator==(const granite_loop_rule & other) const {
        return count == other.count && alpha == other.alpha;
    }
};

using granite_loop_recipe_t = std::map<int, granite_loop_rule>;

struct granite_adaptive_layer_spec {
    int layer;
    int count;
    float alpha;
};

struct granite_adaptive_compute_config {
    std::unordered_map<std::string, std::vector<granite_adaptive_layer_spec>> profiles;

    static const granite_adaptive_compute_config & get_instance() {
        static granite_adaptive_compute_config cfg;
        static bool initialized = false;
        if (!initialized) {
            initialized = true;
            cfg.load();
        }
        return cfg;
    }

    void load() {
        const char * path = getenv("LLAMA_ADAPTIVE_CONFIG");
        std::string config_path = path && *path ? path : "config/adaptive_compute_granite_8b.json";

        std::ifstream file(config_path);
        if (!file.is_open()) {
            // Built-in defaults: loop middle representation layers
            profiles["code"]  = {{16, 2, 0.10f}, {32, 1, 0.15f}};
            profiles["math"]  = {{20, 2, 0.12f}};
            profiles["ru"]    = {{4, 2, 0.10f}};
            profiles["prose"] = {{12, 1, 0.12f}};
            return;
        }

        try {
            nlohmann::json j;
            file >> j;
            if (j.contains("profiles") && j["profiles"].is_object()) {
                for (auto & [name, arr] : j["profiles"].items()) {
                    if (arr.is_array()) {
                        std::vector<granite_adaptive_layer_spec> specs;
                        for (auto & item : arr) {
                            int l   = item.value("layer", -1);
                            int c   = item.value("count", 1);
                            float a = item.value("alpha", 0.15f);
                            if (l >= 0) {
                                specs.push_back({l, c, a});
                            }
                        }
                        profiles[name] = specs;
                    }
                }
            }
            if (getenv("LLAMA_LOOP_DEBUG")) {
                fprintf(stderr, "%s: loaded granite adaptive compute config from '%s' (%zu profiles)\n",
                        __func__, config_path.c_str(), profiles.size());
            }
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: failed to parse config from '%s': %s (using defaults)\n",
                           __func__, config_path.c_str(), e.what());
            profiles["code"]  = {{16, 2, 0.10f}, {32, 1, 0.15f}};
            profiles["math"]  = {{20, 2, 0.12f}};
            profiles["ru"]    = {{4, 2, 0.10f}};
            profiles["prose"] = {{12, 1, 0.12f}};
        }
    }

    void apply_profile(granite_loop_recipe_t & recipe, const std::string & name) const {
        auto it = profiles.find(name);
        if (it != profiles.end()) {
            for (const auto & spec : it->second) {
                recipe[spec.layer] = {spec.count, spec.alpha};
            }
        }
    }
};

struct granite_recurrent_lora_adapter {
    int rank = 4;
    int d_model = 4096;
    std::unordered_map<int, std::pair<std::vector<float>, std::vector<float>>> layers;
    bool loaded = false;

    static const granite_recurrent_lora_adapter & get_instance() {
        static granite_recurrent_lora_adapter ad;
        static bool init = false;
        if (!init) {
            init = true;
            ad.load();
        }
        return ad;
    }

    void load() {
        const char * path = getenv("LLAMA_RECURRENT_LORA");
        std::string config_path = path && *path ? path : "config/recurrent_lora_granite_8b.bin";
        std::ifstream file(config_path, std::ios::binary);
        if (!file.is_open()) {
            return;
        }
        char magic[4];
        file.read(magic, 4);
        if (strncmp(magic, "RLOR", 4) != 0) {
            return;
        }
        uint32_t version = 0, n_layers = 0, r = 0, d = 0;
        file.read(reinterpret_cast<char*>(&version), 4);
        file.read(reinterpret_cast<char*>(&n_layers), 4);
        file.read(reinterpret_cast<char*>(&r), 4);
        file.read(reinterpret_cast<char*>(&d), 4);
        rank = r;
        d_model = d;

        for (uint32_t i = 0; i < n_layers; ++i) {
            uint32_t layer_idx = 0;
            file.read(reinterpret_cast<char*>(&layer_idx), 4);
            std::vector<float> A(r * d);
            std::vector<float> B(d * r);
            file.read(reinterpret_cast<char*>(A.data()), A.size() * sizeof(float));
            file.read(reinterpret_cast<char*>(B.data()), B.size() * sizeof(float));
            layers[layer_idx] = {std::move(A), std::move(B)};
        }
        loaded = true;
        if (getenv("LLAMA_LOOP_DEBUG")) {
            fprintf(stderr, "%s: loaded granite recurrent micro-LoRA from '%s' (%zu layers, rank=%d, d=%d)\n",
                    __func__, config_path.c_str(), layers.size(), rank, d_model);
        }
    }
};

class granite_recurrent_lora_input : public llm_graph_input_i {
public:
    ggml_tensor * t_A = nullptr;
    ggml_tensor * t_B = nullptr;
    const std::vector<float> * p_A = nullptr;
    const std::vector<float> * p_B = nullptr;

    granite_recurrent_lora_input(ggml_tensor * a, ggml_tensor * b, const std::vector<float> * pa, const std::vector<float> * pb)
        : t_A(a), t_B(b), p_A(pa), p_B(pb) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        if (t_A && p_A) {
            ggml_backend_tensor_set(t_A, p_A->data(), 0, p_A->size() * sizeof(float));
        }
        if (t_B && p_B) {
            ggml_backend_tensor_set(t_B, p_B->data(), 0, p_B->size() * sizeof(float));
        }
    }
};

struct granite_latent_token_router {
    std::unordered_map<llama_token, std::array<float, 4>> active_tokens;
    std::array<float, 4> intercept = {0.0f, 0.0f, 0.0f, 0.0f};
    bool loaded = false;

    static const granite_latent_token_router & get_instance() {
        static granite_latent_token_router r;
        static bool init = false;
        if (!init) {
            init = true;
            r.load();
        }
        return r;
    }

    void load() {
        const char * path = getenv("LLAMA_LATENT_ROUTER");
        std::string config_path = path && *path ? path : "config/latent_router_granite_8b.json";

        std::ifstream file(config_path);
        if (!file.is_open()) {
            return;
        }

        try {
            nlohmann::json j;
            file >> j;
            if (j.contains("intercept") && j["intercept"].is_array()) {
                for (size_t k = 0; k < 4 && k < j["intercept"].size(); ++k) {
                    intercept[k] = j["intercept"][k].get<float>();
                }
            }
            if (j.contains("active_tokens") && j["active_tokens"].is_object()) {
                for (auto & [tok_str, arr] : j["active_tokens"].items()) {
                    if (arr.is_array() && arr.size() >= 4) {
                        llama_token tok = std::stoi(tok_str);
                        std::array<float, 4> w = {
                            arr[0].get<float>(),
                            arr[1].get<float>(),
                            arr[2].get<float>(),
                            arr[3].get<float>()
                        };
                        active_tokens[tok] = w;
                    }
                }
            }
            loaded = true;
            if (getenv("LLAMA_LOOP_DEBUG")) {
                fprintf(stderr, "%s: loaded granite latent token router from '%s' (%zu active tokens)\n",
                        __func__, config_path.c_str(), active_tokens.size());
            }
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: failed to parse latent router from '%s': %s\n",
                           __func__, config_path.c_str(), e.what());
        }
    }

    std::array<float, 4> predict(const llama_token * tokens, int n_tokens) const {
        if (!loaded || !tokens || n_tokens <= 0) {
            return {0.0f, 0.0f, 0.0f, 0.0f};
        }

        std::array<float, 4> acc = {0.0f, 0.0f, 0.0f, 0.0f};
        const int scan_limit = std::min(n_tokens, 256);

        for (int i = 0; i < scan_limit; ++i) {
            auto it = active_tokens.find(tokens[i]);
            if (it != active_tokens.end()) {
                for (int k = 0; k < 4; ++k) {
                    acc[k] += it->second[k];
                }
            }
        }

        std::array<float, 4> logits = intercept;
        const float inv_T = 8.0f / (float) scan_limit;
        for (int k = 0; k < 4; ++k) {
            logits[k] += acc[k] * inv_T;
        }

        float max_l = *std::max_element(logits.begin(), logits.end());
        float sum_e = 0.0f;
        std::array<float, 4> probs;
        for (int k = 0; k < 4; ++k) {
            probs[k] = std::exp(logits[k] - max_l);
            sum_e += probs[k];
        }
        for (int k = 0; k < 4; ++k) {
            probs[k] /= sum_e;
        }

        return probs;
    }
};

static granite_loop_recipe_t classify_granite_loop_recipe(const llama_model & model, const llama_ubatch & ubatch) {
    GGML_UNUSED(model);
    granite_loop_recipe_t recipe;
    const auto & cfg    = granite_adaptive_compute_config::get_instance();
    const auto & router = granite_latent_token_router::get_instance();

    if (!ubatch.token || ubatch.n_tokens == 0) {
        return recipe;
    }

    const auto probs = router.predict(ubatch.token, ubatch.n_tokens);
    const float p_code  = probs[0];
    const float p_math  = probs[1];
    const float p_ru    = probs[2];
    const float p_prose = probs[3];

    const bool is_casual = ubatch.n_tokens < 12 && p_code < 0.70f && p_math < 0.70f;

    if (!is_casual) {
        if (p_code >= 0.35f) {
            cfg.apply_profile(recipe, "code");
        } else if (p_ru >= 0.40f) {
            cfg.apply_profile(recipe, "ru");
        } else if (p_math >= 0.70f) {
            cfg.apply_profile(recipe, "math");
        } else {
            cfg.apply_profile(recipe, "prose");
        }
    }

    if (getenv("LLAMA_LOOP_DEBUG")) {
        std::string r;
        for (const auto & [l, v] : recipe) {
            r += std::to_string(l) + ":" + std::to_string(v.count) + ":" + std::to_string(v.alpha) + " ";
        }
        fprintf(stderr, "%s: probs=[code:%.2f math:%.2f ru:%.2f prose:%.2f] n_tokens=%d -> [%s]\n",
                __func__, p_code, p_math, p_ru, p_prose, (int) ubatch.n_tokens, r.c_str());
    }

    return recipe;
}

static granite_loop_recipe_t granite_loop_recipe(const llama_model & model, const llama_ubatch & ubatch) {
    const char * env = getenv("LLAMA_LOOP_LAYERS");
    if (env && *env && strcmp(env, "auto") != 0 && strcmp(env, "AUTO") != 0) {
        granite_loop_recipe_t manual;
        if (strcmp(env, "off") == 0) {
            return manual;
        }
        std::stringstream ss(env);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            int layer = 0, count = 0;
            float alpha = 0.15f;
            int matched = sscanf(item.c_str(), "%d:%d:%f", &layer, &count, &alpha);
            if (matched >= 2) {
                manual[layer] = {count, alpha};
            }
        }
        return manual;
    }

    if (!ubatch.token || ubatch.n_tokens == 0) {
        return {};
    }

    static std::mutex mtx;
    static std::unordered_map<llama_seq_id, granite_loop_recipe_t> sticky;

    const llama_seq_id seq = ubatch.n_seqs_unq > 0 ? ubatch.seq_id_unq[0] : 0;

    bool seq_start = false;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] == 0) {
            seq_start = true;
            break;
        }
    }

    std::lock_guard<std::mutex> lock(mtx);
    auto it = sticky.find(seq);
    if (seq_start || it == sticky.end()) {
        granite_loop_recipe_t recipe = classify_granite_loop_recipe(model, ubatch);
        sticky[seq] = recipe;
        return recipe;
    }
    return it->second;
}

class granite_loop_recipe_input : public llm_graph_input_i {
public:
    granite_loop_recipe_input(const llama_model & model, granite_loop_recipe_t recipe)
        : model(model), recipe(std::move(recipe)) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        return granite_loop_recipe(model, params.ubatch) == recipe;
    }

    const llama_model & model;
    const granite_loop_recipe_t recipe;
};

void llama_model_granite::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);
    ml.get_key(LLM_KV_RESIDUAL_SCALE,              hparams.f_residual_scale, false);
    ml.get_key(LLM_KV_EMBEDDING_SCALE,             hparams.f_embedding_scale, false);
    ml.get_key(LLM_KV_ATTENTION_SCALE,             hparams.f_attention_scale, false);

    // Granite4 Vision uses array deepstack_mapping
    ml.get_arr(LLM_KV_DEEPSTACK_MAPPING, hparams.deepstack_mapping_arr, false);

    // Count the unique deepstack input indices
    std::unordered_set<uint32_t> unique_deepstack_idxs;
    for (const auto val : hparams.deepstack_mapping_arr) {
        if (val >= 0) {
            unique_deepstack_idxs.insert(val);
        }
    }
    hparams.n_deepstack_layers = unique_deepstack_idxs.size();

    // Ensure all values are valid (avoid overflow attacks)
    for (const auto val : unique_deepstack_idxs) {
        if (val > hparams.n_deepstack_layers) {
            std::stringstream ss;
            ss << "Invalid deepstack index: " << val << " > " << hparams.n_deepstack_layers;
            throw std::runtime_error(ss.str());
        }
    }

    // Granite uses rope_finetuned as a switch for rope, so default to true
    bool rope_finetuned = true;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned; // needed for round trip save
    std::fill(hparams.rope_pattern.begin(), hparams.rope_pattern.end(), rope_finetuned);

    switch (hparams.n_layer()) {
        case 32: type = LLM_TYPE_3B; break;
        case 40: {
            switch (hparams.n_embd) {
                case 2048: type = LLM_TYPE_2B; break;
                case 2560: type = LLM_TYPE_3B; break;
                case 4096: type = LLM_TYPE_8B; break;
                default: type = LLM_TYPE_UNKNOWN;
            }
            break;
        }
        case 64: type = LLM_TYPE_30B; break;
        // Add additional layer/vocab/etc checks here for other model sizes
        default: type = LLM_TYPE_UNKNOWN;
    }

    // For Granite MoE Shared
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, /* required */ false);
}

void llama_model_granite::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // optional bias tensors
        layer.wo_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias", i), {n_embd}, TENSOR_NOT_REQUIRED);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        if (hparams.rope_scaling_type_train == LLAMA_ROPE_SCALING_TYPE_LONGROPE) {
            layer.rope_long  = create_tensor(tn(LLM_TENSOR_ROPE_FACTORS_LONG,  "weight", i), {n_rot/2}, TENSOR_NOT_REQUIRED | (i != 0 ? TENSOR_DUPLICATED : 0));
            layer.rope_short = create_tensor(tn(LLM_TENSOR_ROPE_FACTORS_SHORT, "weight", i), {n_rot/2}, TENSOR_NOT_REQUIRED | (i != 0 ? TENSOR_DUPLICATED : 0));
        }
        else {
            layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), {n_rot/2}, TENSOR_NOT_REQUIRED | (i != 0 ? TENSOR_DUPLICATED : 0));
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);

            // optional MLP bias
            layer.ffn_gate_b = create_tensor(tn(LLM_TENSOR_FFN_GATE, "bias", i), {n_ff}, TENSOR_NOT_REQUIRED);
            layer.ffn_down_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias", i), {n_embd}, TENSOR_NOT_REQUIRED);
            layer.ffn_up_b   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "bias", i), {n_ff}, TENSOR_NOT_REQUIRED);
        } else {
            layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff, n_expert}, TENSOR_NOT_REQUIRED);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {  n_ff, n_embd, n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff, n_expert}, 0);

            // For Granite MoE Shared
            if (hparams.n_ff_shexp > 0) {
                layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, hparams.n_ff_shexp}, 0);
                layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, hparams.n_ff_shexp}, 0);
                layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {hparams.n_ff_shexp, n_embd}, 0);
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_granite::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_granite::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {

    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - built only if rope enabled
    ggml_tensor * inp_pos = nullptr;
    if (hparams.has_rope(0)) {
        inp_pos = build_inp_pos();
    }
    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const bool is_draft = params.cparams.ctx_type == LLAMA_CONTEXT_TYPE_DRAFT;

    granite_loop_recipe_t recipe;
    if (!is_draft) {
        recipe = granite_loop_recipe(model, ubatch);
    }
    res->add_input(std::make_unique<granite_loop_recipe_input>(model, recipe));
    for (const auto & [l, r] : recipe) {
        loop_recipe[l] = {r.count, r.alpha};
    }

    int max_layer = n_layer;
    if (is_draft) {
        const char * env_draft_exit = getenv("LLAMA_DRAFT_EARLY_EXIT");
        if (env_draft_exit && *env_draft_exit) {
            int el = atoi(env_draft_exit);
            if (el > 0 && el <= n_layer) {
                max_layer = el;
            }
        }
    } else {
        const char * env_exit = getenv("LLAMA_EARLY_EXIT");
        if (env_exit && *env_exit) {
            int el = atoi(env_exit);
            if (el > 0 && el <= n_layer) {
                max_layer = el;
            }
        }
    }

    for (int il = 0; il < max_layer; ++il) {

        // Granite Vision 4.1 deepstack: inject the projector stream that
        // targets decoder layer `il` before the decoder runs.
        // NOTE: skip the first deepstack layer since that's inpL
        const auto & deepstack_emb_idx = hparams.deepstack_mapping_arr[il];
        if (il > 0 && deepstack_emb_idx >= 0) {
            ggml_tensor * ds = ggml_view_2d(ctx0,
                res->t_inp_embd, n_embd, n_tokens,
                res->t_inp_embd->nb[1],
                deepstack_emb_idx * n_embd * sizeof(float));
            inpL = ggml_add(ctx0, inpL, ds);
            cb(inpL, "deepstack_in", il);
        }

        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        cur = build_attention_layer(
            cur, inp_pos, inp_attn,
            n_embd_head, il);

        if (il == max_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        // ffn
        cur = build_layer_ffn(cur, inpSA, il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    // For Granite architectures - scale logits
    cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_logit_scale);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

ggml_tensor * llama_model_granite::graph::build_attention_layer(
          ggml_tensor             * cur,
          ggml_tensor             * inp_pos,
          llm_graph_input_attn_kv * inp_attn,
    const int64_t                 n_embd_head,
    const int                     il) {

    auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head, hparams.n_head(il), hparams.n_head_kv(il), il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f/sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    const bool has_lsa = cparams.lsa_cache &&
                         cparams.lsa_cache->enabled &&
                         cparams.lsa_cache->weights.find(il) != cparams.lsa_cache->weights.end();

    const int32_t cur_pos = (ubatch.pos && ubatch.n_tokens > 0) ? ubatch.pos[0] : 0;

    const int32_t lsa_min_pos = has_lsa
        ? (getenv("LLAMA_LSA_FORCE_SPARSE")
            ? (int32_t) cparams.lsa_cache->hparams.n_window
            : (int32_t) (cparams.lsa_cache->hparams.n_sink + cparams.lsa_cache->hparams.top_k + cparams.lsa_cache->hparams.n_window))
        : 0;
    const bool use_lsa = has_lsa &&
                         ubatch.pos != nullptr &&
                         n_tokens == 1 &&
                         cur_pos >= lsa_min_pos;

    if (has_lsa) {
        ggml_tensor * q_tail = cparams.lsa_cache->build_q_tail_capture(
            ctx0, gf, il, Qcur, (uint32_t) hparams.n_head(il), (uint32_t) hparams.n_head_kv(il), (uint32_t) n_embd_head);
        if (q_tail) {
            res->t_lsa_q_tails.emplace_back(il, q_tail);
        }
    }

    if (use_lsa) {
        const auto * mctx_cur = inp_attn->mctx;
        ggml_tensor * k_rot = inp_attn->self_k_rot[il];
        ggml_tensor * v_rot = inp_attn->self_v_rot[il];
        const uint32_t k_rot_dim = k_rot ? (uint32_t) k_rot->ne[0] : 0;

        if (k_rot) {
            Qcur = llama_mul_mat_hadamard(ctx0, Qcur, k_rot);
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
        }
        if (v_rot) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
        }

        ggml_build_forward_expand(gf, Qcur);
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        const auto & k_idxs = inp_attn->get_k_idxs();
        const auto & v_idxs = inp_attn->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, v_idxs, il));

        ggml_tensor * k = mctx_cur->get_k(ctx0, il);
        ggml_tensor * v = mctx_cur->get_v(ctx0, il);

        const uint32_t max_sparse = cparams.lsa_cache->hparams.n_sink +
                                    cparams.lsa_cache->hparams.top_k +
                                    cparams.lsa_cache->hparams.n_window;
        const uint32_t n_sparse = std::min((uint32_t) (cur_pos + 1), max_sparse);
        const uint32_t n_sparse_padded = GGML_PAD(max_sparse, 128);

        ggml_tensor * selected_indices = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_sparse_padded);
        ggml_set_input(selected_indices);
        cb(selected_indices, "lsa_selected_indices", il);

        auto lsa_inp = std::make_unique<llm_graph_input_lsa>(
            cparams.lsa_cache, il, selected_indices, n_sparse, n_sparse_padded,
            k, (uint32_t) hparams.n_head_kv(il), (uint32_t) n_embd_head, k_rot_dim);
        res->add_input(std::move(lsa_inp));

        const bool v_trans = v->nb[1] > v->nb[2];

        ggml_tensor * q = ggml_view_4d(ctx0, Qcur, Qcur->ne[0], Qcur->ne[1], Qcur->ne[2]/k->ne[3], k->ne[3],
                                       Qcur->nb[1], Qcur->nb[2], Qcur->nb[2]*(Qcur->ne[2]/k->ne[3]), 0);
        q = ggml_permute(ctx0, q, 0, 2, 1, 3);
        k = ggml_permute(ctx0, k, 0, 2, 1, 3);
        v = ggml_permute(ctx0, v, 0, 2, 1, 3);
        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        cur = ggml_flash_attn_ext(ctx0, q, k, v, nullptr, kq_scale,
                                  hparams.f_max_alibi_bias,
                                  hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        ggml_flash_attn_ext_set_sparse_idx(cur, selected_indices);
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN, cur, il});
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        if (v_rot) {
            cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
        }
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
        ggml_build_forward_expand(gf, cur);
        cb(cur, "lsa_attn_out", il);

        cur = build_lora_mm(model.layers[il].wo, cur);
        if (model.layers[il].wo_b) {
            cur = ggml_add(ctx0, cur, model.layers[il].wo_b);
        }
    } else {
        if (has_lsa) {
            const auto * mctx_cur = inp_attn->mctx;
            ggml_tensor * k = mctx_cur ? mctx_cur->get_k(ctx0, il) : nullptr;
            ggml_tensor * k_rot = inp_attn->self_k_rot[il];
            const uint32_t k_rot_dim = k_rot ? (uint32_t) k_rot->ne[0] : 0;
            auto lsa_inp = std::make_unique<llm_graph_input_lsa>(
                cparams.lsa_cache, il, nullptr, 0, 0,
                k, (uint32_t) hparams.n_head_kv(il), (uint32_t) n_embd_head, k_rot_dim);
            res->add_input(std::move(lsa_inp));
        }
        cur = build_attn(inp_attn,
                model.layers[il].wo, model.layers[il].wo_b,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_out", il);
    return cur;
}

ggml_tensor * llama_model_granite::graph::build_layer_ffn(
          ggml_tensor       * cur,
          ggml_tensor       * inpSA,
    const int                 il) {

    // For Granite architectures - scale residual
    if (hparams.f_residual_scale) {
        cur = ggml_scale(ctx0, cur, hparams.f_residual_scale);
    }
    ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
    cb(ffn_inp, "ffn_inp", il);

    // feed-forward network (non-MoE)
    if (model.layers[il].ffn_gate_inp == nullptr) {

        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
                cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                model.layers[il].ffn_up,   model.layers[il].ffn_up_b,
                model.layers[il].ffn_gate, model.layers[il].ffn_gate_b,
                model.layers[il].ffn_down, model.layers[il].ffn_down_b,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
                cb(cur, "ffn_out", il);

    } else {
        // MoE branch
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
                cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                nullptr,
                n_expert, n_expert_used,
                LLM_FFN_SILU, true,
                hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                il);
        cb(moe_out, "ffn_moe_out", il);

        // For Granite MoE Shared
        if (hparams.n_ff_shexp > 0) {
            ggml_tensor * ffn_shexp = build_ffn(cur,
                model.layers[il].ffn_up_shexp,   NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(ffn_shexp, "ffn_shexp", il);

            cur = ggml_add(ctx0, moe_out, ffn_shexp);
            cb(cur, "ffn_out", il);
        } else {
            cur = moe_out;
        }
    }

    // For Granite architectures - scale residual
    if (hparams.f_residual_scale) {
        cur = ggml_scale(ctx0, cur, hparams.f_residual_scale);
    }
    cur = ggml_add(ctx0, cur, ffn_inp);
    cb(cur, "ffn_out", il);

    auto it = loop_recipe.find(il);
    if (it != loop_recipe.end() && it->second.first > 0) {
        const int loop_count = it->second.first;
        const float alpha    = it->second.second;
        for (int r = 0; r < loop_count; ++r) {
            ggml_tensor * r_norm = build_norm(cur, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
            ggml_tensor * r_ffn  = nullptr;
            if (model.layers[il].ffn_gate_inp == nullptr) {
                r_ffn = build_ffn(r_norm,
                        model.layers[il].ffn_up,   model.layers[il].ffn_up_b,
                        model.layers[il].ffn_gate, model.layers[il].ffn_gate_b,
                        model.layers[il].ffn_down, model.layers[il].ffn_down_b,
                        NULL,
                        LLM_FFN_SILU, LLM_FFN_PAR, il);
            } else {
                r_ffn = build_moe_ffn(r_norm,
                        model.layers[il].ffn_gate_inp,
                        model.layers[il].ffn_up_exps,
                        model.layers[il].ffn_gate_exps,
                        model.layers[il].ffn_down_exps,
                        nullptr,
                        n_expert, n_expert_used,
                        LLM_FFN_SILU, true,
                        hparams.expert_weights_scale,
                        LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                        il);
            }
            if (hparams.f_residual_scale) {
                r_ffn = ggml_scale(ctx0, r_ffn, hparams.f_residual_scale);
            }
            if (alpha != 1.0f) {
                r_ffn = ggml_scale(ctx0, r_ffn, alpha);
            }
            cur = ggml_add(ctx0, cur, r_ffn);
        }
        cb(cur, "ffn_loop_out", il);
    }

    cur = build_cvec(cur, il);
    cb(cur, "l_out", il);

    return cur;
}
