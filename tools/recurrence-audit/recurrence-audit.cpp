#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static constexpr int K_TOP = 64;

struct step_logits {
    int32_t target;
    int32_t ids[K_TOP];
    float   lp[K_TOP];
    float   nll;
};

static void log_softmax_top(const float * logits, int n_vocab, int32_t target, step_logits & r) {
    float mx = logits[0];
    for (int i = 1; i < n_vocab; ++i) mx = std::max(mx, logits[i]);
    double s = 0;
    for (int i = 0; i < n_vocab; ++i) s += std::exp((double)(logits[i] - mx));
    const float lse = mx + (float) std::log(s);
    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + K_TOP, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    r.target = target;
    for (int k = 0; k < K_TOP; ++k) { r.ids[k] = idx[k]; r.lp[k] = logits[idx[k]] - lse; }
    r.nll = -(logits[target] - lse);
}

static bool decode_batch(llama_context * ctx, std::vector<llama_token> & toks) {
    llama_batch b = llama_batch_get_one(toks.data(), (int32_t) toks.size());
    return llama_decode(ctx, b) == 0;
}

static bool decode_single(llama_context * ctx, llama_token tok) {
    llama_batch b = llama_batch_get_one(&tok, 1);
    return llama_decode(ctx, b) == 0;
}

struct audit_result {
    int layer;
    int loops;
    float alpha;
    double nll;
    double ppl;
    double kl_vs_ref;
    double top1_agree;
    double dnll_vs_ref;
    std::string verdict; // STABLE, SENSITIVE, DIVERGENT
};

int main(int argc, char ** argv) {
    std::string model_path, text_path, out_json = "results/stage0/layerwise_audit.json";
    int n_prefill = 1024, n_decode = 64, ngl = 99;
    int layer_start = 0, layer_end = 39;
    float alpha = 0.15f;
    int loops = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "-m") model_path = nx();
        else if (a == "--text") text_path = nx();
        else if (a == "--n-prefill") n_prefill = atoi(nx().c_str());
        else if (a == "--n-decode") n_decode = atoi(nx().c_str());
        else if (a == "--alpha") alpha = (float) atof(nx().c_str());
        else if (a == "--loops") loops = atoi(nx().c_str());
        else if (a == "--layer-start") layer_start = atoi(nx().c_str());
        else if (a == "--layer-end") layer_end = atoi(nx().c_str());
        else if (a == "--out") out_json = nx();
        else if (a == "-ngl") ngl = atoi(nx().c_str());
    }

    if (model_path.empty() || text_path.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf --text text.txt [--n-prefill 1024] [--n-decode 64] [--alpha 0.15] [--loops 1]\n", argv[0]);
        return 1;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "Failed to load model %s\n", model_path.c_str());
        return 2;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_layer = llama_model_n_layer(model);
    layer_end = std::min(layer_end, n_layer - 1);

    std::ifstream f(text_path);
    std::stringstream ss; ss << f.rdbuf();
    std::string text_str = ss.str();
    std::vector<llama_token> all_tokens(text_str.size() + 16);
    int n_tok = llama_tokenize(vocab, text_str.c_str(), (int32_t) text_str.size(), all_tokens.data(), (int32_t) all_tokens.size(), true, false);
    if (n_tok < 0) return 3;
    all_tokens.resize(n_tok);
    if (all_tokens.size() < (size_t)(n_prefill + n_decode + 16)) {
        fprintf(stderr, "Text has %zu tokens, need at least %d\n", all_tokens.size(), n_prefill + n_decode + 16);
        return 4;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_prefill + n_decode + 64;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 5;

    // Initial prefill
    fprintf(stderr, "[audit] Prefilling %d tokens...\n", n_prefill);
    for (int p = 0; p < n_prefill; p += 2048) {
        std::vector<llama_token> chunk(all_tokens.begin() + p, all_tokens.begin() + std::min(p + 2048, n_prefill));
        if (!decode_batch(ctx, chunk)) {
            fprintf(stderr, "Prefill failed\n");
            return 6;
        }
    }

    // Save exact post-prefill state for sequence 0
    size_t state_sz = llama_state_seq_get_size(ctx, 0);
    std::vector<uint8_t> prefill_state(state_sz);
    llama_state_seq_get_data(ctx, prefill_state.data(), state_sz, 0);
    fprintf(stderr, "[audit] Saved prefill state snapshot (%zu bytes)\n", state_sz);

    std::vector<llama_token> decode_seq(all_tokens.begin() + n_prefill, all_tokens.begin() + n_prefill + n_decode);

    // Step 1: Run reference vanilla decode
    fprintf(stderr, "[audit] Running Vanilla baseline decode (r=0, %d tokens)...\n", n_decode);
    setenv("LLAMA_LOOP_LAYERS", "off", 1);

    std::vector<step_logits> ref_steps;
    ref_steps.reserve(n_decode);

    {
        float * lg = llama_get_logits_ith(ctx, -1);
        step_logits r; log_softmax_top(lg, n_vocab, decode_seq[0], r);
        ref_steps.push_back(r);
    }
    for (int i = 0; i + 1 < n_decode; ++i) {
        if (!decode_single(ctx, decode_seq[i])) {
            fprintf(stderr, "Vanilla decode failed at token %d\n", i);
            return 7;
        }
        float * lg = llama_get_logits_ith(ctx, -1);
        step_logits r; log_softmax_top(lg, n_vocab, decode_seq[i + 1], r);
        ref_steps.push_back(r);
    }

    double ref_nll = 0;
    for (const auto & r : ref_steps) ref_nll += r.nll;
    ref_nll /= n_decode;
    fprintf(stderr, "[audit] Vanilla Baseline NLL: %.4f | PPL: %.4f\n", ref_nll, std::exp(ref_nll));

    // Step 2: Loop layers audit
    std::vector<audit_result> results;
    results.reserve(layer_end - layer_start + 1);

    std::cout << "\n========================================================================================\n";
    std::cout << " Layer | Loop:Alpha |   NLL   |   PPL   |   ΔNLL   | KL(ref||test) | Top-1 Agree | Verdict   \n";
    std::cout << "========================================================================================\n";

    for (int il = layer_start; il <= layer_end; ++il) {
        // Restore prefill state snapshot for sequence 0
        llama_state_seq_set_data(ctx, prefill_state.data(), state_sz, 0);

        char loop_buf[128];
        snprintf(loop_buf, sizeof(loop_buf), "%d:%d:%.3f", il, loops, alpha);
        setenv("LLAMA_LOOP_LAYERS", loop_buf, 1);

        std::vector<step_logits> test_steps;
        test_steps.reserve(n_decode);

        {
            float * lg = llama_get_logits_ith(ctx, -1);
            step_logits r; log_softmax_top(lg, n_vocab, decode_seq[0], r);
            test_steps.push_back(r);
        }

        bool step_failed = false;
        for (int i = 0; i + 1 < n_decode; ++i) {
            if (!decode_single(ctx, decode_seq[i])) {
                step_failed = true;
                break;
            }
            float * lg = llama_get_logits_ith(ctx, -1);
            step_logits r; log_softmax_top(lg, n_vocab, decode_seq[i + 1], r);
            test_steps.push_back(r);
        }

        if (step_failed) {
            std::cout << "  " << std::setw(3) << il << "  |   FAILED   |   N/A   |   N/A   |   N/A    |      N/A      |     N/A     | DIVERGENT\n";
            results.push_back({il, loops, alpha, 999.0, 999.0, 999.0, 0.0, 999.0, "DIVERGENT"});
            continue;
        }

        double cur_nll = 0, cur_kl = 0, cur_top1 = 0;
        for (size_t i = 0; i < test_steps.size(); ++i) {
            cur_nll += test_steps[i].nll;
            const auto & rr = ref_steps[i];
            const auto & tt = test_steps[i];

            std::vector<double> lt(K_TOP);
            for (int k = 0; k < K_TOP; ++k) {
                float v = -1e30f;
                for (int j = 0; j < K_TOP; ++j) if (tt.ids[j] == rr.ids[k]) { v = tt.lp[j]; break; }
                lt[k] = v < -1e29f ? -30.0 : v;
            }
            double zr = 0, zt = 0;
            for (int k = 0; k < K_TOP; ++k) { zr += std::exp((double) rr.lp[k]); zt += std::exp(lt[k]); }
            double step_kl = 0;
            for (int k = 0; k < K_TOP; ++k) {
                double pr = std::exp((double) rr.lp[k]) / zr;
                double pt = std::exp(lt[k]) / zt;
                step_kl += pr * (std::log(pr + 1e-12) - std::log(pt + 1e-12));
            }
            cur_kl += step_kl;
            cur_top1 += (tt.ids[0] == rr.ids[0]);
        }

        cur_nll /= n_decode;
        cur_kl /= n_decode;
        cur_top1 /= n_decode;
        double dnll = cur_nll - ref_nll;
        double cur_ppl = std::exp(cur_nll);

        std::string verdict;
        if (dnll <= 0.05 && cur_top1 >= 0.85 && cur_kl < 0.20) {
            verdict = "STABLE";
        } else if (dnll <= 0.25 && cur_top1 >= 0.65) {
            verdict = "SENSITIVE";
        } else {
            verdict = "DIVERGENT";
        }

        results.push_back({il, loops, alpha, cur_nll, cur_ppl, cur_kl, cur_top1, dnll, verdict});

        std::cout << "  " << std::setw(3) << il
                  << "  | " << std::setw(1) << loops << ":" << std::fixed << std::setprecision(2) << alpha
                  << "    |  " << std::fixed << std::setprecision(3) << cur_nll
                  << "  |  " << std::setw(6) << std::fixed << std::setprecision(2) << cur_ppl
                  << " |  " << std::showpos << std::fixed << std::setprecision(4) << dnll << std::noshowpos
                  << "  |    " << std::fixed << std::setprecision(5) << cur_kl
                  << "    |   " << std::fixed << std::setprecision(2) << (cur_top1 * 100.0) << "%    | "
                  << verdict << "\n";
    }

    std::cout << "========================================================================================\n\n";

    // Export to JSON
    std::ofstream out(out_json);
    out << "{\n  \"model\": \"" << model_path << "\",\n";
    out << "  \"n_prefill\": " << n_prefill << ",\n";
    out << "  \"n_decode\": " << n_decode << ",\n";
    out << "  \"loops\": " << loops << ",\n";
    out << "  \"alpha\": " << alpha << ",\n";
    out << "  \"vanilla\": {\"nll\": " << ref_nll << ", \"ppl\": " << std::exp(ref_nll) << "},\n";
    out << "  \"layers\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto & r = results[i];
        out << "    {\"layer\": " << r.layer << ", \"loops\": " << r.loops << ", \"alpha\": " << r.alpha
            << ", \"nll\": " << r.nll << ", \"ppl\": " << r.ppl << ", \"dnll\": " << r.dnll_vs_ref
            << ", \"kl\": " << r.kl_vs_ref << ", \"top1\": " << r.top1_agree << ", \"verdict\": \"" << r.verdict << "\"}";
        if (i + 1 < results.size()) out << ",";
        out << "\n";
    }
    out << "  ]\n}\n";
    fprintf(stderr, "[audit] Saved full layerwise audit to %s\n", out_json.c_str());

    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
