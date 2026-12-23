// Teacher-forced DECODE-phase evaluation for D-LSA / looped layers.
//
// D-LSA (and layer loops) are only active in single-token decode steps, so plain
// llama-perplexity (batch prefill) cannot measure them. This tool prefills a context
// with a batch, then teacher-forces tokens one at a time and records, per step,
// the NLL of the true token and the top-K logprobs. A reference run (vanilla) is saved
// with --save-ref; a test run is compared with --ref, giving KL / top-1 agreement.
//
// Two segments are scored:
//   nat  - the natural continuation of the text (mostly local context)
//   copy - a verbatim re-insertion of a far-away span (needs long-range retrieval)
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static constexpr int K_TOP = 64;

struct step_rec {
    int32_t target;
    int32_t ids[K_TOP];
    float   lp[K_TOP];
    float   nll;
};

struct seg_stats {
    double nll = 0, kl = 0, top1 = 0, dnll = 0, tgt_in_top1 = 0;
    int    n = 0;
};

static void log_softmax_top(const float * logits, int n_vocab, int32_t target, step_rec & r) {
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

static bool decode_tokens(llama_context * ctx, std::vector<llama_token> & toks) {
    llama_batch b = llama_batch_get_one(toks.data(), (int32_t) toks.size());
    return llama_decode(ctx, b) == 0;
}

int main(int argc, char ** argv) {
    std::string model, text, sidecar, ref_path, save_ref, out_json;
    int n_ctx_tok = 32768, n_nat = 256, copy_src = 2000, copy_len = 256, top_k = 0, ngl = 99;
    ggml_type type_k = GGML_TYPE_F16, type_v = GGML_TYPE_F16;
    auto parse_kv = [](const std::string & s) -> ggml_type {
        if (s == "q4_0") return GGML_TYPE_Q4_0;
        if (s == "q8_0") return GGML_TYPE_Q8_0;
        if (s == "f16")  return GGML_TYPE_F16;
        return GGML_TYPE_F16;
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "-m") model = nx();
        else if (a == "--text") text = nx();
        else if (a == "--sidecar") sidecar = nx();
        else if (a == "--lsa-top-k") top_k = atoi(nx().c_str());
        else if (a == "--n-ctx") n_ctx_tok = atoi(nx().c_str());
        else if (a == "--n-nat") n_nat = atoi(nx().c_str());
        else if (a == "--copy-src") copy_src = atoi(nx().c_str());
        else if (a == "--copy-len") copy_len = atoi(nx().c_str());
        else if (a == "--ref") ref_path = nx();
        else if (a == "--save-ref") save_ref = nx();
        else if (a == "--out") out_json = nx();
        else if (a == "-ngl") ngl = atoi(nx().c_str());
        else if (a == "-ctk") type_k = parse_kv(nx());
        else if (a == "-ctv") type_v = parse_kv(nx());
    }
    if (model.empty() || text.empty()) { fprintf(stderr, "usage: -m model --text file [--sidecar s] [--ref r|--save-ref r] ...\n"); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) return 2;
    const llama_vocab * vocab = llama_model_get_vocab(m);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::ifstream f(text);
    std::stringstream ss; ss << f.rdbuf();
    std::string s = ss.str();
    std::vector<llama_token> all(s.size() + 16);
    int n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), all.data(), (int32_t) all.size(), true, false);
    if (n < 0) return 3;
    all.resize(n);
    const int need = n_ctx_tok + n_nat;
    if (n < need) { fprintf(stderr, "text has %d tokens, need %d\n", n, need); return 4; }

    const int cue = 16;
    const int total = n_ctx_tok + n_nat + copy_len + 64;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = total;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.type_k = type_k;
    cp.type_v = type_v;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (!sidecar.empty()) { cp.lsa_projections = sidecar.c_str(); cp.lsa_top_k = top_k; }
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) return 5;

    // prefill (dense batch path)
    auto t_pf0 = std::chrono::steady_clock::now();
    for (int p = 0; p < n_ctx_tok; p += 2048) {
        std::vector<llama_token> chunk(all.begin() + p, all.begin() + std::min(p + 2048, n_ctx_tok));
        if (!decode_tokens(ctx, chunk)) { fprintf(stderr, "prefill failed\n"); return 6; }
    }
    auto t_pf1 = std::chrono::steady_clock::now();
    double pf_sec = std::chrono::duration<double>(t_pf1 - t_pf0).count();

    // build teacher-forced sequence: [nat tokens][copy tokens]; score flags
    std::vector<llama_token> seq;
    std::vector<int> seg; // 0 = nat scored, 1 = copy scored, -1 = unscored
    for (int i = 0; i < n_nat; ++i) { seq.push_back(all[n_ctx_tok + i]); seg.push_back(0); }
    for (int i = 0; i < copy_len; ++i) { seq.push_back(all[copy_src + i]); seg.push_back(i < cue ? -1 : 1); }

    std::vector<step_rec> recs; std::vector<int> recseg;
    // the logits after the last prefill token predict seq[0]
    {
        float * lg = llama_get_logits_ith(ctx, -1);
        step_rec r; log_softmax_top(lg, n_vocab, seq[0], r);
        if (seg[0] >= 0) { recs.push_back(r); recseg.push_back(seg[0]); }
    }
    auto t_dec0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i + 1 < seq.size(); ++i) {
        std::vector<llama_token> one = { seq[i] };
        if (!decode_tokens(ctx, one)) { fprintf(stderr, "decode failed at %zu\n", i); return 7; }
        if (seg[i + 1] < 0) continue;
        float * lg = llama_get_logits_ith(ctx, -1);
        step_rec r; log_softmax_top(lg, n_vocab, seq[i + 1], r);
        recs.push_back(r); recseg.push_back(seg[i + 1]);
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_sec = std::chrono::duration<double>(t_dec1 - t_dec0).count();

    if (!save_ref.empty()) {
        std::ofstream o(save_ref, std::ios::binary);
        int32_t cnt = (int32_t) recs.size();
        o.write((char *) &cnt, 4);
        for (size_t i = 0; i < recs.size(); ++i) {
            int32_t sg = recseg[i];
            o.write((char *) &sg, 4);
            o.write((char *) &recs[i], sizeof(step_rec));
        }
    }

    seg_stats st[2];
    std::vector<step_rec> ref; std::vector<int> refseg;
    if (!ref_path.empty()) {
        std::ifstream in(ref_path, std::ios::binary);
        int32_t cnt = 0; in.read((char *) &cnt, 4);
        ref.resize(cnt); refseg.resize(cnt);
        for (int i = 0; i < cnt; ++i) { int32_t sg; in.read((char *) &sg, 4); refseg[i] = sg; in.read((char *) &ref[i], sizeof(step_rec)); }
    }
    for (size_t i = 0; i < recs.size(); ++i) {
        auto & S = st[recseg[i]];
        S.n++; S.nll += recs[i].nll;
        if (i < ref.size()) {
            const step_rec & rr = ref[i];
            // KL(ref || test) on ref's top-K support, both renormalised over that support
            std::vector<double> lt(K_TOP);
            for (int k = 0; k < K_TOP; ++k) {
                float v = -1e30f;
                for (int j = 0; j < K_TOP; ++j) if (recs[i].ids[j] == rr.ids[k]) { v = recs[i].lp[j]; break; }
                lt[k] = v < -1e29f ? -30.0 : v; // floor for ids outside test top-K
            }
            double zr = 0, zt = 0;
            for (int k = 0; k < K_TOP; ++k) { zr += std::exp((double) rr.lp[k]); zt += std::exp(lt[k]); }
            double kl = 0;
            for (int k = 0; k < K_TOP; ++k) {
                double pr = std::exp((double) rr.lp[k]) / zr;
                double pt = std::exp(lt[k]) / zt;
                kl += pr * (std::log(pr + 1e-12) - std::log(pt + 1e-12));
            }
            S.kl += kl;
            S.top1 += (recs[i].ids[0] == rr.ids[0]);
            S.dnll += recs[i].nll - rr.nll;
        }
    }
    const char * names[2] = {"nat", "copy"};
    std::ostringstream js; js << "{";
    for (int g = 0; g < 2; ++g) {
        auto & S = st[g]; double d = std::max(1, S.n);
        char buf[512];
        snprintf(buf, sizeof(buf), "%s\"%s\":{\"n\":%d,\"ppl\":%.4f,\"nll\":%.5f,\"kl_vs_ref\":%.6f,\"top1_agree\":%.4f,\"dnll_vs_ref\":%.5f}",
                 g ? "," : "", names[g], S.n, std::exp(S.nll / d), S.nll / d, S.kl / d, S.top1 / d, S.dnll / d);
        js << buf;
    }
    {
        char tbuf[256];
        snprintf(tbuf, sizeof(tbuf), ",\"perf\":{\"n_ctx\":%d,\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"prefill_sec\":%.2f,\"decode_sec\":%.2f}",
                 n_ctx_tok, n_ctx_tok / std::max(1e-6, pf_sec), (seq.size() > 1 ? (seq.size() - 1) : 1) / std::max(1e-6, dec_sec), pf_sec, dec_sec);
        js << tbuf;
    }
    js << "}";
    printf("%s\n", js.str().c_str());
    if (!out_json.empty()) { std::ofstream o(out_json); o << js.str() << "\n"; }
    llama_free(ctx); llama_model_free(m);
    return 0;
}
