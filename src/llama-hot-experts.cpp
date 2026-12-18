#include "llama-hot-experts.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

// 8-dim L2-normalized script/lexical/code feature vector (matches train_hot_expert_predictor.py)
static void extract_lex_features(const std::string & text, float out[8]) {
    int64_t n = 0, cjk = 0, alpha = 0, digit = 0, code = 0, mathop = 0, nl = 0, upper = 0, ws = 0;
    const size_t len = text.size();
    for (size_t i = 0; i < len; ) {
        const unsigned char c = (unsigned char) text[i];
        uint32_t cp = c;
        if (c < 0x80) {
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < len) {
            cp = ((uint32_t) (c & 0x1F) << 6) | (uint32_t) ((unsigned char) text[i + 1] & 0x3F);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < len) {
            cp = ((uint32_t) (c & 0x0F) << 12) | ((uint32_t) ((unsigned char) text[i + 1] & 0x3F) << 6) |
                 (uint32_t) ((unsigned char) text[i + 2] & 0x3F);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < len) {
            cp = ((uint32_t) (c & 0x07) << 18) | ((uint32_t) ((unsigned char) text[i + 1] & 0x3F) << 12) |
                 ((uint32_t) ((unsigned char) text[i + 2] & 0x3F) << 6) | (uint32_t) ((unsigned char) text[i + 3] & 0x3F);
            i += 4;
        } else {
            i += 1;
        }
        n++;
        if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
            (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF00 && cp <= 0xFFEF)) {
            cjk++;
        } else if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) {
            alpha++;
            if (cp >= 'A' && cp <= 'Z') {
                upper++;
            }
        } else if (cp >= '0' && cp <= '9') {
            digit++;
        }
        if (cp < 0x80) {
            const char ch = (char) cp;
            if (ch == '{' || ch == '}' || ch == '(' || ch == ')' || ch == '[' || ch == ']' ||
                ch == ';' || ch == '=' || ch == '<' || ch == '>' || ch == '_' || ch == '/' || ch == '*' || ch == ':') {
                code++;
            }
            if (ch == '+' || ch == '-' || ch == '*' || ch == '/' || ch == '^' ||
                ch == '=' || ch == '%' || ch == '|' || ch == '&' || ch == '~') {
                mathop++;
            }
            if (ch == '\n' || ch == '\t') {
                nl++;
            }
            if (ch == ' ' || ch == '\n' || ch == '\t' || ch == '\r') {
                ws++;
            }
        }
    }
    const float inv_n = 1.0f / (float) std::max<int64_t>(1, n);
    out[0] = (float) cjk * inv_n;
    out[1] = (float) alpha * inv_n;
    out[2] = (float) digit * inv_n;
    out[3] = (float) code * inv_n;
    out[4] = (float) mathop * inv_n;
    out[5] = (float) nl * inv_n;
    out[6] = (float) upper / (float) std::max<int64_t>(1, alpha);
    out[7] = (float) ws * inv_n;
    double norm2 = 0.0;
    for (int d = 0; d < 8; ++d) {
        norm2 += (double) out[d] * out[d];
    }
    const float inv_norm = norm2 > 1e-12 ? (float) (1.0 / std::sqrt(norm2)) : 0.0f;
    for (int d = 0; d < 8; ++d) {
        out[d] *= inv_norm;
    }
}

// compact binary context-to-hot-expert predictor (.hep v1/v2/v3)
struct ctx_predictor {
    struct header {
        char     magic[4]; // "HHEP"
        uint32_t version;  // 1, 2 (phys Markov), or 3 (dual-channel lex + logical Markov probs)
        uint32_t n_dim;
        uint32_t n_clusters;
        uint32_t n_layers;
        uint32_t n_experts;
        float    temp;
        float    prior_alpha;
    };

    llama_model *   emb_model = nullptr;
    llama_context * emb_ctx   = nullptr;
    int32_t         n_embd    = 0;

    header                hdr{};
    std::vector<float>    prior;            // [n_layers * n_experts]
    std::vector<float>    centroids;        // [n_clusters * n_dim], L2-normalized semantic
    std::vector<float>    probs;            // [n_clusters * n_layers * n_experts]
    uint32_t              n_lex_dim        = 0;
    float                 lex_temp         = 0.0f;
    std::vector<float>    lex_centroids;    // [n_clusters * n_lex_dim], L2-normalized lexical
    uint32_t              n_logical_layers = 0;
    uint32_t              top_k_trans      = 0;
    std::vector<int16_t>  trans_ids;        // [n_logical_layers * n_experts * top_k_trans]
    std::vector<uint16_t> trans_wts;        // [n_logical_layers * n_experts * top_k_trans], Q16 prob
    bool                  ready            = false;
    bool                  table_loaded     = false;

    ~ctx_predictor() {
        if (emb_ctx) {
            llama_free(emb_ctx);
        }
        if (emb_model) {
            llama_model_free(emb_model);
        }
    }

    bool has_lex() const {
        return n_lex_dim == 8 && lex_centroids.size() == (size_t) hdr.n_clusters * 8;
    }

    bool can_predict() const {
        return ready || (table_loaded && has_lex());
    }

    bool load_table(const std::string & pred_path) {
        if (table_loaded) {
            return true;
        }
        FILE * f = fopen(pred_path.c_str(), "rb");
        if (!f) {
            LLAMA_LOG_WARN("%s: cannot open predictor file %s\n", __func__, pred_path.c_str());
            return false;
        }
        if (fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, "HHEP", 4) != 0 ||
            (hdr.version != 1 && hdr.version != 2 && hdr.version != 3)) {
            LLAMA_LOG_WARN("%s: invalid predictor header in %s\n", __func__, pred_path.c_str());
            fclose(f);
            return false;
        }
        const size_t n_le = (size_t) hdr.n_layers * hdr.n_experts;
        prior.resize(n_le);
        centroids.resize((size_t) hdr.n_clusters * hdr.n_dim);
        probs.resize((size_t) hdr.n_clusters * n_le);
        bool ok = fread(prior.data(), sizeof(float), prior.size(), f) == prior.size() &&
                  fread(centroids.data(), sizeof(float), centroids.size(), f) == centroids.size() &&
                  fread(probs.data(), sizeof(float), probs.size(), f) == probs.size();
        if (ok && hdr.version == 2) {
            uint32_t tk = 0;
            if (fread(&tk, sizeof(uint32_t), 1, f) == 1 && tk > 0 && tk <= 32) {
                n_logical_layers = hdr.n_layers;
                top_k_trans = tk;
                trans_ids.resize(n_le * tk);
                if (fread(trans_ids.data(), sizeof(int16_t), trans_ids.size(), f) != trans_ids.size()) {
                    n_logical_layers = 0;
                    top_k_trans = 0;
                    trans_ids.clear();
                }
            }
        } else if (ok && hdr.version == 3) {
            uint32_t ld = 0;
            float lt = 0.0f;
            if (fread(&ld, sizeof(uint32_t), 1, f) == 1 && fread(&lt, sizeof(float), 1, f) == 1 && ld <= 64) {
                n_lex_dim = ld;
                lex_temp  = lt;
                lex_centroids.resize((size_t) hdr.n_clusters * ld);
                if (fread(lex_centroids.data(), sizeof(float), lex_centroids.size(), f) != lex_centroids.size()) {
                    n_lex_dim = 0;
                    lex_centroids.clear();
                }
            }
            uint32_t nlog = 0, tk = 0;
            if (fread(&nlog, sizeof(uint32_t), 1, f) == 1 && fread(&tk, sizeof(uint32_t), 1, f) == 1 &&
                nlog > 0 && nlog <= 256 && tk > 0 && tk <= 32) {
                const size_t n_trans = (size_t) nlog * hdr.n_experts * tk;
                trans_ids.resize(n_trans);
                trans_wts.resize(n_trans);
                if (fread(trans_ids.data(), sizeof(int16_t), n_trans, f) == n_trans &&
                    fread(trans_wts.data(), sizeof(uint16_t), n_trans, f) == n_trans) {
                    n_logical_layers = nlog;
                    top_k_trans = tk;
                } else {
                    trans_ids.clear();
                    trans_wts.clear();
                }
            }
        }
        fclose(f);
        if (!ok) {
            LLAMA_LOG_WARN("%s: truncated predictor file %s\n", __func__, pred_path.c_str());
            prior.clear();
            centroids.clear();
            probs.clear();
            lex_centroids.clear();
            trans_ids.clear();
            trans_wts.clear();
            n_lex_dim = 0;
            n_logical_layers = 0;
            top_k_trans = 0;
            return false;
        }
        table_loaded = true;
        return true;
    }

    bool load(const std::string & model_path, const std::string & pred_path) {
        if (!load_table(pred_path)) {
            return false;
        }
        if (model_path.empty()) {
            return has_lex();
        }

        // restrict predictor strictly to CPU so OpenCL/HTP backends are not initialized or contended
        static ggml_backend_dev_t cpu_devs[2] = { nullptr, nullptr };
        cpu_devs[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers       = 0;
        if (cpu_devs[0]) {
            mp.devices = cpu_devs;
        }
        emb_model = llama_model_load_from_file(model_path.c_str(), mp);
        if (!emb_model) {
            LLAMA_LOG_WARN("%s: failed to load context predictor model %s\n", __func__, model_path.c_str());
            return has_lex();
        }

        llama_context_params cp = llama_context_default_params();
        cp.embeddings           = true;
        cp.pooling_type         = LLAMA_POOLING_TYPE_CLS;
        cp.n_ctx                = 512;
        cp.n_batch              = 512;
        cp.n_ubatch             = 512;
        cp.n_seq_max            = 1;
        cp.n_threads            = 1;
        cp.n_threads_batch      = 1;
        cp.op_offload           = false;
        cp.no_perf              = true;
        emb_ctx = llama_init_from_model(emb_model, cp);
        if (!emb_ctx) {
            LLAMA_LOG_WARN("%s: failed to create context predictor context\n", __func__);
            return has_lex();
        }

        n_embd = llama_model_n_embd_out(emb_model);
        if ((uint32_t) n_embd != hdr.n_dim) {
            LLAMA_LOG_WARN("%s: predictor dim mismatch (%d vs %u)\n", __func__, n_embd, hdr.n_dim);
            return has_lex();
        }
        ready = true;
        LLAMA_LOG_INFO("%s: loaded context hot-expert predictor v%u (%u clusters, %u phys/%u log x %u experts, dim=%d+%u)\n",
                __func__, hdr.version, hdr.n_clusters, hdr.n_layers, n_logical_layers, hdr.n_experts, n_embd, n_lex_dim);
        return true;
    }

    // encodes text with dual-channel (small embedding model + 8-dim lexical) and predicts per-layer scores
    bool predict(const std::string & text, std::vector<float> & out_scores, int & top_cluster, float & top_weight, double & elapsed_ms) {
        if (!can_predict() || text.empty()) {
            return false;
        }
        const int64_t t0 = ggml_time_us();

        float z_lex[8] = { 0.0f };
        const bool use_lex = has_lex();
        if (use_lex) {
            extract_lex_features(text, z_lex);
        }

        std::vector<float> z_sem;
        bool use_sem = false;
        if (ready) {
            const llama_vocab * vocab = llama_model_get_vocab(emb_model);
            std::vector<llama_token> toks(512);
            int32_t n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, true);
            if (n_tok < 0) {
                toks.resize((size_t) (-n_tok));
                n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, true);
            }
            if (n_tok > 0) {
                const int32_t cap = (int32_t) llama_n_batch(emb_ctx);
                if (n_tok > cap) {
                    n_tok = cap;
                }
                llama_batch_ext * batch = llama_batch_ext_init(emb_ctx);
                for (int32_t i = 0; i < n_tok; ++i) {
                    const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
                    if (idx < 0) {
                        break;
                    }
                    const llama_pos pos = i;
                    llama_batch_ext_set_pos(batch, idx, &pos);
                    llama_batch_ext_set_output_embd(batch, idx, true);
                }
                if (llama_memory_t mem = llama_get_memory(emb_ctx)) {
                    llama_memory_clear(mem, true);
                }
                const int32_t rc = llama_process(emb_ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
                llama_batch_ext_free(batch);
                if (rc == 0) {
                    if (const float * emb = llama_get_embeddings_seq(emb_ctx, 0)) {
                        z_sem.resize((size_t) n_embd);
                        double norm2 = 0.0;
                        for (int32_t d = 0; d < n_embd; ++d) {
                            norm2 += (double) emb[d] * emb[d];
                        }
                        const float inv_norm = norm2 > 1e-12 ? (float) (1.0 / std::sqrt(norm2)) : 0.0f;
                        for (int32_t d = 0; d < n_embd; ++d) {
                            z_sem[d] = emb[d] * inv_norm;
                        }
                        use_sem = true;
                    }
                }
            }
        }
        if (!use_sem && !use_lex) {
            return false;
        }

        // dual-channel softmax cosine similarity over domain/topic clusters
        const uint32_t C = hdr.n_clusters;
        std::vector<float> w(C, 0.0f);
        float max_sim = -1e30f;
        for (uint32_t c = 0; c < C; ++c) {
            float logit = 0.0f;
            if (use_sem) {
                float dot = 0.0f;
                const float * mu = centroids.data() + (size_t) c * hdr.n_dim;
                for (uint32_t d = 0; d < hdr.n_dim; ++d) {
                    dot += z_sem[d] * mu[d];
                }
                logit += dot * hdr.temp;
            }
            if (use_lex) {
                float dot_l = 0.0f;
                const float * mu_l = lex_centroids.data() + (size_t) c * n_lex_dim;
                for (uint32_t d = 0; d < n_lex_dim; ++d) {
                    dot_l += z_lex[d] * mu_l[d];
                }
                logit += dot_l * lex_temp;
            }
            w[c] = logit;
            if (w[c] > max_sim) {
                max_sim = w[c];
            }
        }
        float sum_w = 0.0f;
        top_cluster = 0;
        top_weight  = 0.0f;
        for (uint32_t c = 0; c < C; ++c) {
            w[c] = std::exp(w[c] - max_sim);
            sum_w += w[c];
        }
        for (uint32_t c = 0; c < C; ++c) {
            w[c] = sum_w > 0.0f ? w[c] / sum_w : 1.0f / (float) C;
            if (w[c] > top_weight) {
                top_weight  = w[c];
                top_cluster = (int) c;
            }
        }

        const size_t n_le = (size_t) hdr.n_layers * hdr.n_experts;
        out_scores.assign(n_le, 0.0f);
        const float a = hdr.prior_alpha;
        const float b = 1.0f - a;
        for (size_t idx = 0; idx < n_le; ++idx) {
            float mix = 0.0f;
            for (uint32_t c = 0; c < C; ++c) {
                mix += w[c] * probs[(size_t) c * n_le + idx];
            }
            out_scores[idx] = a * prior[idx] + b * mix;
        }

        elapsed_ms = (double) (ggml_time_us() - t0) / 1000.0;
        return true;
    }
};

// the experts of one physical layer: the layers that share these tensors share the bank
struct hot_group {
    int                        phys_idx     = 0; // physical group index [0..n_groups-1]
    int                        n_passes     = 0; // number of logical layers sharing this physical group
    std::vector<ggml_tensor *> ws;               // host expert tensors [.., .., n_expert]
    ggml_backend_dev_t         dev          = nullptr;
    size_t                     expert_bytes = 0;
    std::vector<int64_t>       count;            // [n_expert] selections in the profile
    std::vector<float>         ctx_pred;         // [n_expert] predicted score from small context model
    std::vector<float>         prefill_recent;   // [n_expert] weighted empirical prefill routing counts
    std::vector<int32_t>       hot;              // the hot experts, in bank slot order
    std::vector<ggml_tensor *> banks;            // [ws.size()] on dev
    // per-expert weight (0) and input (1) scales of ws[k], gathered into bank slot order next to the banks
    std::vector<std::array<const ggml_tensor *, 2>> scales;      // [ws.size()] the model's scale tensors or nullptr
    std::vector<std::array<std::vector<float>, 2>>  scale_host;  // [ws.size()] host copies of the per-expert scales
    std::vector<std::array<ggml_tensor *, 2>>       scale_banks; // [ws.size()] [rows, n_hot] on dev, nullptr if none
    // F32 [1, n_expert] tables on the device (its GET_ROWS reads F32), so that the lookup runs in the split of the router
    ggml_tensor *              hot_map  = nullptr; // slot or -1
    ggml_tensor *              cold_map = nullptr; // -1 or the expert

    // adaptation to the conversation: decayed selections per expert, counted by a CPU op in the graph
    std::vector<float>         score;   // [n_expert]
    std::vector<uint32_t>      recent;  // [n_expert] selections since the last rebalance
    std::vector<int32_t>       slot_of; // [n_expert] bank slot, -1 if cold
};

// per-logical-layer descriptor passed to count_op (supports looped MoE passes cleanly)
struct layer_ctx {
    hot_group * g            = nullptr;
    int         il           = 0;
    int         prev_pass_il = -1; // earlier logical layer sharing g in the same token, -1 if first pass
    int         pass_idx     = 0;  // 0 for first pass, 1 for second, 2 for third...
};

// asynchronously prefetch warm cold expert slices into OS page cache
static void prefetch_expert_slices(const hot_group & g, const int32_t * experts, size_t n_experts) {
#if defined(__linux__)
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    for (size_t idx = 0; idx < n_experts; ++idx) {
        const int32_t e = experts[idx];
        for (const ggml_tensor * w : g.ws) {
            const uintptr_t addr = (uintptr_t) w->data + (size_t) e * w->nb[2];
            const uintptr_t beg  = addr / page * page;
            const uintptr_t end  = (addr + w->nb[2] + page - 1) / page * page;
            posix_madvise((void *) beg, end - beg, POSIX_MADV_WILLNEED);
        }
    }
#else
    GGML_UNUSED(g);
    GGML_UNUSED(experts);
    GGML_UNUSED(n_experts);
#endif
}

static void prefetch_expert_slices(const hot_group & g, const std::vector<int32_t> & experts) {
    prefetch_expert_slices(g, experts.data(), experts.size());
}

// compact online top-4 cold successor table per (layer, expert) for zero-file SpecPrefetch
struct online_trans_slot {
    uint8_t  id[4]  = { 0, 0, 0, 0 };
    uint16_t cnt[4] = { 0, 0, 0, 0 };
};

static inline void online_trans_record(online_trans_slot & s, uint8_t target) {
    int      min_i = 0;
    uint16_t min_c = s.cnt[0];
    for (int k = 0; k < 4; ++k) {
        if (s.cnt[k] > 0 && s.id[k] == target) {
            if (++s.cnt[k] >= 16384) {
                for (int j = 0; j < 4; ++j) {
                    s.cnt[j] >>= 1;
                }
            }
            return;
        }
        if (s.cnt[k] < min_c) {
            min_c = s.cnt[k];
            min_i = k;
        }
    }
    if (min_c == 0) {
        s.id[min_i]  = target;
        s.cnt[min_i] = 1;
    } else if (--s.cnt[min_i] == 0) {
        s.id[min_i]  = target;
        s.cnt[min_i] = 1;
    }
}

thread_local bool g_in_ctx_predictor = false;

class hot_experts {
public:
    static hot_experts & get() {
        static hot_experts h;
        return h;
    }

    bool enabled() const {
        return budget > 0 && active_source;
    }

    bool wants_prefill_counts() const {
        return prefill_warm;
    }

    // called at the start of llama_context::decode() with the incoming batch tokens
    void observe_batch(const llama_model & model, const llama_token * tokens, int32_t n_tokens) {
        if (!enabled() || model.no_alloc() || g_in_ctx_predictor) {
            return;
        }
        std::lock_guard<std::mutex> lock(mtx);

        // prompt batch: run context predictor once per turn before prefill/decode
        if (n_tokens >= 8 && tokens != nullptr && !ctx_predicted_in_turn) {
            ctx_predicted_in_turn = true;
            if (has_predictor && !predictor_tried) {
                predictor_tried = true;
                g_in_ctx_predictor = true;
                predictor.load(ctx_model_path, predictor_path);
                g_in_ctx_predictor = false;
            }
            if (predictor.can_predict()) {
                // extract up to 192 head + 192 tail tokens so even 4K/32K prompts encode quickly
                std::string text;
                const int32_t head_n = std::min<int32_t>(n_tokens, 192);
                const int32_t tail_start = n_tokens > 384 ? n_tokens - 192 : head_n;
                auto append_toks = [&](int32_t beg, int32_t end) {
                    for (int32_t i = beg; i < end; ++i) {
                        char buf[128];
                        int32_t len = model.vocab.token_to_piece(tokens[i], buf, sizeof(buf), 0, false);
                        if (len > 0 && len < (int32_t) sizeof(buf)) {
                            text.append(buf, (size_t) len);
                        }
                    }
                };
                append_toks(0, head_n);
                if (tail_start > head_n) {
                    text.append("\n");
                }
                append_toks(tail_start, n_tokens);

                int top_c = 0;
                float top_w = 0.0f;
                double ms = 0.0;
                g_in_ctx_predictor = true;
                const bool ok = predictor.predict(text, pending_ctx_scores, top_c, top_w, ms);
                g_in_ctx_predictor = false;
                if (ok) {
                    n_ctx_preds++;
                    total_pred_ms += ms;
                    LLAMA_LOG_INFO("hot experts ctx predictor (%s): encoded %d/%d tokens in %.2f ms (top cluster %d w=%.2f)\n",
                            predictor.ready ? (predictor.has_lex() ? "dual-v3" : "sem") : "lex-only",
                            (int) (head_n + (n_tokens - tail_start)), (int) n_tokens, ms, top_c, top_w);
                    if (built && !groups.empty()) {
                        apply_ctx_scores_to_groups();
                        const int64_t ts = ggml_time_us();
                        const int sw = rebalance_from_scores(max_ctx_swaps, /*use_prefill=*/false);
                        const double sw_ms = (double) (ggml_time_us() - ts) / 1000.0;
                        n_ctx_swapped += sw;
                        if (sw > 0) {
                            LLAMA_LOG_INFO("hot experts ctx-promote: swapped %d context-predicted experts in %.1f ms\n", sw, sw_ms);
                        }
                    }
                }
            }
        }

        // prefill -> decode transition: fuse predictor prior with empirical prefill routing counts
        if (n_tokens <= 4) {
            ctx_predicted_in_turn = false;
        }
        if (n_tokens <= 4 && saw_prefill && prefill_warm && built && !groups.empty()) {
            saw_prefill = false;
            const int64_t t0 = ggml_time_us();
            const int swapped = rebalance_from_scores(max_prefill_swaps, /*use_prefill=*/true);
            const double ms = (double) (ggml_time_us() - t0) / 1000.0;
            n_prefill_swapped += swapped;
            if (swapped > 0) {
                LLAMA_LOG_INFO("hot experts prefill-warm: promoted %d context-hot experts in %.1f ms\n", swapped, ms);
            }
        }
    }

    // per-logical-layer descriptor, built with the banks on the first call for an allocated model; nullptr if none
    layer_ctx * layer(const llama_model & model, int il) {
        if (!enabled() || model.no_alloc() || g_in_ctx_predictor) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(mtx);
        if (!built) {
            built = true;
            build(model);
        }
        if (il < 0 || il >= (int) layer_ctxs.size() || !layer_ctxs[il].g || layer_ctxs[il].g->hot.empty()) {
            return nullptr;
        }
        return &layer_ctxs[il];
    }

    // the scale of the bank of w: kind 0 weight, 1 input; the model's scale if it is scalar
    ggml_tensor * bank_scale(const ggml_tensor * w, int kind) const {
        auto it = group_by_tensor.find(w);
        if (it == group_by_tensor.end()) {
            return nullptr;
        }
        const hot_group & g = *it->second;
        for (size_t k = 0; k < g.ws.size(); ++k) {
            if (g.ws[k] == w) {
                return g.scale_banks[k][kind] ? g.scale_banks[k][kind] : const_cast<ggml_tensor *>(g.scales[k][kind]);
            }
        }
        return nullptr;
    }

    ggml_tensor * bank(const ggml_tensor * w) const {
        auto it = by_tensor.find(w);
        return it == by_tensor.end() ? nullptr : it->second;
    }

    bool has(const ggml_tensor * w, int32_t expert) const {
        auto it = group_by_tensor.find(w);
        if (it == group_by_tensor.end()) {
            return false;
        }
        const hot_group * g = it->second;
        return expert >= 0 && (size_t) expert < g->slot_of.size() && g->slot_of[expert] >= 0;
    }

    // between two graph computes: every `period` calls, globally swap top cold experts against weakest hot ones
    void maintain() {
        if (!built || groups.empty() || g_in_ctx_predictor || ++n_calls % period != 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(mtx);
        struct ema_move {
            hot_group * g;
            int32_t     e_in;
            int32_t     e_out;
            float       gain;
        };
        std::vector<ema_move> moves;
        for (auto & g : groups) {
            if (g->hot.empty()) {
                continue;
            }
            const int32_t n_expert = (int32_t) g->score.size();
            for (int32_t e = 0; e < n_expert; ++e) {
                g->score[e]  = 0.65f * g->score[e] + (float) g->recent[e];
                g->recent[e] = 0;
            }
            std::vector<int32_t> cold;
            for (int32_t e = 0; e < n_expert; ++e) {
                if (g->slot_of[e] < 0 && g->score[e] > 0.0f) {
                    cold.push_back(e);
                }
            }
            std::sort(cold.begin(), cold.end(), [&](int32_t a, int32_t b) { return g->score[a] > g->score[b]; });
            std::vector<int32_t> hot = g->hot;
            std::sort(hot.begin(), hot.end(), [&](int32_t a, int32_t b) { return g->score[a] < g->score[b]; });
            const float layer_w = (float) std::max(1, g->n_passes);
            for (size_t i = 0; i < cold.size() && i < hot.size(); ++i) {
                const int32_t e_in = cold[i];
                const int32_t e_out = hot[i];
                if (g->score[e_in] < ema_hyst * g->score[e_out] + 0.25f) {
                    break;
                }
                moves.push_back({ g.get(), e_in, e_out, (g->score[e_in] - g->score[e_out]) * layer_w });
            }
        }
        std::sort(moves.begin(), moves.end(), [](const ema_move & a, const ema_move & b) { return a.gain > b.gain; });
        int n_swaps = 0;
        std::vector<hot_group *> dirty;
        for (const auto & m : moves) {
            if (n_swaps >= max_swaps) {
                break;
            }
            if (m.g->slot_of[m.e_out] < 0 || m.g->slot_of[m.e_in] >= 0) {
                continue;
            }
            swap_weight_only(*m.g, m.e_out, m.e_in);
            dirty.push_back(m.g);
            n_swaps++;
        }
        std::sort(dirty.begin(), dirty.end());
        dirty.erase(std::unique(dirty.begin(), dirty.end()), dirty.end());
        for (hot_group * g : dirty) {
            upload_maps(*g);
        }
        n_swapped += n_swaps;
    }

    static inline void bit_set(uint64_t & lo, uint64_t & hi, int32_t e) {
        if (e >= 0 && e < 64) {
            lo |= (1ULL << e);
        } else if (e >= 64 && e < 128) {
            hi |= (1ULL << (e - 64));
        }
    }

    static inline bool bit_test(uint64_t lo, uint64_t hi, int32_t e) {
        if (e >= 0 && e < 64) {
            return (lo & (1ULL << e)) != 0;
        }
        if (e >= 64 && e < 128) {
            return (hi & (1ULL << (e - 64))) != 0;
        }
        return false;
    }

    // CPU op: counts expert selections and drives V3 1-layer-ahead cold-expert prefetch
    static void count_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
        GGML_UNUSED(nth);
        if (ith != 0) {
            return;
        }
        const ggml_tensor * ids = dst->src[0];
        const layer_ctx * lc = (const layer_ctx *) userdata;
        hot_group * g = lc->g;
        const int il = lc->il;
        auto & h = get();
        const int64_t n_tok = ids->ne[1];
        if (n_tok > 4) {
            if (!h.prefill_warm) {
                return;
            }
            h.saw_prefill = true;
            const int64_t half = n_tok / 2;
            const bool has_log_pf = (size_t) il < h.pf_log.size();
            for (int64_t t = 0; t < n_tok; ++t) {
                const float w = t >= half ? 2.0f : 1.0f; // weight prompt tail 2x stronger
                const int32_t * row = (const int32_t *) ((const char *) ids->data + t*ids->nb[1]);
                for (int64_t i = 0; i < ids->ne[0]; ++i) {
                    const int32_t e = row[i];
                    if (e >= 0 && e < (int32_t) g->prefill_recent.size()) {
                        g->prefill_recent[e] += w;
                        if (has_log_pf && e < (int32_t) h.pf_log[il].size()) {
                            h.pf_log[il][e] += w;
                        }
                        h.n_prefill_sel++;
                        h.n_prefill_hit += g->slot_of[e] >= 0;
                    }
                }
            }
            return;
        }

        if (il == 0) {
            std::fill(h.cur_tok_lo.begin(), h.cur_tok_lo.end(), 0ULL);
            std::fill(h.cur_tok_hi.begin(), h.cur_tok_hi.end(), 0ULL);
            std::fill(h.pred_cold_lo.begin(), h.pred_cold_lo.end(), 0ULL);
            std::fill(h.pred_cold_hi.begin(), h.pred_cold_hi.end(), 0ULL);
        }

        const bool has_pred_mask = (size_t) il < h.pred_cold_lo.size() &&
                                   (h.pred_cold_lo[il] | h.pred_cold_hi[il]) != 0;
        for (int64_t t = 0; t < n_tok; ++t) {
            const int32_t * row = (const int32_t *) ((const char *) ids->data + t*ids->nb[1]);
            bool all_hot = true;
            for (int64_t i = 0; i < ids->ne[0]; ++i) {
                const int32_t e = row[i];
                if (e >= 0 && e < (int32_t) g->recent.size()) {
                    g->recent[e]++;
                    h.n_sel++;
                    const bool is_hot = g->slot_of[e] >= 0;
                    h.n_hit += is_hot;
                    if (!is_hot) {
                        all_hot = false;
                        if (has_pred_mask) {
                            h.n_cold_sel++;
                            h.n_cold_prefetched_hit += bit_test(h.pred_cold_lo[il], h.pred_cold_hi[il], e);
                        }
                    }
                    if (t == 0 && (size_t) il < h.cur_tok_lo.size()) {
                        bit_set(h.cur_tok_lo[il], h.cur_tok_hi[il], e);
                    }
                }
            }
            h.n_layer_calls++;
            h.n_all_hot_layers += all_hot;
        }

        if (h.lookahead_k <= 0) {
            return;
        }

        // update online cross-layer cold transition table from previous logical layer
        if (il > 0 && (size_t) (il - 1) < h.online_trans.size() && !h.online_trans[il - 1].empty() &&
            (size_t) (il - 1) < h.cur_tok_lo.size()) {
            auto & prev_tab = h.online_trans[il - 1];
            const int32_t * row0 = (const int32_t *) ids->data;
            uint64_t m0 = h.cur_tok_lo[il - 1];
            while (m0) {
                const uint32_t ep = (uint32_t) __builtin_ctzll(m0);
                m0 &= m0 - 1;
                if (ep < prev_tab.size()) {
                    online_trans_slot & sl = prev_tab[ep];
                    for (int64_t i = 0; i < ids->ne[0]; ++i) {
                        const int32_t e = row0[i];
                        if (e >= 0 && (size_t) e < g->slot_of.size() && e < 256 && g->slot_of[e] < 0) {
                            online_trans_record(sl, (uint8_t) e);
                        }
                    }
                }
            }
            uint64_t m1 = h.cur_tok_hi[il - 1];
            while (m1) {
                const uint32_t ep = 64u + (uint32_t) __builtin_ctzll(m1);
                m1 &= m1 - 1;
                if (ep < prev_tab.size()) {
                    online_trans_slot & sl = prev_tab[ep];
                    for (int64_t i = 0; i < ids->ne[0]; ++i) {
                        const int32_t e = row0[i];
                        if (e >= 0 && (size_t) e < g->slot_of.size() && e < 256 && g->slot_of[e] < 0) {
                            online_trans_record(sl, (uint8_t) e);
                        }
                    }
                }
            }
        }

        // update per-logical-layer token-window recency (decay=0.50/token)
        if ((size_t) il < h.recency.size()) {
            auto & rec = h.recency[il];
            for (float & v : rec) {
                v *= 0.50f;
            }
            const int32_t * row0 = (const int32_t *) ids->data;
            for (int64_t i = 0; i < ids->ne[0]; ++i) {
                const int32_t e = row0[i];
                if (e >= 0 && (size_t) e < rec.size()) {
                    rec[e] += 1.0f;
                }
            }
        }

        // V3 1-layer-ahead cold-expert prefetch: logical-48 Markov + recency + loop memory + logical prefill
        const int next_il = il + 1;
        if (next_il < (int) h.layer_ctxs.size() && h.layer_ctxs[next_il].g != nullptr) {
            const layer_ctx & next_lc = h.layer_ctxs[next_il];
            const hot_group & g_next  = *next_lc.g;
            const size_t n_e = g_next.slot_of.size();
            const size_t cap = std::min<size_t>(n_e, 256);
            float votes[256];

            const bool use_log_pf = (size_t) next_il < h.pf_log_has_mass.size() && h.pf_log_has_mass[next_il];
            const bool use_rec    = (size_t) next_il < h.recency.size() && h.recency[next_il].size() >= cap;
            for (size_t e = 0; e < cap; ++e) {
                if (g_next.slot_of[e] >= 0) {
                    votes[e] = -1.0f;
                    continue;
                }
                float v = use_log_pf ? (12.0f * h.pf_log_norm[next_il][e])
                                     : (e < g_next.ctx_pred.size() ? 12.0f * g_next.ctx_pred[e] : 0.0f);
                if (use_rec) {
                    v += 0.40f * h.recency[next_il][e];
                }
                votes[e] = v;
            }

            // cross-layer Markov transition votes (v3/v2 .hep table, or online Space-Saving fallback)
            const uint32_t tk = h.predictor.top_k_trans;
            if (tk > 0 && n_e == h.predictor.hdr.n_experts) {
                const bool is_v3_log = h.predictor.n_logical_layers == (uint32_t) h.layer_ctxs.size();
                const int  mk_layer  = is_v3_log ? il : g->phys_idx;
                const bool mk_ok     = is_v3_log ? ((uint32_t) mk_layer < h.predictor.n_logical_layers)
                                                 : ((uint32_t) mk_layer < h.predictor.hdr.n_layers && g_next.phys_idx == g->phys_idx + 1);
                if (mk_ok) {
                    const bool has_wts = !h.predictor.trans_wts.empty();
                    const int32_t * row0 = (const int32_t *) ids->data;
                    for (int64_t i = 0; i < ids->ne[0]; ++i) {
                        const int32_t e_cur = row0[i];
                        if (e_cur < 0 || (uint32_t) e_cur >= h.predictor.hdr.n_experts) {
                            continue;
                        }
                        const size_t base = ((size_t) mk_layer * h.predictor.hdr.n_experts + (size_t) e_cur) * tk;
                        for (uint32_t k = 0; k < tk; ++k) {
                            const int16_t e_nxt = h.predictor.trans_ids[base + k];
                            if (e_nxt >= 0 && (size_t) e_nxt < cap && g_next.slot_of[e_nxt] < 0) {
                                const float w = has_wts ? (3.0f * (float) h.predictor.trans_wts[base + k] / 65535.0f)
                                                        : (1.0f / (float) (k + 1));
                                votes[e_nxt] += w;
                            }
                        }
                    }
                }
            } else if ((size_t) il < h.online_trans.size() && !h.online_trans[il].empty()) {
                const auto & tab = h.online_trans[il];
                const int32_t * row0 = (const int32_t *) ids->data;
                for (int64_t i = 0; i < ids->ne[0]; ++i) {
                    const int32_t e_cur = row0[i];
                    if (e_cur < 0 || (size_t) e_cur >= tab.size()) {
                        continue;
                    }
                    const online_trans_slot & sl = tab[e_cur];
                    const uint32_t tot = (uint32_t) sl.cnt[0] + sl.cnt[1] + sl.cnt[2] + sl.cnt[3];
                    if (tot < 2) {
                        continue;
                    }
                    const float inv_t = 3.0f / (float) tot;
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t e_nxt = sl.id[k];
                        if (sl.cnt[k] > 0 && (size_t) e_nxt < cap && g_next.slot_of[e_nxt] < 0) {
                            votes[e_nxt] += (float) sl.cnt[k] * inv_t;
                        }
                    }
                }
            }

            // same-token looped-pass memory (pass 1 -> pass 2 overlaps much more than pass 0 -> pass 1)
            if (next_lc.prev_pass_il >= 0 && (size_t) next_lc.prev_pass_il < h.cur_tok_lo.size()) {
                const float w_loop = next_lc.pass_idx >= 2 ? 1.25f : 0.20f;
                uint64_t m0 = h.cur_tok_lo[next_lc.prev_pass_il];
                while (m0) {
                    const size_t e = (size_t) __builtin_ctzll(m0);
                    m0 &= m0 - 1;
                    if (e < cap && g_next.slot_of[e] < 0) {
                        votes[e] += w_loop;
                    }
                }
                uint64_t m1 = h.cur_tok_hi[next_lc.prev_pass_il];
                while (m1) {
                    const size_t e = 64u + (size_t) __builtin_ctzll(m1);
                    m1 &= m1 - 1;
                    if (e < cap && g_next.slot_of[e] < 0) {
                        votes[e] += w_loop;
                    }
                }
            }

            int32_t picks[16];
            size_t  n_picks = 0;
            const int k_lim = std::min(h.lookahead_k, 16);
            uint64_t m_lo = 0ULL, m_hi = 0ULL;
            for (int p = 0; p < k_lim; ++p) {
                int32_t best_e = -1;
                float   best_v = 0.0f;
                for (size_t e = 0; e < cap; ++e) {
                    if (votes[e] > best_v) {
                        best_v = votes[e];
                        best_e = (int32_t) e;
                    }
                }
                if (best_e < 0) {
                    break;
                }
                votes[best_e] = -1.0f;
                picks[n_picks++] = best_e;
                bit_set(m_lo, m_hi, best_e);
            }
            if ((size_t) next_il < h.pred_cold_lo.size()) {
                h.pred_cold_lo[next_il] = m_lo;
                h.pred_cold_hi[next_il] = m_hi;
            }
            if (n_picks > 0) {
                prefetch_expert_slices(g_next, picks, n_picks);
                h.n_lookahead_prefetches += (int64_t) n_picks;
            }
        }
    }

private:
    hot_experts() {
        const char * mb   = getenv("LLAMA_HOT_EXPERTS_MB");
        const char * prof = getenv("LLAMA_HOT_EXPERTS_PROFILE");
        const char * cmod = getenv("LLAMA_HOT_EXPERTS_CTX_MODEL");
        const char * pred = getenv("LLAMA_HOT_EXPERTS_PREDICTOR");
        const char * pwarm = getenv("LLAMA_HOT_EXPERTS_PREFILL_WARM");

        if (mb && atol(mb) > 0) {
            budget = (size_t) atol(mb) << 20;
            if (prof && prof[0]) {
                profile = prof;
            }
            if (pred && pred[0]) {
                predictor_path = pred;
                has_predictor  = true;
                if (cmod && cmod[0]) {
                    ctx_model_path = cmod;
                    has_ctx_model  = true;
                }
            }
            if (pwarm) {
                prefill_warm = atoi(pwarm) != 0;
            } else {
                prefill_warm = has_predictor || profile.empty();
            }
            if (const char * p = getenv("LLAMA_HOT_EXPERTS_CTX_SWAPS")) {
                max_ctx_swaps = std::max(0, atoi(p));
            }
            if (const char * p = getenv("LLAMA_HOT_EXPERTS_PREFILL_SWAPS")) {
                max_prefill_swaps = std::max(0, atoi(p));
            }
            if (const char * p = getenv("LLAMA_HOT_EXPERTS_CTX_ALPHA")) {
                ctx_alpha = std::min(1.0f, std::max(0.0f, (float) atof(p)));
            }
            if (const char * p = getenv("LLAMA_HOT_EXPERTS_CTX_GAMMA")) {
                ctx_gamma = std::min(1.0f, std::max(0.0f, (float) atof(p)));
            }
            if (const char * p = getenv("LLAMA_HOT_EXPERTS_HYST")) {
                ema_hyst = std::max(1.0f, (float) atof(p));
            }
            if (const char * p = getenv("LLAMA_HOT_EXPERTS_LOOKAHEAD")) {
                lookahead_k = std::max(0, std::min(16, atoi(p)));
            }
            // default lookahead_k = 0: synchronous posix_madvise(WILLNEED) amplifies UFS reads under tight RAM;
            // enable via LLAMA_HOT_EXPERTS_LOOKAHEAD=4..8 when spare page cache or async prefetch is desired.
            active_source = !profile.empty() || has_predictor || prefill_warm;
            if (!active_source) {
                LLAMA_LOG_WARN("%s: LLAMA_HOT_EXPERTS_MB needs PROFILE, PREDICTOR, or PREFILL_WARM=1\n", __func__);
                return;
            }
            if (const char * p = getenv("LLAMA_HOT_EXPERTS_PERIOD")) {
                period = atoi(p);
            }
            if (const char * p = getenv("LLAMA_HOT_EXPERTS_SWAPS")) {
                max_swaps = atoi(p);
            }
            if (period <= 0) {
                period = INT32_MAX; // static during decode unless LLAMA_HOT_EXPERTS_PERIOD is set
            }
        }
    }

    ~hot_experts() {
        if (built && !groups.empty()) {
            fprintf(stderr,
                    "hot experts: %.1f%% of %lld gen selections hot (all-hot layers %.1f%% of %lld, prefill %.1f%% of %lld), "
                    "cold-prefetch recall %.1f%% of %lld (%lld prefetched), "
                    "%lld ctx-preds (%.1f ms, %lld ctx-swaps), %lld prefill-swaps, %lld decode-swaps in %lld calls\n",
                    n_sel ? 100.0 * n_hit / n_sel : 0.0, (long long) n_sel,
                    n_layer_calls ? 100.0 * n_all_hot_layers / n_layer_calls : 0.0, (long long) n_layer_calls,
                    n_prefill_sel ? 100.0 * n_prefill_hit / n_prefill_sel : 0.0, (long long) n_prefill_sel,
                    n_cold_sel ? 100.0 * n_cold_prefetched_hit / n_cold_sel : 0.0, (long long) n_cold_sel,
                    (long long) n_lookahead_prefetches,
                    (long long) n_ctx_preds, total_pred_ms, (long long) n_ctx_swapped,
                    (long long) n_prefill_swapped, (long long) n_swapped, (long long) n_calls);
            fflush(stderr);
        }
    }

    static std::vector<ggml_tensor *> layer_experts(const llama_layer & l) {
        std::vector<ggml_tensor *> ws;
        for (ggml_tensor * w : { l.ffn_gate_up_exps, l.ffn_up_exps, l.ffn_gate_exps, l.ffn_down_exps }) {
            if (w) {
                ws.push_back(w);
            }
        }
        return ws;
    }

    // MemAvailable in bytes, 0 if unknown
    static size_t mem_available() {
        size_t res = 0;
        if (FILE * f = fopen("/proc/meminfo", "r")) {
            char line[256];
            while (fgets(line, sizeof(line), f)) {
                unsigned long long kb = 0;
                if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                    res = (size_t) kb << 10;
                    break;
                }
            }
            fclose(f);
        }
        return res;
    }

    static bool is_host_weight(const ggml_tensor * w) {
        return w->buffer && ggml_backend_buffer_is_host(w->buffer) && ggml_n_dims(w) == 3;
    }

    static const ggml_tensor * layer_key(const llama_model & model, int il) {
        if (il < 0 || il >= (int) model.layers.size()) {
            return nullptr;
        }
        const auto ws = layer_experts(model.layers[il]);
        return ws.empty() ? nullptr : ws.back();
    }

    void apply_ctx_scores_to_groups() {
        if (pending_ctx_scores.empty()) {
            return;
        }
        for (auto & g : groups) {
            const uint32_t l = (uint32_t) g->phys_idx;
            const size_t n_e = g->count.size();
            if (l < predictor.hdr.n_layers && n_e == predictor.hdr.n_experts) {
                g->ctx_pred.assign(
                        pending_ctx_scores.begin() + (size_t) l * n_e,
                        pending_ctx_scores.begin() + (size_t) (l + 1) * n_e);
            }
        }
    }

    void build(const llama_model & model) {
        // one group per physical set of expert tensors, on the device of the first layer that uses it
        for (int il = 0; il < (int) model.layers.size(); ++il) {
            const auto ws = layer_experts(model.layers[il]);
            if (ws.empty() || !std::all_of(ws.begin(), ws.end(), is_host_weight) || by_key.count(ws.back())) {
                continue;
            }
            ggml_backend_dev_t dev = model.dev_layer(il);
            if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                continue;
            }
            auto g = std::make_unique<hot_group>();
            g->phys_idx = (int) groups.size();
            g->ws  = ws;
            g->dev = dev;
            for (const ggml_tensor * w : ws) {
                g->expert_bytes += w->nb[2];
                g->scales.push_back({ model.w_scales.get(w), model.w_scales.get_input(w) });
            }
            const size_t n_e = (size_t) ws[0]->ne[2];
            g->count.assign(n_e, 0);
            g->ctx_pred.assign(n_e, 0.0f);
            g->prefill_recent.assign(n_e, 0.0f);
            by_key[ws.back()] = g.get();
            groups.push_back(std::move(g));
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no MoE layer with host experts on an accelerator, hot experts disabled\n", __func__);
            return;
        }

        // map every logical layer to its physical hot_group and discover looped pass relationships
        const size_t n_log = model.layers.size();
        layer_ctxs.resize(n_log);
        pf_log.resize(n_log);
        pf_log_norm.resize(n_log);
        pf_log_has_mass.assign(n_log, 0);
        recency.resize(n_log);
        online_trans.resize(lookahead_k > 0 ? n_log : 0);
        cur_tok_lo.assign(n_log, 0ULL);
        cur_tok_hi.assign(n_log, 0ULL);
        pred_cold_lo.assign(n_log, 0ULL);
        pred_cold_hi.assign(n_log, 0ULL);
        for (size_t il = 0; il < n_log; ++il) {
            layer_ctxs[il].il = (int) il;
            auto it = by_key.find(layer_key(model, (int) il));
            if (it == by_key.end()) {
                continue;
            }
            hot_group * g = it->second;
            layer_ctxs[il].g = g;
            g->n_passes++;
            int prev = -1;
            int pass = 0;
            for (int j = (int) il - 1; j >= 0; --j) {
                if (layer_ctxs[j].g == g) {
                    prev = j;
                    pass = layer_ctxs[j].pass_idx + 1;
                    break;
                }
            }
            layer_ctxs[il].prev_pass_il = prev;
            layer_ctxs[il].pass_idx     = pass;
            const size_t n_e = g->count.size();
            pf_log[il].assign(n_e, 0.0f);
            pf_log_norm[il].assign(n_e, 0.0f);
            recency[il].assign(n_e, 0.0f);
            if (lookahead_k > 0 && n_e <= 256) {
                online_trans[il].assign(n_e, online_trans_slot{});
            }
        }

        // 1. Optional static profile prior
        int64_t n_sel = 0;
        n_prof_tokens = 0;
        if (!profile.empty()) {
            if (FILE * f = fopen(profile.c_str(), "rb")) {
                int16_t hdr[3];
                std::vector<int16_t> ids;
                while (fread(hdr, sizeof(int16_t), 3, f) == 3) {
                    const size_t n = (size_t) std::max<int>(hdr[1], 0) * std::max<int>(hdr[2], 0);
                    ids.resize(n);
                    if (fread(ids.data(), sizeof(int16_t), n, f) != n) {
                        break;
                    }
                    if (hdr[1] > 4) {
                        continue;
                    }
                    if (hdr[0] == 0) {
                        n_prof_tokens += hdr[1];
                    }
                    auto it = by_key.find(layer_key(model, hdr[0]));
                    if (it == by_key.end()) {
                        continue;
                    }
                    for (int16_t e : ids) {
                        if (e >= 0 && e < (int16_t) it->second->count.size()) {
                            it->second->count[e]++;
                            n_sel++;
                        }
                    }
                }
                fclose(f);
            } else {
                LLAMA_LOG_WARN("%s: cannot open profile %s\n", __func__, profile.c_str());
            }
        }

        // 2. Seed from .hep global prior if available (build() often runs during context init before first prompt)
        if (has_predictor && !predictor.table_loaded) {
            predictor.load_table(predictor_path);
        }
        apply_ctx_scores_to_groups();
        const bool use_ctx   = !pending_ctx_scores.empty();
        const bool use_prior = !use_ctx && predictor.table_loaded && !predictor.prior.empty();
        if (use_prior) {
            for (auto & g : groups) {
                const uint32_t l = (uint32_t) g->phys_idx;
                const size_t n_e = g->count.size();
                if (l < predictor.hdr.n_layers && n_e == predictor.hdr.n_experts) {
                    g->ctx_pred.assign(
                            predictor.prior.begin() + (size_t) l * n_e,
                            predictor.prior.begin() + (size_t) (l + 1) * n_e);
                }
            }
        }

        // leave room for compute buffers, KV cache, and device reserve
        {
            const char * r = getenv("LLAMA_HOT_EXPERTS_RESERVE_MB");
            const size_t reserve = (size_t) (r ? atol(r) : 2048 + 1536) << 20;
            const size_t avail = mem_available();
            if (avail > 0) {
                const size_t fit = avail > reserve ? avail - reserve : 0;
                if (fit < budget) {
                    LLAMA_LOG_WARN("%s: %zu MiB of hot experts would not leave %zu MiB free of the %zu MiB available: using %zu MiB\n",
                            __func__, budget >> 20, reserve >> 20, avail >> 20, fit >> 20);
                    budget = fit;
                }
            }
        }

        // rank experts globally across physical layers (ctx_pred > profile > uniform seed for prefill_warm)
        struct cand { hot_group * g; int32_t e; float score; int64_t prof_n; };
        std::vector<cand> cands;
        for (auto & g : groups) {
            const size_t n_e = g->count.size();
            for (int32_t e = 0; e < (int32_t) n_e; ++e) {
                float s = 0.0f;
                if (use_ctx || use_prior) {
                    if (n_sel > 0) {
                        const float p_stat = (float) g->count[e] / (float) n_sel;
                        s = (1.0f - ctx_gamma) * p_stat + ctx_gamma * g->ctx_pred[e];
                    } else {
                        s = g->ctx_pred[e];
                    }
                } else if (n_sel > 0) {
                    s = (float) g->count[e];
                } else if (prefill_warm) {
                    const float layer_w = (float) std::max(1, g->n_passes);
                    s = layer_w * (1.0f - 1e-4f * (float) e);
                }
                if (s > 0.0f) {
                    cands.push_back({ g.get(), e, s, g->count[e] });
                }
            }
        }
        std::stable_sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) { return a.score > b.score; });

        size_t used = 0;
        int64_t n_hot_sel = 0;
        std::unordered_map<hot_group *, std::vector<int32_t>> warm_prefetch;
        size_t prefetch_budget = budget; // prefetch next-tier warm experts into OS page cache
        size_t prefetch_used = 0;

        for (const cand & c : cands) {
            if (used + c.g->expert_bytes <= budget) {
                used += c.g->expert_bytes;
                c.g->hot.push_back(c.e);
                n_hot_sel += c.prof_n;
            } else if (use_ctx && prefetch_used + c.g->expert_bytes <= prefetch_budget) {
                prefetch_used += c.g->expert_bytes;
                warm_prefetch[c.g].push_back(c.e);
            }
        }

        // allocate NPU banks and device lookup maps
        std::map<ggml_backend_dev_t, std::vector<hot_group *>> by_dev;
        size_t n_tensors = 0;
        for (auto & g : groups) {
            if (!g->hot.empty()) {
                by_dev[g->dev].push_back(g.get());
                n_tensors += 3*g->ws.size() + 2;
            }
        }
        for (auto & [dev, gs] : by_dev) {
            ggml_init_params ip = { (n_tensors + 1)*ggml_tensor_overhead(), nullptr, true };
            ggml_context * ctx_dev  = ggml_init(ip);
            ggml_context * ctx_host = ggml_init(ip);
            ctxs.emplace_back(ctx_dev);
            ctxs.emplace_back(ctx_host);
            for (hot_group * g : gs) {
                for (const ggml_tensor * w : g->ws) {
                    ggml_tensor * b = ggml_new_tensor_3d(ctx_dev, w->type, w->ne[0], w->ne[1], (int64_t) g->hot.size());
                    ggml_format_name(b, "%s.hot", w->name);
                    g->banks.push_back(b);
                }
                // scalar scales apply to the bank unchanged; per-expert ones are gathered into slot order
                g->scale_banks.assign(g->ws.size(), { nullptr, nullptr });
                g->scale_host.assign(g->ws.size(), {});
                for (size_t k = 0; k < g->ws.size(); ++k) {
                    for (int j = 0; j < 2; ++j) {
                        const ggml_tensor * sc = g->scales[k][j];
                        if (sc == nullptr || ggml_nelements(sc) == 1) {
                            continue;
                        }
                        GGML_ASSERT(sc->type == GGML_TYPE_F32 && ggml_is_contiguous(sc));
                        const int64_t rows = ggml_nelements(sc)/g->ws[k]->ne[2];
                        ggml_tensor * sb = rows == 1 ? ggml_new_tensor_1d(ctx_dev, GGML_TYPE_F32, (int64_t) g->hot.size()) :
                            ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F32, rows, (int64_t) g->hot.size());
                        ggml_format_name(sb, "%s.hot", sc->name);
                        g->scale_banks[k][j] = sb;
                        g->scale_host[k][j].resize(ggml_nelements(sc));
                        ggml_backend_tensor_get(sc, g->scale_host[k][j].data(), 0, ggml_nbytes(sc));
                    }
                }
                g->hot_map  = ggml_new_tensor_2d(ctx_host, GGML_TYPE_F32, 1, (int64_t) g->count.size());
                g->cold_map = ggml_new_tensor_2d(ctx_host, GGML_TYPE_F32, 1, (int64_t) g->count.size());
            }
            ggml_backend_buffer_t buf_dev  = ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, ggml_backend_dev_buffer_type(dev));
            ggml_backend_buffer_t buf_host = ggml_backend_alloc_ctx_tensors_from_buft(ctx_host, ggml_backend_dev_buffer_type(dev));
            if (!buf_dev || !buf_host) {
                LLAMA_LOG_WARN("%s: could not allocate %.1f MiB of hot experts on %s, hot experts disabled\n", __func__,
                        used/1048576.0, ggml_backend_dev_name(dev));
                for (hot_group * g : gs) {
                    g->hot.clear();
                }
                continue;
            }
            ggml_backend_buffer_set_usage(buf_dev, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            bufs.emplace_back(buf_dev);
            bufs.emplace_back(buf_host);

            const int64_t t_fill = ggml_time_us();
            size_t n_fill = 0;
            for (hot_group * g : gs) {
                prefetch_expert_slices(*g, g->hot);
                n_fill += g->hot.size()*g->expert_bytes;
            }
            fill_banks(gs);
            for (hot_group * g : gs) {
                g->recent.assign(g->count.size(), 0);
                g->slot_of.assign(g->count.size(), -1);
                g->score.resize(g->count.size());
                for (size_t e = 0; e < g->count.size(); ++e) {
                    g->score[e] = n_prof_tokens > 0 ? (float) g->count[e]*(float) std::min(period, 1024)/(float) n_prof_tokens : 0.0f;
                }
                for (size_t s = 0; s < g->hot.size(); ++s) {
                    g->slot_of[g->hot[s]] = (int32_t) s;
                }
                upload_maps(*g);
                for (size_t k = 0; k < g->ws.size(); ++k) {
                    const ggml_tensor * w = g->ws[k];
                    for (size_t s = 0; s < g->hot.size(); ++s) {
                        upload_scales(*g, k, (int32_t) s, g->hot[s]);
                    }
                    by_tensor[w] = g->banks[k];
                    group_by_tensor[w] = g;
                }
            }
            LLAMA_LOG_INFO("%s: filled %.1f MiB of hot experts in %.1f ms\n", __func__, n_fill/1048576.0, (ggml_time_us() - t_fill)/1000.0);
        }

        // issue non-blocking OS page-cache prefetch for next-tier context-predicted experts
        for (const auto & [gp, exps] : warm_prefetch) {
            prefetch_expert_slices(*gp, exps);
        }

        size_t n_hot = 0;
        for (auto & g : groups) {
            n_hot += g->hot.size();
        }
        LLAMA_LOG_INFO("%s: %zu hot experts of %zu phys (%zu log) layers in %.1f MiB (%s): %.1f%% of %lld profiled selections\n",
                __func__, n_hot, groups.size(), n_log, used/1048576.0,
                use_ctx ? "ctx-predicted" : (use_prior ? "hep-prior" : (n_sel > 0 ? "static-profile" : "prefill-warm")),
                n_sel ? 100.0*n_hot_sel/n_sel : 0.0, (long long) n_sel);
    }

    // promote top context/prefill-scored cold experts into existing NPU bank slots (per-layer fixed slot count)
    int rebalance_from_scores(int limit, bool use_prefill) {
        if (use_prefill) {
            // snapshot per-logical-layer prefill distribution for V3 1-layer-ahead cold prefetch
            for (size_t il = 0; il < pf_log.size(); ++il) {
                float s = 0.0f;
                for (float v : pf_log[il]) {
                    s += v;
                }
                if (s > 0.0f) {
                    const float inv_s = 1.0f / s;
                    for (size_t e = 0; e < pf_log[il].size(); ++e) {
                        pf_log_norm[il][e] = pf_log[il][e] * inv_s;
                        pf_log[il][e] = 0.0f;
                    }
                    pf_log_has_mass[il] = 1;
                }
            }
        }
        if (limit <= 0) {
            return 0;
        }
        struct move_cand {
            hot_group * g;
            int32_t     e_in;
            int32_t     e_out;
            float       gain;
        };
        std::vector<move_cand> moves;
        std::unordered_map<hot_group *, std::vector<int32_t>> warm_prefetch;

        for (auto & g : groups) {
            if (g->hot.empty()) {
                continue;
            }
            const size_t n_e = g->count.size();
            float pf_sum = 0.0f;
            if (use_prefill) {
                for (float v : g->prefill_recent) {
                    pf_sum += v;
                }
            }
            float ctx_sum = 0.0f;
            float base_sum = 0.0f;
            for (size_t e = 0; e < n_e; ++e) {
                ctx_sum += g->ctx_pred[e];
                base_sum += (float) g->count[e];
            }
            const float layer_w = (float) std::max(1, g->n_passes);
            std::vector<float> eff(n_e, 0.0f);
            for (size_t e = 0; e < n_e; ++e) {
                const float p_ctx  = ctx_sum > 0.0f ? g->ctx_pred[e] / ctx_sum : 0.0f;
                const float p_pf   = pf_sum > 0.0f ? g->prefill_recent[e] / pf_sum : 0.0f;
                const float p_base = base_sum > 0.0f ? (float) g->count[e] / base_sum : 0.0f;
                float p_pred = p_ctx;
                if (base_sum > 0.0f && ctx_sum > 0.0f) {
                    p_pred = (1.0f - ctx_gamma) * p_base + ctx_gamma * p_ctx;
                } else if (base_sum > 0.0f) {
                    p_pred = p_base;
                }
                if (use_prefill && pf_sum > 0.0f && p_pred > 0.0f) {
                    eff[e] = ctx_alpha * p_pred + (1.0f - ctx_alpha) * p_pf;
                } else if (use_prefill && pf_sum > 0.0f) {
                    eff[e] = p_pf;
                } else {
                    eff[e] = p_pred;
                }
                if (use_prefill) {
                    g->prefill_recent[e] = 0.0f;
                }
                // seed online decode EMA directly from fused posterior
                g->score[e] = eff[e] * layer_w * 8.0f;
            }

            std::vector<int32_t> cold;
            std::vector<int32_t> hot = g->hot;
            for (int32_t e = 0; e < (int32_t) n_e; ++e) {
                if (g->slot_of[e] < 0 && eff[e] > 0.0f) {
                    cold.push_back(e);
                }
            }
            std::sort(cold.begin(), cold.end(), [&](int32_t a, int32_t b) { return eff[a] > eff[b]; });
            std::sort(hot.begin(), hot.end(), [&](int32_t a, int32_t b) { return eff[a] < eff[b]; });

            size_t paired = 0;
            for (; paired < cold.size() && paired < hot.size(); ++paired) {
                const float diff = (eff[cold[paired]] - eff[hot[paired]]) * layer_w;
                if (diff <= 1e-4f) {
                    break;
                }
                moves.push_back({ g.get(), cold[paired], hot[paired], diff });
            }
            for (size_t j = paired; j < cold.size() && j < paired + 8; ++j) {
                warm_prefetch[g.get()].push_back(cold[j]);
            }
        }

        std::sort(moves.begin(), moves.end(), [](const move_cand & a, const move_cand & b) { return a.gain > b.gain; });
        int n_swaps = 0;
        std::vector<hot_group *> dirty;
        for (const auto & m : moves) {
            if (n_swaps >= limit) {
                break;
            }
            if (m.g->slot_of[m.e_out] < 0 || m.g->slot_of[m.e_in] >= 0) {
                continue;
            }
            swap_weight_only(*m.g, m.e_out, m.e_in);
            dirty.push_back(m.g);
            n_swaps++;
        }
        std::sort(dirty.begin(), dirty.end());
        dirty.erase(std::unique(dirty.begin(), dirty.end()), dirty.end());
        for (hot_group * g : dirty) {
            upload_maps(*g);
        }
        for (const auto & [gp, exps] : warm_prefetch) {
            prefetch_expert_slices(*gp, exps);
        }
        return n_swaps;
    }

    // copy/repack expert e_in into e_out's slot without touching device maps yet
    void swap_weight_only(hot_group & g, int32_t e_out, int32_t e_in) {
        const int32_t s = g.slot_of[e_out];
        for (size_t k = 0; k < g.ws.size(); ++k) {
            const ggml_tensor * w = g.ws[k];
            ggml_backend_tensor_set(g.banks[k], (const char *) w->data + (size_t) e_in*w->nb[2], (size_t) s*g.banks[k]->nb[2], w->nb[2]);
            upload_scales(g, k, s, e_in);
        }
        g.hot[s]         = e_in;
        g.slot_of[e_in]  = s;
        g.slot_of[e_out] = -1;
    }

    // uploads the hot experts of every bank, each bank in one write: a whole-tensor write lets the backend lay the
    // weight out for its kernels as it uploads it (instead of rewriting each bank before the first graph), and that
    // single-threaded layout pass, not the read from the file, is most of the time, so banks are filled in parallel
    static void fill_banks(const std::vector<hot_group *> & gs) {
        std::vector<std::pair<hot_group *, size_t>> jobs;
        for (hot_group * g : gs) {
            for (size_t k = 0; k < g->ws.size(); ++k) {
                jobs.emplace_back(g, k);
            }
        }
        // the largest banks first, so that none is started last and runs alone
        std::stable_sort(jobs.begin(), jobs.end(), [](const auto & a, const auto & b) {
            return ggml_nbytes(a.first->banks[a.second]) > ggml_nbytes(b.first->banks[b.second]);
        });
        const int n_threads = (int) std::min<size_t>(jobs.size(), std::max(1u, std::min(6u, std::thread::hardware_concurrency())));
        std::atomic<size_t> next{0};
        auto work = [&]() {
            std::vector<uint8_t> stage;
            for (size_t i; (i = next++) < jobs.size(); ) {
                hot_group & g = *jobs[i].first;
                const ggml_tensor * w = g.ws[jobs[i].second];
                ggml_tensor * b = g.banks[jobs[i].second];
                const size_t eb = w->nb[2];
                stage.resize(g.hot.size()*eb);
                for (size_t s = 0; s < g.hot.size(); ++s) {
                    memcpy(stage.data() + s*eb, (const char *) w->data + (size_t) g.hot[s]*eb, eb);
                }
                ggml_backend_tensor_set(b, stage.data(), 0, stage.size());
            }
        };
        std::vector<std::thread> threads;
        for (int t = 1; t < n_threads; ++t) {
            threads.emplace_back(work);
        }
        work();
        for (auto & t : threads) {
            t.join();
        }
    }

    // copy the per-expert scales of expert e of ws[k] into bank slot s
    static void upload_scales(hot_group & g, size_t k, int32_t s, int32_t e) {
        if (g.scale_banks.empty()) {
            return;
        }
        for (int j = 0; j < 2; ++j) {
            ggml_tensor * sb = g.scale_banks[k][j];
            if (sb == nullptr) {
                continue;
            }
            const size_t rows = (size_t) (ggml_nelements(sb)/sb->ne[ggml_n_dims(sb) - 1]);
            ggml_backend_tensor_set(sb, g.scale_host[k][j].data() + (size_t) e*rows, (size_t) s*rows*sizeof(float), rows*sizeof(float));
        }
    }

    // batch-upload full hot_map and cold_map for one layer (2 FastRPC writes total)
    static void upload_maps(hot_group & g) {
        const size_t n_e = g.count.size();
        std::vector<float> hmap(n_e, -1.0f);
        std::vector<float> cmap(n_e);
        for (size_t e = 0; e < n_e; ++e) {
            cmap[e] = (float) e;
        }
        for (size_t s = 0; s < g.hot.size(); ++s) {
            hmap[g.hot[s]] = (float) s;
            cmap[g.hot[s]] = -1.0f;
        }
        ggml_backend_tensor_set(g.hot_map,  hmap.data(), 0, hmap.size() * sizeof(float));
        ggml_backend_tensor_set(g.cold_map, cmap.data(), 0, cmap.size() * sizeof(float));
    }

    std::mutex  mtx;
    int         period            = 0;
    int         max_swaps         = 24;
    int         max_ctx_swaps     = 64;
    int         max_prefill_swaps = 96;
    int         lookahead_k       = 0;
    float       ctx_alpha         = 0.35f; // blend between prior (35%) and empirical prefill routing (65%)
    float       ctx_gamma         = 0.40f; // weight of dual-channel small-model prior vs static base profile
    float       ema_hyst          = 1.15f; // hysteresis multiplier for online decode EMA swaps
    int64_t     n_calls           = 0;
    int64_t     n_swapped         = 0;
    int64_t     n_ctx_swapped     = 0;
    int64_t     n_prefill_swapped = 0;
    int64_t     n_ctx_preds       = 0;
    double      total_pred_ms     = 0.0;
    int64_t     n_sel             = 0;
    int64_t     n_hit             = 0;
    int64_t     n_layer_calls     = 0;
    int64_t     n_all_hot_layers  = 0;
    int64_t     n_cold_sel        = 0;
    int64_t     n_cold_prefetched_hit = 0;
    int64_t     n_lookahead_prefetches = 0;
    int64_t     n_prefill_sel     = 0;
    int64_t     n_prefill_hit     = 0;
    size_t      budget            = 0;
    bool        active_source     = false;
    bool        has_predictor     = false;
    bool        has_ctx_model     = false;
    bool        predictor_tried   = false;
    bool        prefill_warm          = false;
    bool        saw_prefill           = false;
    bool        ctx_predicted_in_turn = false;
    bool        built                 = false;
    int64_t     n_prof_tokens     = 0;
    std::string profile;
    std::string ctx_model_path;
    std::string predictor_path;

    ctx_predictor      predictor;
    std::vector<float> pending_ctx_scores;

    std::vector<std::unique_ptr<hot_group>> groups;
    std::vector<layer_ctx>                  layer_ctxs;      // [n_logical_layers]
    std::vector<std::vector<float>>         pf_log;          // [n_logical_layers][n_expert]
    std::vector<std::vector<float>>         pf_log_norm;     // [n_logical_layers][n_expert]
    std::vector<uint8_t>                    pf_log_has_mass; // [n_logical_layers]
    std::vector<std::vector<float>>         recency;         // [n_logical_layers][n_expert]
    std::vector<std::vector<online_trans_slot>> online_trans; // [n_logical_layers][n_expert]
    std::vector<uint64_t>                   cur_tok_lo;      // [n_logical_layers] bits 0..63
    std::vector<uint64_t>                   cur_tok_hi;      // [n_logical_layers] bits 64..127
    std::vector<uint64_t>                   pred_cold_lo;    // [n_logical_layers] bits 0..63
    std::vector<uint64_t>                   pred_cold_hi;    // [n_logical_layers] bits 64..127
    std::unordered_map<const ggml_tensor *, hot_group *>    by_key;    // the last expert tensor of a layer
    std::unordered_map<const ggml_tensor *, ggml_tensor *>  by_tensor; // host expert tensor -> bank
    std::unordered_map<const ggml_tensor *, hot_group *>    group_by_tensor; // host expert tensor -> hot_group
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
};

} // namespace

void llama_hot_experts_observe_batch(const llama_model & model, const llama_token * tokens, int32_t n_tokens) {
    hot_experts::get().observe_batch(model, tokens, n_tokens);
}

llama_hot_experts_ids llama_hot_experts_split(ggml_context * ctx, ggml_cgraph * gf, const llama_model & model, int il, ggml_tensor * selected) {
    layer_ctx * lc = hot_experts::get().layer(model, il);
    if (!lc || !lc->g) {
        return {};
    }
    hot_group * g = lc->g;
    // [n_used, n_tokens] -> rows of the [1, n_expert] maps
    ggml_tensor * sel = ggml_is_contiguous(selected) ? selected : ggml_cont(ctx, selected);
    sel = ggml_reshape_1d(ctx, sel, ggml_nelements(sel));
    llama_hot_experts_ids res;
    res.hot  = ggml_reshape_2d(ctx, ggml_cast(ctx, ggml_get_rows(ctx, g->hot_map,  sel), GGML_TYPE_I32), selected->ne[0], selected->ne[1]);
    res.cold = ggml_reshape_2d(ctx, ggml_cast(ctx, ggml_get_rows(ctx, g->cold_map, sel), GGML_TYPE_I32), selected->ne[0], selected->ne[1]);
    // the lookups stay in the device split of the router, the counting op starts the CPU split that follows
    ggml_build_forward_expand(gf, res.hot);
    ggml_build_forward_expand(gf, res.cold);
    if (sel->ne[0] <= 4*selected->ne[0] || hot_experts::get().wants_prefill_counts()) {
        ggml_tensor * args[1] = { selected };
        ggml_build_forward_expand(gf, ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 1, hot_experts::count_op, 1, lc));
    }
    return res;
}

void llama_hot_experts_maintain() {
    hot_experts::get().maintain();
}

ggml_tensor * llama_hot_experts_bank(const ggml_tensor * w) {
    return hot_experts::get().bank(w);
}

ggml_tensor * llama_hot_experts_bank_scale(const ggml_tensor * w, bool input) {
    return hot_experts::get().bank_scale(w, input ? 1 : 0);
}

bool llama_hot_experts_has(const ggml_tensor * w, int32_t expert) {
    return hot_experts::get().has(w, expert);
}
