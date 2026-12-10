// llama-cascade-server: a drop-in for llama-server (one request at a time) on the cascade stage engine.
//
// Takes llama-server's command line. The model is split into one stage context per device, along the layers each
// device holds; prompts run pipelined through the stages, generation can use the model's MTP head (--spec-type
// draft-mtp, --spec-draft-n-max N). Requests are parsed and the output is parsed back into messages by llama-server's
// own code (server-context), so templates, reasoning and tool calls behave the same.
//
// Prompt cache: the stage memory keeps the last request's tokens. A new request reuses the longest common prefix:
// directly when it extends everything in memory, otherwise from a saved recurrent state checkpoint (the DeltaNet state
// cannot be rolled back far). Checkpoints are saved at the start of the last assistant turn and before the last prompt
// token, which covers regenerate and the next turn of a chat.
//
// Endpoints: /health, /v1/models, /models, /props, /v1/chat/completions, /chat/completions.
// Settings by environment: CASCADE_SPLIT=15,28 (stage bounds, default: by device), CASCADE_TS=15,13,14 (tensor split
// when -ts is not given, default for 3 GPUs: 15,13,14, or 17,13,12 with a q4_0 K/V cache), CASCADE_PLE_HOST (default 1), CASCADE_SPEC_MIN_P, CASCADE_SPEC_COST,
// CASCADE_DRAFT_VOCAB (default 65536, 0 = full), CASCADE_SPEC_SAMPLE (default 1), CASCADE_GPU_TOPK (default 64,
// 0 = copy the full logits), CASCADE_MTP.

#include "cascade-args.h"
#include "cascade-core.h"

#include "build-info.h"
#include "chat.h"
#include "server-common.h"
#include "server-chat.h"

#include <cpp-httplib/httplib.h>

#include <csignal>
#include <cstring>
#include <ctime>
#include <memory>
#include <map>
#include <set>

static std::atomic<bool> g_ready{false};
static std::atomic<bool> g_stop{false};
static httplib::Server * g_svr = nullptr;

static int env_int(const char * k, int def) {
    const char * v = getenv(k);
    return v && *v ? atoi(v) : def;
}
static float env_float(const char * k, float def) {
    const char * v = getenv(k);
    return v && *v ? (float) atof(v) : def;
}

struct gen_stats {
    int    n_prompt = 0;
    int    n_cache  = 0;
    int    n_gen    = 0;
    int    n_draft  = 0;
    int    n_acc    = 0;
    int    n_steps  = 0;
    bool   ctx_full = false;
    double ms_prompt = 0;
    double ms_gen    = 0;
    std::string timing; // where the generation time went, per step
};

struct engine {
    common_params & params;
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_vocab = 0, n_hc = 0, n_layer = 0, n_ubatch = 0;
    uint32_t n_ctx = 0;

    std::vector<stage> st;
    llama_context * last = nullptr;
    mtp_state m;
    int   n_draft    = 0;
    float spec_min_p = 0.0f;
    bool  spec_cost  = false;
    bool  spec_sample = false; // speculative sampling instead of draft == sampled target token
    int   n_vd       = 0;
    int   out_k      = 0;
    int   draft_k    = 0; // GPU top-k of the draft head, 0 for its whole row
    llama_token tok_im_start = LLAMA_TOKEN_NULL;

    // prompt cache
    std::vector<llama_token> mem;    // tokens in the stage memory (seq 0), by position
    std::vector<float>       h_last; // target hidden row of mem.back(), for the next MTP entry
    struct ckpt {
        llama_pos    pos = -1; // recurrent state after tokens [0, pos), -1 = empty
        std::vector<float> h;  // hidden row of token pos - 1
        std::vector<std::vector<uint8_t>> rs; // recurrent state of each stage, in host memory
    };
    std::vector<ckpt> ck; // the turn checkpoints and one every ck_every prompt tokens, at most ck_max + 2
    int ck_every = 16384;
    int ck_max   = 16;

    explicit engine(common_params & p) : params(p) {}

    ~engine() {
        for (auto & s : st) {
            if (s.ctx) {
                llama_free(s.ctx);
            }
        }
        if (m.ctx) {
            llama_free(m.ctx);
        }
    }

    bool init(llama_model * mdl, int draft) {
        model   = mdl;
        vocab   = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);
        n_hc    = llama_cascade_n_hc(model);
        n_layer = llama_model_n_layer(model);
        n_draft = draft;
        if (n_draft > 0 && llama_model_n_layer_nextn(model) <= 0) {
            // the flags ask for MTP drafts (e.g. --spec-type draft-mtp) but this model has no MTP head: one token per step
            LOG_WRN("cascade-serve: the model has no MTP head, drafting off\n");
            n_draft = 0;
        }
        spec_min_p = env_float("CASCADE_SPEC_MIN_P", 0.0f);
        spec_cost  = env_int("CASCADE_SPEC_COST", 0) != 0;
        spec_sample = env_int("CASCADE_SPEC_SAMPLE", 1) != 0;
        out_k      = env_int("CASCADE_GPU_TOPK", 64); // candidates picked on the GPU, a request top_k above this is capped

        std::vector<int> bounds = {0};
        if (const char * sp = getenv("CASCADE_SPLIT")) {
            std::string s = sp;
            size_t p = 0;
            while (p < s.size()) {
                size_t q = s.find(',', p);
                bounds.push_back(std::stoi(s.substr(p, q == std::string::npos ? std::string::npos : q - p)));
                p = q == std::string::npos ? s.size() : q + 1;
            }
        } else {
            for (int il = 1; il < n_layer; ++il) {
                if (llama_cascade_layer_dev(model, il) != llama_cascade_layer_dev(model, il - 1)) {
                    bounds.push_back(il);
                }
            }
        }
        bounds.push_back(-1);
        if (n_hc <= 0 && bounds.size() > 2) {
            LOG_WRN("cascade-serve: this model has no stage stream, running it as one stage\n");
            bounds = {0, -1};
        }

        llama_context_params cp = common_context_params_to_llama(params);
        // one sequence: checkpoints go to host memory, extra sequences would double the compute buffers at 262K
        cp.n_seq_max  = 1;
        n_ctx    = cp.n_ctx;
        n_ubatch = (int) cp.n_ubatch;

        // CASCADE_REMOTE=i=host:port[,j=host:port]: stage i runs in llama-cascade-stage on that machine
        // (a middle stage only: the first takes the tokens, the last makes the logits and the MTP rows)
        std::map<int, std::string> remote;
        if (const char * r = getenv("CASCADE_REMOTE")) {
            std::string rs = r;
            size_t p = 0;
            while (p < rs.size()) {
                size_t q = rs.find(',', p);
                const std::string item = rs.substr(p, q == std::string::npos ? std::string::npos : q - p);
                const size_t eq = item.find('=');
                if (eq != std::string::npos) {
                    remote[std::stoi(item.substr(0, eq))] = item.substr(eq + 1);
                }
                p = q == std::string::npos ? rs.size() : q + 1;
            }
        }
        const bool rows_f16 = env_int("CASCADE_NET_F16", 0) != 0;

        for (size_t i = 0; i + 1 < bounds.size(); ++i) {
            stage s;
            s.il_begin = bounds[i];
            s.il_end   = bounds[i + 1];
            if (remote.count((int) i)) {
                if (i == 0 || i + 2 == bounds.size()) {
                    LOG_ERR("cascade-serve: stage %zu cannot be remote, only a middle stage can\n", i);
                    return false;
                }
                s.rem = std::make_shared<cnet::remote_stage>();
                s.rem->f16 = rows_f16;
                // the stage server may still be loading (CASCADE_REMOTE_WAIT seconds); it resizes its window to ours
                if (!s.rem->connect(remote[(int) i], cp.n_ctx, env_int("CASCADE_REMOTE_WAIT", 900))) {
                    LOG_ERR("cascade-serve: cannot reach the stage server at %s\n", remote[(int) i].c_str());
                    return false;
                }
                if (s.rem->n_hc != n_hc || s.rem->il_begin != s.il_begin || s.rem->il_end != s.il_end || s.rem->n_ctx < cp.n_ctx) {
                    LOG_ERR("cascade-serve: the stage server at %s has layers [%d, %d), n_hc %d, n_ctx %u; this stage needs [%d, %d), n_hc %d, n_ctx %u\n",
                            remote[(int) i].c_str(), s.rem->il_begin, s.rem->il_end, s.rem->n_hc, s.rem->n_ctx, s.il_begin, s.il_end, n_hc, cp.n_ctx);
                    return false;
                }
                st.push_back(s);
                LOG_INF("cascade-serve: stage %zu = layers [%d, %d) on %s%s\n", i, s.il_begin, s.il_end, remote[(int) i].c_str(),
                        rows_f16 ? " (f16 rows)" : "");
                continue;
            }
            llama_context_params c = cp;
            c.cascade_il_begin = s.il_begin;
            c.cascade_il_end   = s.il_end;
            c.cascade_out_topk = i + 2 == bounds.size() ? out_k : 0;
            // n_rs_seq 0 crashed on the first request (the batch reached a stage in a different split); every
            // tested configuration has at least 2
            c.n_rs_seq = std::max(n_draft, 2);
            s.ctx = llama_init_from_model(model, c);
            if (!s.ctx) {
                LOG_ERR("cascade-serve: failed to create stage [%d, %d)\n", s.il_begin, s.il_end);
                return false;
            }
            st.push_back(s);
            LOG_INF("cascade-serve: stage %zu = layers [%d, %d)\n", i, s.il_begin, s.il_end < 0 ? n_layer : s.il_end);
        }
        last = st.back().ctx;
        n_ctx = llama_n_ctx(last);
        ck_every = std::max(n_ubatch, env_int("CASCADE_CKPT_EVERY", 16384));
        ck_max   = std::max(0, env_int("CASCADE_CKPT_MAX", 16));

        if (n_draft > 0) {
            llama_set_embeddings_nextn(last, true, /*masked*/ false);
            llama_context_params c = cp;
            c.ctx_type   = LLAMA_CONTEXT_TYPE_MTP;
            c.n_seq_max  = 1;
            c.kv_unified = false;
            c.n_rs_seq   = 0;
            // drafts are picked from the same top list as the target's; greedy min-p needs the whole row
            draft_k      = spec_min_p > 0.0f ? 0 : out_k;
            c.cascade_out_topk = draft_k;
            c.n_ubatch   = std::min<uint32_t>(c.n_ubatch, (uint32_t) env_int("CASCADE_MTP_UBATCH", 64)); // its compute buffer must fit next to the last stage at 262K
            // the draft head may score only the first K token ids (cheaper per draft). How much that costs in kept drafts
            // depends on the model's draft head, so the tuner measures it per model and passes --cascade-draft-vocab.
            // Without it: 65536 for Qwen4, the model this was tuned on; the full vocabulary for every other model.
            char arch[64] = {0};
            llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
            const int dv = env_int("CASCADE_DRAFT_VOCAB", std::string(arch) == "qwen4exp" ? 65536 : 0);
            cascade_setenv("CASCADE_DRAFT_VOCAB", std::to_string(dv).c_str());
            m.ctx = llama_init_from_model(model, c);
            if (!m.ctx) {
                LOG_ERR("cascade-serve: failed to create the MTP context\n");
                return false;
            }
            llama_set_embeddings_nextn(m.ctx, true, /*masked*/ true);
            m.n_embd = n_hc;
            m.zero.assign(n_hc, 0.0f);
            n_vd = dv > 0 ? std::min(dv, n_vocab) : n_vocab;
        }

        const auto im = common_tokenize(vocab, "<|im_start|>", false, true);
        if (im.size() == 1) {
            tok_im_start = im[0];
        }
        LOG_INF("cascade-serve: n_ctx %u, n_ubatch %d, MTP drafts %d (min_p %.2f, cost-aware %d, draft vocab %d, speculative sampling %d), gpu top-k %d\n",
                n_ctx, n_ubatch, n_draft, spec_min_p, spec_cost, n_vd, spec_sample, out_k);
        return true;
    }

    void clear() {
        for (auto & s : st) {
            stage_clear(s);
        }
        if (m.ctx) {
            llama_memory_clear(llama_get_memory(m.ctx), true);
        }
        mem.clear();
        h_last.clear();
        ck.clear();
    }

    // put the memory at the longest usable prefix of prompt, return its length
    size_t prepare(const std::vector<llama_token> & prompt) {
        const size_t L = prompt.size();
        size_t lcp = 0;
        while (lcp < mem.size() && lcp < L && mem[lcp] == prompt[lcp]) {
            lcp++;
        }
        if (lcp > 0 && lcp == mem.size() && lcp < L) {
            return lcp;
        }
        int best = -1;
        for (int i = 0; i < (int) ck.size(); ++i) {
            if (ck[i].pos > 0 && (size_t) ck[i].pos <= std::min(lcp, L - 1) && (best < 0 || ck[i].pos > ck[best].pos)) {
                best = i;
            }
        }
        if (best >= 0) {
            const llama_pos p0 = ck[best].pos;
            bool ok = true;
            for (size_t i = 0; i < st.size() && ok; ++i) {
                const auto & b = ck[best].rs[i];
                ok = stage_kv_rm(st[i], p0) && stage_state_set(st[i], b);
            }
            if (ok && m.ctx) {
                ok = llama_memory_seq_rm(llama_get_memory(m.ctx), 0, p0, -1);
            }
            if (ok) {
                mem.resize(p0);
                h_last = ck[best].h;
                ck.erase(std::remove_if(ck.begin(), ck.end(), [&](const ckpt & c) { return c.pos > p0; }), ck.end());
                LOG_INF("cascade-serve: prompt cache: restored the checkpoint at %d of %zu common tokens\n", p0, lcp);
                return p0;
            }
            LOG_WRN("cascade-serve: checkpoint restore at %d failed, clearing the cache\n", p0);
        }
        clear();
        return 0;
    }

    // keep the newest checkpoint and, when full, drop the one whose loss leaves the smallest gap
    void add_ckpt(ckpt && c) {
        ck.erase(std::remove_if(ck.begin(), ck.end(), [&](const ckpt & o) { return o.pos == c.pos; }), ck.end());
        ck.push_back(std::move(c));
        std::sort(ck.begin(), ck.end(), [](const ckpt & a, const ckpt & b) { return a.pos < b.pos; });
        while (ck.size() > (size_t) ck_max + 2) {
            size_t drop = 0;
            llama_pos gap = std::numeric_limits<llama_pos>::max();
            for (size_t i = 0; i + 1 < ck.size(); ++i) {
                const llama_pos g = ck[i + 1].pos - (i > 0 ? ck[i - 1].pos : 0);
                if (g < gap) {
                    gap  = g;
                    drop = i;
                }
            }
            ck.erase(ck.begin() + drop);
        }
    }

    void save_ckpt(llama_pos pos, const std::vector<float> & h) {
        ckpt c;
        c.pos = pos;
        c.h   = h;
        for (auto & s : st) {
            c.rs.push_back(stage_state_get(s));
        }
        add_ckpt(std::move(c));
    }

    // run prompt[a, L) through the stages (pipelined) and the MTP head, saving checkpoints on the way
    bool prefill(const std::vector<llama_token> & prompt, size_t a) {
        const size_t L = prompt.size();
        std::vector<size_t> cuts;
        if (tok_im_start != LLAMA_TOKEN_NULL) {
            for (size_t i = L - 1; i > a; --i) {
                if (prompt[i] == tok_im_start) {
                    if (i + 1 < L) {
                        cuts.push_back(i);
                    }
                    break;
                }
            }
        }
        if (L - 1 > a && (cuts.empty() || cuts.back() != L - 1)) {
            cuts.push_back(L - 1);
        }
        cuts.push_back(L);

        std::vector<float> h_prev = a > 0 && !h_last.empty() ? h_last : m.zero;
        size_t from = a;
        for (size_t c : cuts) {
            if (c <= from) {
                continue;
            }
            std::vector<llama_token> seg(prompt.begin() + from, prompt.begin() + c);
            const size_t base = from;
            std::function<bool(size_t, int)> feed = nullptr;
            if (m.ctx) {
                feed = [&](size_t off, int n) {
                    const float * h = llama_get_embeddings_nextn(last);
                    if (!h) {
                        LOG_ERR("cascade-serve: the last stage has no hidden rows\n");
                        return false;
                    }
                    std::vector<llama_token> tk(seg.begin() + off, seg.begin() + off + n);
                    std::vector<const float *> hp(n);
                    hp[0] = h_prev.data();
                    for (int i = 1; i < n; ++i) {
                        hp[i] = h + (size_t) (i - 1)*n_hc;
                    }
                    const bool ok = mtp_feed(m, tk, (llama_pos) (base + off), hp, false);
                    h_prev.assign(h + (size_t) (n - 1)*n_hc, h + (size_t) n*n_hc);
                    return ok;
                };
            }
            // a checkpoint at each chunk end that crosses a multiple of ck_every, saved by every stage right after
            // that chunk, so the pipeline never waits for it
            std::vector<ckpt> pend;
            std::vector<int>  pend_at((seg.size() + n_ubatch - 1)/n_ubatch, -1);
            if (ck_max > 0) {
                for (size_t c = 0; c < pend_at.size(); ++c) {
                    const size_t end = std::min(seg.size(), (c + 1)*n_ubatch);
                    const size_t a1  = base + end, a0 = base + c*n_ubatch;
                    if (end < seg.size() && a1/ck_every > a0/ck_every) {
                        pend_at[c] = (int) pend.size();
                        pend.emplace_back();
                        pend.back().pos = (llama_pos) a1;
                        pend.back().rs.resize(st.size());
                    }
                }
            }
            std::function<void(int, size_t)> on_chunk = nullptr;
            if (!pend.empty()) {
                on_chunk = [&](int s, size_t end) {
                    const int i = pend_at[(end - 1)/n_ubatch];
                    if (i < 0) {
                        return;
                    }
                    pend[i].rs[s] = stage_state_get(st[s]);
                    if (s + 1 == (int) st.size()) {
                        const float * h = m.ctx ? llama_get_embeddings_nextn(last) : nullptr;
                        const int n = (int) (end - ((end - 1)/n_ubatch)*n_ubatch);
                        pend[i].h = h ? std::vector<float>(h + (size_t) (n - 1)*n_hc, h + (size_t) n*n_hc) : m.zero;
                    }
                };
            }
            std::function<bool(int, size_t)> want_state = nullptr;
            if (!pend.empty()) {
                want_state = [&](int, size_t end) { return pend_at[(end - 1)/n_ubatch] >= 0; };
            }
            if (!pipe_decode(st, seg, (llama_pos) from, n_ubatch, n_hc, feed, on_chunk, want_state)) {
                return false;
            }
            for (auto & c : pend) {
                add_ckpt(std::move(c));
            }
            from = c;
            if (c < L) {
                save_ckpt((llama_pos) c, h_prev);
            }
        }
        mem = prompt;
        h_last = h_prev;
        return true;
    }

    // one request: on_tok gets each new token in order and returns false to stop
    bool generate(const std::vector<llama_token> & prompt, picker & pick, int n_max,
            const std::function<bool(llama_token)> & on_tok, gen_stats & gs) {
        const auto t0 = clk::now();
        const size_t L = prompt.size();
        const size_t a = prepare(prompt);
        gs.n_prompt = (int) L;
        gs.n_cache  = (int) a;
        if (!prefill(prompt, a)) {
            clear();
            return false;
        }
        gs.ms_prompt = ms_since(t0);

        auto pick_row = [&](int i) {
            const float * row = llama_get_logits_ith(last, i);
            return out_k > 0 ? pick.from_topk(row, out_k) : pick(row, n_vocab);
        };
        std::vector<llama_token> seq = prompt; // prompt and generated tokens, index = position
        bool go = true;
        auto emit = [&](llama_token t) {
            if (!go) {
                return;
            }
            gs.n_gen++;
            if (llama_vocab_is_eog(vocab, t) || !on_tok(t) || (n_max >= 0 && gs.n_gen >= n_max) || g_stop) {
                go = false;
            }
        };

        const auto tg = clk::now();
        // per-stage time during generation; for a remote stage the wall time splits into its compute and the rest
        // (network, serialization)
        std::vector<double> ms0;
        for (auto & s : st) {
            ms0.push_back(s.ms);
            ms0.push_back(s.rem ? s.rem->ms_remote : 0.0);
        }
        auto timing = [&]() {
            const double steps = std::max(1, gs.n_steps > 0 ? gs.n_steps : gs.n_gen);
            std::string t = "ms/step:";
            double sum = 0;
            for (size_t i = 0; i < st.size(); ++i) {
                const double w = st[i].ms - ms0[2*i];
                sum += w;
                char b[128];
                if (st[i].rem) {
                    const double c = st[i].rem->ms_remote - ms0[2*i + 1];
                    snprintf(b, sizeof(b), " s%zu %.2f (remote compute %.2f, net %.2f)", i, w/steps, c/steps, (w - c)/steps);
                } else {
                    snprintf(b, sizeof(b), " s%zu %.2f", i, w/steps);
                }
                t += b;
            }
            char b[96];
            snprintf(b, sizeof(b), " other %.2f (draft, sampling)", std::max(0.0, ms_since(tg) - sum)/steps);
            // linked stages only queue their work: the last local stage's time holds the waits for the ones before it
            return t + b + (g_hc_dev_used ? " [stages overlapped: CASCADE_HC_DEV=0 for compute per stage]" : "");
        };
        llama_token x = pick_row(-1);
        llama_pos p = (llama_pos) L;
        seq.push_back(x);
        emit(x);

        if (n_draft == 0) {
            while (go && p + 1 < (llama_pos) n_ctx) {
                if (!chain_decode(st, {x}, p, n_ubatch, n_hc)) {
                    clear();
                    return false;
                }
                p++;
                x = pick_row(-1);
                seq.push_back(x);
                emit(x);
            }
            gs.ctx_full = go;
            mem.assign(seq.begin(), seq.begin() + p);
            h_last.clear();
            gs.ms_gen = ms_since(tg);
            gs.timing = timing();
            return true;
        }

        // MTP: entries known to be right, fed to the MTP head at the start of the next draft
        std::vector<llama_token> pend_tok = {x};
        std::vector<std::vector<float>> pend_h = {h_last};
        llama_pos pend_pos = p;

        std::vector<double> est_acc(n_draft, 0.7);
        std::vector<double> est_verify(n_draft + 1, -1.0);
        double est_draft = -1.0;
        const auto ema = [](double & v, double x) { v = v < 0 ? x : 0.85*v + 0.15*x; };
        const auto choose_k = [&](int step) {
            if (!spec_cost) {
                return n_draft;
            }
            for (int k = 0; k <= n_draft; ++k) {
                if (est_verify[k] < 0) {
                    return k;
                }
            }
            if (step % 16 == 0) {
                return n_draft;
            }
            int best = 0;
            double best_rate = 0, expect = 1, run = 1;
            for (int k = 0; k <= n_draft; ++k) {
                if (k > 0) {
                    run *= est_acc[k - 1];
                    expect += run;
                }
                const double ms = est_verify[k] + k*est_draft;
                if (ms > 0 && expect/ms > best_rate) {
                    best_rate = expect/ms;
                    best = k;
                }
            }
            return best;
        };

        while (go && p + n_draft + 1 < (llama_pos) n_ctx) {
            auto t1 = clk::now();
            std::vector<llama_token> d;
            std::vector<std::vector<std::pair<int, double>>> qd; // draft distributions (speculative sampling)
            const bool ssamp = spec_sample && pick.temp > 0.0f;
            const int k_step = choose_k(gs.n_steps);
            if (k_step > 0) {
                std::vector<const float *> hp;
                for (auto & h : pend_h) {
                    hp.push_back(h.data());
                }
                if (!mtp_feed(m, pend_tok, pend_pos, hp, true)) {
                    clear();
                    return false;
                }
                pend_tok.clear();
                pend_h.clear();
                for (int k = 0; k < k_step; ++k) {
                    const float * lg = llama_get_logits_ith(m.ctx, -1);
                    llama_token t;
                    if (ssamp) {
                        qd.push_back(pick.probs(draft_k > 0 ? pick.top_of_topk(lg, draft_k) : pick.top_of(lg, n_vd)));
                        t = pick.sample(qd.back());
                    } else if (draft_k > 0) {
                        t = argmax_topk(lg, draft_k);
                    } else {
                        t = argmax(lg, n_vd);
                    }
                    d.push_back(t);
                    if (k + 1 == k_step) {
                        break;
                    }
                    if (ssamp && spec_min_p > 0.0f) {
                        double q = 0;
                        for (const auto & e : qd.back()) {
                            q = e.first == t ? e.second : q;
                        }
                        if (q < spec_min_p) {
                            break;
                        }
                    } else if (spec_min_p > 0.0f) {
                        double sum = 0;
                        for (int j = 0; j < n_vd; ++j) {
                            sum += std::exp((double) (lg[j] - lg[t]));
                        }
                        if (1.0/sum < spec_min_p) {
                            break;
                        }
                    }
                    std::vector<float> hr(llama_get_embeddings_nextn_ith(m.ctx, -1), llama_get_embeddings_nextn_ith(m.ctx, -1) + n_hc);
                    if (!mtp_feed(m, {t}, p + 1 + k, {hr.data()}, true)) {
                        clear();
                        return false;
                    }
                }
                // drop the entries built on the MTP head's own rows, they are redone with target rows
                llama_memory_seq_rm(llama_get_memory(m.ctx), 0, p + 1, -1);
                ema(est_draft, ms_since(t1)/d.size());
            }

            t1 = clk::now();
            std::vector<llama_token> vt = {x};
            vt.insert(vt.end(), d.begin(), d.end());
            if (!chain_decode(st, vt, p, n_ubatch, n_hc, /*all_out*/ true)) {
                clear();
                return false;
            }
            ema(est_verify[d.size()], ms_since(t1));

            int n_acc = 0;
            llama_token bonus = -1;
            const int n_d = (int) d.size();
            for (int i = 0; i <= n_d; ++i) {
                if (ssamp) {
                    const float * row = llama_get_logits_ith(last, i);
                    const auto P = pick.probs(out_k > 0 ? pick.top_of_topk(row, out_k) : pick.top_of(row, n_vocab));
                    if (i == n_d) {
                        bonus = pick.sample(P);
                        break;
                    }
                    int r = -1;
                    if (spec_accept(pick, P, qd[i], d[i], r)) {
                        n_acc++;
                        continue;
                    }
                    bonus = r;
                    break;
                }
                const llama_token t = pick_row(i);
                if (i < n_d && t == d[i]) {
                    n_acc++;
                    continue;
                }
                bonus = t;
                break;
            }
            for (int i = 0; i < n_d && i <= n_acc && i < n_draft; ++i) {
                est_acc[i] = 0.9*est_acc[i] + 0.1*(i < n_acc ? 1.0 : 0.0);
            }
            gs.n_draft += n_d;
            gs.n_acc   += n_acc;
            gs.n_steps++;

            if (pend_tok.empty()) {
                pend_pos = p + 1;
            }
            for (int i = 0; i <= n_acc; ++i) {
                pend_tok.push_back(i < n_acc ? d[i] : bonus);
                const float * h = llama_get_embeddings_nextn_ith(last, i);
                pend_h.emplace_back(h, h + n_hc);
            }
            if (n_acc < n_d) {
                for (auto & s : st) {
                    if (!stage_seq_rm(s, p + n_acc + 1)) {
                        LOG_ERR("cascade-serve: stage [%d, %d) could not roll back to pos %d\n", s.il_begin, s.il_end, p + n_acc + 1);
                        clear();
                        return false;
                    }
                }
            }
            for (int i = 0; i < n_acc; ++i) {
                seq.push_back(d[i]);
                emit(d[i]);
            }
            seq.push_back(bonus);
            emit(bonus);
            x = bonus;
            p += n_acc + 1;
        }
        gs.ctx_full = go;

        // the stages hold positions [0, p); bring the MTP head to the same point
        const int n_feed = p - pend_pos;
        if (n_feed > 0) {
            std::vector<llama_token> tk(pend_tok.begin(), pend_tok.begin() + n_feed);
            std::vector<const float *> hp;
            for (int i = 0; i < n_feed; ++i) {
                hp.push_back(pend_h[i].data());
            }
            if (!mtp_feed(m, tk, pend_pos, hp, false)) {
                clear();
                return false;
            }
        }
        mem.assign(seq.begin(), seq.begin() + p);
        h_last = pend_h[p - pend_pos];
        gs.ms_gen = ms_since(tg);
        gs.timing = timing();
        return true;
    }
};

// keep from text the bytes that cannot be the start of a stop string still being written
static size_t stop_safe_len(const std::string & text, const std::vector<std::string> & stops) {
    size_t keep = text.size();
    for (const auto & s : stops) {
        for (size_t n = std::min(s.size() - 1, text.size()); n > 0; --n) {
            if (text.compare(text.size() - n, n, s, 0, n) == 0) {
                keep = std::min(keep, text.size() - n);
                break;
            }
        }
    }
    return keep;
}

static json error_json(int code, const std::string & msg, const char * type) {
    return json{{"error", json{{"code", code}, {"message", msg}, {"type", type}}}};
}

static json timings_json(const gen_stats & gs) {
    const int n_new = gs.n_prompt - gs.n_cache;
    return json{
        {"cache_n", gs.n_cache},
        {"prompt_n", n_new},
        {"prompt_ms", gs.ms_prompt},
        {"prompt_per_token_ms", n_new > 0 ? gs.ms_prompt/n_new : 0.0},
        {"prompt_per_second", gs.ms_prompt > 0 ? 1000.0*n_new/gs.ms_prompt : 0.0},
        {"predicted_n", gs.n_gen},
        {"predicted_ms", gs.ms_gen},
        {"predicted_per_token_ms", gs.n_gen > 0 ? gs.ms_gen/gs.n_gen : 0.0},
        {"predicted_per_second", gs.ms_gen > 0 ? 1000.0*gs.n_gen/gs.ms_gen : 0.0},
        {"draft_n", gs.n_draft},
        {"draft_n_accepted", gs.n_acc},
    };
}

static json usage_json(const gen_stats & gs) {
    return json{
        {"completion_tokens", gs.n_gen},
        {"prompt_tokens", gs.n_prompt},
        {"total_tokens", gs.n_prompt + gs.n_gen},
        {"prompt_tokens_details", json{{"cached_tokens", gs.n_cache}}},
    };
}

int cascade_stage_main(int argc, char ** argv);
int cascade_run_main(int argc, char ** argv);
int cascade_probe_main(int argc, char ** argv);

// the token that opens a chat turn in this model's template (<|im_start|>, <|start_header_id|>, <start_of_turn>, ...):
// render a chat with and without one more user turn, the first control token of the added text opens it
static llama_token chat_turn_token(const common_chat_templates * tmpls, const llama_vocab * vocab, bool jinja) {
    common_chat_templates_inputs in;
    in.use_jinja             = jinja;
    in.add_generation_prompt = false;
    common_chat_msg u1, a1, u2;
    u1.role = "user";      u1.content = "Hello there";
    a1.role = "assistant"; a1.content = "Hi, how can I help?";
    u2.role = "user";      u2.content = "Tell me more";
    try {
        in.messages = { u1, a1 };
        const std::string a = common_chat_templates_apply(tmpls, in).prompt.str();
        in.messages.push_back(u2);
        const std::string b = common_chat_templates_apply(tmpls, in).prompt.str();
        if (b.size() <= a.size() || b.compare(0, a.size(), a) != 0) {
            return LLAMA_TOKEN_NULL; // the template rewrites earlier turns: no stable cut point
        }
        for (llama_token t : common_tokenize(vocab, b.substr(a.size()), false, true)) {
            if (llama_vocab_is_control(vocab, t)) {
                return t;
            }
        }
    } catch (const std::exception &) {
    }
    return LLAMA_TOKEN_NULL;
}

int main(int argc, char ** argv) {
    // one binary: --cascade-stage runs the remote stage server, --cascade-run the test harness, --cascade-probe the
    // per-card layer timing for the layout planner
    if (argc > 1 && (strcmp(argv[1], "--cascade-stage") == 0 || strcmp(argv[1], "--cascade-run") == 0 ||
                     strcmp(argv[1], "--cascade-probe") == 0)) {
        const std::string mode = argv[1];
        std::vector<char *> args(argv, argv + argc);
        args.erase(args.begin() + 1);
        args.push_back(nullptr);
        if (mode == "--cascade-stage") {
            return cascade_stage_main(argc - 1, args.data());
        }
        return mode == "--cascade-probe" ? cascade_probe_main(argc - 1, args.data()) : cascade_run_main(argc - 1, args.data());
    }
    common_params params;
    common_init();
    cascade_args cargs(argc, argv);
    if (!cargs.ok || !common_params_parse(cargs.argc(), cargs.argv(), params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    llama_backend_init();
    llama_numa_init(params.numa);

    // MTP drafting comes from --spec-type draft-mtp; this engine drafts itself, common must not build a draft context
    int n_draft = 0;
    for (auto t : params.speculative.types) {
        if (t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP) {
            n_draft = std::max(1, params.speculative.draft.n_max);
        }
    }
    n_draft = env_int("CASCADE_MTP", n_draft);
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
    // always load the MTP weights: the stage graphs without them are untested (MTP off crashed on the first request)
    params.load_mtp = n_draft > 0 || env_int("CASCADE_LOAD_MTP", 1) != 0;
    if (!getenv("CASCADE_PLE_HOST")) {
        cascade_setenv("CASCADE_PLE_HOST", "1");
    }

    // stages follow the devices: without -ts use the layout proven on this box
    bool ts_set = false;
    for (float v : params.tensor_split) {
        ts_set = ts_set || v != 0.0f;
    }
    if (!ts_set) {
        size_t n_gpu = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            n_gpu += ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU;
        }
        if (!params.devices.empty()) {
            n_gpu = 0;
            for (auto * d : params.devices) {
                n_gpu += d != nullptr;
            }
        }
        // a q4_0 cache frees about 0.5 GB per card, enough for two more layers on the fastest card (CUDA0)
        const bool kv_q4 = params.cache_type_k == GGML_TYPE_Q4_0 && params.cache_type_v == GGML_TYPE_Q4_0;
        // the 3-card default was measured on Qwen4-35B-A3B; other models start from llama.cpp's free-memory split
        std::string arch;
        if (gguf_context * g = gguf_init_from_file(params.model.path.c_str(), { /*no_alloc*/ true, /*ctx*/ nullptr })) {
            const int64_t k = gguf_find_key(g, "general.architecture");
            arch = k >= 0 ? gguf_get_val_str(g, k) : "";
            gguf_free(g);
        }
        std::string ts = getenv("CASCADE_TS") ? getenv("CASCADE_TS") :
            (n_gpu == 3 && arch == "qwen4exp" ? (kv_q4 ? "17,13,12" : "15,13,14") : "");
        size_t i = 0, p = 0;
        while (p < ts.size() && i < 128) {
            size_t q = ts.find(',', p);
            params.tensor_split[i++] = std::stof(ts.substr(p, q == std::string::npos ? std::string::npos : q - p));
            p = q == std::string::npos ? ts.size() : q + 1;
        }
        if (!ts.empty()) {
            LOG_INF("cascade-serve: tensor split %s\n", ts.c_str());
        }
    }

    httplib::Server svr;
    g_svr = &svr;
    svr.set_read_timeout(params.timeout_read);
    svr.set_write_timeout(params.timeout_write);

    std::unique_ptr<common_init_result> init;
    std::unique_ptr<engine> eng;
    server_chat_params chat_opt;
    std::string model_name;
    std::mutex eng_mtx;
    std::vector<std::string> api_keys = params.api_keys;

    {
        model_name = params.model_alias.empty() ? params.model.path : *params.model_alias.begin();
        const size_t slash = model_name.find_last_of('/');
        if (params.model_alias.empty() && slash != std::string::npos) {
            model_name = model_name.substr(slash + 1);
        }
    }

    std::thread loader([&]() {
        const auto t_load = clk::now();
        auto ir = common_init_from_params(params, /*model_only*/ true);
        llama_model * model = ir->model();
        if (!model) {
            LOG_ERR("cascade-serve: failed to load the model\n");
            std::exit(1);
        }
        auto e = std::make_unique<engine>(params);
        if (!e->init(model, n_draft)) {
            std::exit(1);
        }
        try {
            auto tmpls = common_chat_templates_init(model, params.chat_template);
            const bool thinking = params.use_jinja && common_chat_templates_support_enable_thinking(tmpls.get());
            chat_opt.use_jinja            = params.use_jinja;
            chat_opt.prefill_assistant    = params.prefill_assistant;
            chat_opt.reasoning_format     = params.reasoning_format;
            chat_opt.chat_template_kwargs = params.default_template_kwargs;
            const llama_token turn = chat_turn_token(tmpls.get(), e->vocab, params.use_jinja);
            if (turn != LLAMA_TOKEN_NULL) {
                e->tok_im_start = turn;
            }
            LOG_INF("cascade-serve: chat turn token %d (%s): the last turn of a prompt gets its own checkpoint\n", e->tok_im_start,
                    e->tok_im_start == LLAMA_TOKEN_NULL ? "none found" : common_token_to_piece(e->vocab, e->tok_im_start, true).c_str());
            chat_opt.tmpls                = std::move(tmpls);
            chat_opt.allow_image = chat_opt.allow_audio = chat_opt.allow_video = false;
            chat_opt.enable_thinking      = params.enable_reasoning != 0 && thinking;
            chat_opt.reasoning_budget     = params.sampling.reasoning_budget_tokens;
            chat_opt.reasoning_budget_message = params.sampling.reasoning_budget_message;
            chat_opt.force_pure_content   = params.force_pure_content_parser;
            chat_opt.json_schema          = params.sampling.json_schema;
        } catch (const std::exception & ex) {
            LOG_ERR("cascade-serve: chat template error: %s\n", ex.what());
            std::exit(1);
        }
        // warm up: the first request otherwise pays for the CUDA/cuBLAS setup of every batch shape (8.8 s seen)
        if (env_int("CASCADE_WARMUP", 1) != 0) {
            const auto t_w = clk::now();
            std::string text;
            for (int i = 0; i < 40; ++i) {
                text += "The engine warms up every batch shape once before the first request. ";
            }
            const auto toks = common_tokenize(e->vocab, text, true, false);
            picker pw(1.0f, 20, 0.95f, 1);
            gen_stats gw;
            e->generate(toks, pw, 8, [](llama_token) { return true; }, gw);
            e->clear();
            LOG_INF("cascade-serve: warm-up %zu prompt tokens and %d generated in %.0f ms\n", toks.size(), gw.n_gen, ms_since(t_w));
        }
        init = std::move(ir);
        eng  = std::move(e);
        LOG_INF("cascade-serve: model loaded in %.0f s, ready\n", ms_since(t_load)/1000.0);
        g_ready = true;
    });

    auto send_json = [](httplib::Response & res, const json & j, int status = 200) {
        res.status = status;
        res.set_content(j.dump(), "application/json; charset=utf-8");
    };

    svr.set_pre_routing_handler([&](const httplib::Request & req, httplib::Response & res) {
        res.set_header("Access-Control-Allow-Origin", req.get_header_value("Origin").empty() ? "*" : req.get_header_value("Origin"));
        if (req.method == "OPTIONS") {
            res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
            res.set_header("Access-Control-Allow-Headers", "*");
            res.status = 200;
            return httplib::Server::HandlerResponse::Handled;
        }
        static const std::set<std::string> pub = {"/health", "/v1/health", "/models", "/v1/models"};
        if (!api_keys.empty() && !pub.count(req.path)) {
            std::string key = req.get_header_value("X-Api-Key");
            const std::string auth = req.get_header_value("Authorization");
            if (auth.rfind("Bearer ", 0) == 0) {
                key = auth.substr(7);
            }
            if (std::find(api_keys.begin(), api_keys.end(), key) == api_keys.end()) {
                send_json(res, error_json(401, "Invalid API Key", "authentication_error"), 401);
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        if (!g_ready && !pub.count(req.path)) {
            send_json(res, error_json(503, "Loading model", "unavailable_error"), 503);
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    auto health = [&](const httplib::Request &, httplib::Response & res) {
        if (!g_ready) {
            send_json(res, error_json(503, "Loading model", "unavailable_error"), 503);
        } else {
            send_json(res, json{{"status", "ok"}});
        }
    };
    svr.Get("/health", health);
    svr.Get("/v1/health", health);

    auto models = [&](const httplib::Request &, httplib::Response & res) {
        json item = json{
            {"id", model_name},
            {"object", "model"},
            {"created", (int64_t) std::time(nullptr)},
            {"owned_by", "llamacpp"},
            {"meta", json{{"n_ctx", g_ready ? (int64_t) eng->n_ctx : (int64_t) params.n_ctx}}},
        };
        send_json(res, json{{"object", "list"}, {"data", json::array({item})},
                            {"models", json::array({json{{"name", model_name}, {"model", model_name}}})}});
    };
    svr.Get("/models", models);
    svr.Get("/v1/models", models);

    svr.Get("/props", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, json{
            {"default_generation_settings", json{{"n_ctx", (int64_t) eng->n_ctx}}},
            {"total_slots", 1},
            {"model_path", params.model.path},
            {"model_alias", model_name},
            {"chat_template", common_chat_templates_source(chat_opt.tmpls.get())},
            {"build_info", std::string(llama_build_info()) + "-cascade"},
        });
    });

    auto chat = [&](const httplib::Request & req, httplib::Response & res) {
        // parse with llama-server's code
        auto sess = std::make_shared<common_chat_session>();
        json lp;
        bool stream = false, include_usage = false;
        try {
            json body = json::parse(req.body);
            stream = json_value(body, "stream", false);
            include_usage = json_value(json_value(body, "stream_options", json::object()), "include_usage", false);
            std::vector<raw_buffer> files;
            lp = oaicompat_chat_params_parse(eng->vocab, body, chat_opt, files, *sess);
            if (!files.empty()) {
                throw std::invalid_argument("images, audio and video are not supported by llama-cascade-server");
            }
        } catch (const std::exception & ex) {
            send_json(res, error_json(400, ex.what(), "invalid_request_error"), 400);
            return;
        }

        auto prompt = std::make_shared<std::vector<llama_token>>(common_tokenize(eng->vocab, lp.at("prompt").get<std::string>(), true, true));
        if (prompt->empty() || prompt->size() + 1 >= eng->n_ctx) {
            send_json(res, error_json(400, "the request exceeds the available context size (" + std::to_string(prompt->size()) +
                " tokens, n_ctx " + std::to_string(eng->n_ctx) + "), try increasing it", "exceed_context_size_error"), 400);
            return;
        }
        if (!sess->grammar().empty() || (lp.contains("grammar") && !lp.at("grammar").is_null()) ||
                (lp.contains("json_schema") && !lp.at("json_schema").is_null())) {
            LOG_DBG("cascade-serve: grammar / json_schema constraints are not applied by this engine\n");
        }

        // sampling
        const auto & sp = params.sampling;
        uint32_t seed = (uint32_t) json_value(lp, "seed", (int64_t) sp.seed);
        if (seed == LLAMA_DEFAULT_SEED) {
            seed = std::random_device{}();
        }
        auto pk = std::make_shared<picker>(json_value(lp, "temperature", sp.temp), json_value(lp, "top_k", sp.top_k),
                                           json_value(lp, "top_p", sp.top_p), seed);
        pk->min_p = json_value(lp, "min_p", sp.min_p);
        if (pk->top_k <= 0) {
            pk->top_k = eng->n_vocab;
        }
        if (eng->out_k > 0 && pk->top_k > eng->out_k) {
            pk->top_k = eng->out_k;
        }
        int n_max = params.n_predict;
        for (const char * k : {"max_tokens", "max_completion_tokens", "n_predict"}) {
            if (lp.contains(k) && lp.at(k).is_number()) {
                n_max = lp.at(k).get<int>();
            }
        }

        std::vector<std::string> stops;
        for (const auto & s : json_value(lp, "stop", json::array())) {
            if (s.is_string() && !s.get<std::string>().empty()) {
                stops.push_back(s.get<std::string>());
            }
        }
        for (const auto & s : sess->additional_stops()) {
            stops.push_back(s);
        }
        common_params_sampling sps = params.sampling;
        sess->apply_sampling(sps);
        const std::set<llama_token> preserved = sps.preserved_tokens;

        const std::string id = gen_chatcmplid();
        const int64_t created = (int64_t) std::time(nullptr);

        // the whole request: generation, stop strings, parsing; emit(json) sends one stream chunk
        auto run = [&eng, &eng_mtx, sess, prompt, pk, n_max, stops, preserved, id, created, model_name, stream, include_usage]
                (const std::function<bool(const json &)> & emit, json * final_out) {
            std::lock_guard<std::mutex> lk(eng_mtx);
            common_chat_input gen_in;
            size_t sent = 0;
            bool stopped_word = false, stopped_eos = false, client_gone = false;
            std::vector<std::string> tc_ids;
            common_chat_msg prev = sess->msg();

            auto chunk = [&](const json & delta, const json & finish) {
                return json{
                    {"choices", json::array({json{{"finish_reason", finish}, {"index", 0}, {"delta", delta}}})},
                    {"created", created}, {"id", id}, {"model", model_name},
                    {"system_fingerprint", std::string(llama_build_info())}, {"object", "chat.completion.chunk"},
                };
            };
            auto push_diffs = [&](const common_chat_msg & cur) {
                if (!stream) {
                    return true;
                }
                for (const auto & d : common_chat_msg_diff::compute_diffs(prev, cur)) {
                    if (!emit(chunk(server_chat_msg_diff_to_json_oaicompat(d), nullptr))) {
                        return false;
                    }
                }
                prev = cur;
                return true;
            };
            if (stream && !emit(chunk(json{{"role", "assistant"}, {"content", nullptr}}, nullptr))) {
                return;
            }

            gen_stats gs;
            const bool ok = eng->generate(*prompt, *pk, n_max, [&](llama_token t) {
                if (llama_vocab_is_eog(eng->vocab, t)) {
                    stopped_eos = true;
                    return false;
                }
                gen_in.append(common_token_to_piece(eng->vocab, t, preserved.count(t) > 0), t);
                const std::string & text = gen_in.text;
                size_t end = text.size();
                for (const auto & s : stops) {
                    const size_t from = sent > s.size() ? sent - s.size() : 0;
                    const size_t at = text.find(s, from);
                    if (at != std::string::npos && at < end) {
                        end = at;
                        stopped_word = true;
                    }
                }
                if (stopped_word) {
                    gen_in.truncate(end);
                    return false;
                }
                if (stream) {
                    size_t safe = std::min(validate_utf8(text), stop_safe_len(text, stops));
                    if (safe > sent) {
                        common_chat_msg cur = sess->feed(gen_in.substr(sent, safe - sent));
                        sent = safe;
                        cur.set_tool_call_ids(tc_ids, gen_tool_call_id);
                        if (!push_diffs(cur)) {
                            client_gone = true;
                            return false;
                        }
                    }
                }
                return true;
            }, gs);
            if (!ok) {
                LOG_ERR("cascade-serve: engine error, the prompt cache was cleared\n");
                if (stream) {
                    emit(error_json(500, "engine error", "server_error"));
                } else {
                    *final_out = error_json(500, "engine error", "server_error");
                }
                return;
            }
            LOG_INF("cascade-serve: request %s: prompt %d tokens (%d cached) %.0f ms, %.1f t/s | gen %d tokens %.1f t/s | drafts %d/%d accepted in %d steps%s\n",
                    id.c_str(), gs.n_prompt, gs.n_cache, gs.ms_prompt, gs.ms_prompt > 0 ? 1000.0*(gs.n_prompt - gs.n_cache)/gs.ms_prompt : 0.0,
                    gs.n_gen, gs.ms_gen > 0 ? 1000.0*gs.n_gen/gs.ms_gen : 0.0, gs.n_acc, gs.n_draft, gs.n_steps, client_gone ? " (client gone)" : "");
            if (!gs.timing.empty()) {
                LOG_INF("cascade-serve: request %s: %s\n", id.c_str(), gs.timing.c_str());
            }
            if (client_gone) {
                return;
            }
            common_chat_msg msg = sess->finish(sent < gen_in.size() ? gen_in.substr(sent) : common_chat_input());
            msg.set_tool_call_ids(tc_ids, gen_tool_call_id);
            const std::string finish = (stopped_word || stopped_eos) ? (msg.tool_calls.empty() ? "stop" : "tool_calls") : "length";
            if (stream) {
                if (!push_diffs(msg)) {
                    return;
                }
                json last = chunk(json::object(), finish);
                if (include_usage) {
                    emit(last);
                    last = json{
                        {"choices", json::array()}, {"created", created}, {"id", id}, {"model", model_name},
                        {"system_fingerprint", std::string(llama_build_info())}, {"object", "chat.completion.chunk"},
                        {"usage", usage_json(gs)},
                    };
                }
                last["timings"] = timings_json(gs);
                emit(last);
            } else {
                *final_out = json{
                    {"choices", json::array({json{{"finish_reason", finish}, {"index", 0}, {"message", msg.to_json_oaicompat()}}})},
                    {"created", created}, {"model", model_name}, {"system_fingerprint", std::string(llama_build_info())},
                    {"object", "chat.completion"}, {"usage", usage_json(gs)}, {"id", id}, {"timings", timings_json(gs)},
                };
            }
        };

        if (!stream) {
            json out;
            run([](const json &) { return true; }, &out);
            send_json(res, out, out.contains("error") ? 500 : 200);
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [run](size_t, httplib::DataSink & sink) {
            run([&](const json & j) {
                const std::string s = "data: " + j.dump() + "\n\n";
                return sink.write(s.data(), s.size());
            }, nullptr);
            const std::string done = "data: [DONE]\n\n";
            sink.write(done.data(), done.size());
            sink.done();
            return true;
        });
    };
    svr.Post("/v1/chat/completions", chat);
    svr.Post("/chat/completions", chat);

    std::signal(SIGINT,  [](int) { g_stop = true; if (g_svr) g_svr->stop(); });
    std::signal(SIGTERM, [](int) { g_stop = true; if (g_svr) g_svr->stop(); });

    const std::string host = params.hostnames.empty() ? "127.0.0.1" : params.hostnames[0];
    LOG_INF("cascade-serve: listening on %s:%d\n", host.c_str(), params.port);
    if (!svr.listen(host, params.port)) {
        LOG_ERR("cascade-serve: cannot listen on %s:%d\n", host.c_str(), params.port);
        std::exit(1);
    }
    g_stop = true;
    loader.join();
    {
        std::lock_guard<std::mutex> lk(eng_mtx);
        eng.reset();
        init.reset();
    }
    llama_backend_free();
    return 0;
}
