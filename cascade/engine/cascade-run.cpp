// cascade-run: one request through the model split into stage contexts, one per card.
//
// mode chain   : stages run one after the other (same work as stock llama.cpp), output must match the reference
// env:
//   CASCADE_SPLIT=14,28   first layer of each stage after the first
//   CASCADE_REF=1         also run a normal full-model context and compare logits and tokens
//
// usage: llama-cascade-run -m model.gguf [llama.cpp flags] -f prompt.txt -n 64

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;

static double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

struct stage {
    llama_context * ctx = nullptr;
    int il_begin = 0;
    int il_end   = -1;
    double ms    = 0; // time spent in this stage
};

static int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

static bool g_early = false;

// stream rows (last token) at the end of each non-last stage of the last chain_decode, for early-exit guesses
static std::vector<std::vector<float>> g_stage_hc;

// decode tokens [pos0, pos0 + n) through all stages, the last stage outputs logits of the last token
static bool chain_decode(std::vector<stage> & st, const std::vector<llama_token> & toks, llama_pos pos0, int n_ubatch, int32_t n_hc) {
    g_stage_hc.assign(st.size(), {});
    std::vector<float> hc;
    for (size_t off = 0; off < toks.size(); off += n_ubatch) {
        const int n = (int) std::min<size_t>(n_ubatch, toks.size() - off);
        const bool last_chunk = off + n == toks.size();
        for (size_t s = 0; s < st.size(); ++s) {
            const bool last_stage = s + 1 == st.size();
            common_batch batch(st[s].ctx);
            for (int i = 0; i < n; ++i) {
                batch.add(toks[off + i], pos0 + (llama_pos) (off + i), 0, (last_stage || g_early) && last_chunk && i == n - 1);
            }
            if (s > 0) {
                llama_cascade_set_hc(st[s].ctx, hc.data(), n);
            }
            const auto t0 = clk::now();
            if (llama_process(st[s].ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_ERR("cascade: stage %zu decode failed at pos %d (n = %d)\n", s, pos0 + (int) off, n);
                return false;
            }
            if (!last_stage) {
                int32_t n_out = 0;
                const float * out = llama_cascade_get_hc(st[s].ctx, &n_out);
                if (!out || n_out != n) {
                    LOG_ERR("cascade: stage %zu returned %d stream rows, expected %d\n", s, n_out, n);
                    return false;
                }
                hc.assign(out, out + (size_t) n*n_hc);
                g_stage_hc[s].assign(out + (size_t) (n - 1)*n_hc, out + (size_t) n*n_hc);
            } else {
                llama_synchronize(st[s].ctx);
            }
            st[s].ms += ms_since(t0);
        }
    }
    return true;
}

// pipelined prompt: one thread per stage, stage s works on chunk c while stage s+1 works on chunk c-1.
// Each context is used by its own thread only. The result is the same as chain_decode.
static bool pipe_decode(std::vector<stage> & st, const std::vector<llama_token> & toks, llama_pos pos0, int n_ubatch, int32_t n_hc) {
    const int n_st = (int) st.size();
    const int n_chunks = (int) ((toks.size() + n_ubatch - 1)/n_ubatch);
    std::vector<std::vector<std::vector<float>>> out(n_st, std::vector<std::vector<float>>(n_chunks));
    std::vector<int> done(n_st, 0);
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<bool> failed{false};

    std::vector<std::thread> th;
    for (int s = 0; s < n_st; ++s) {
        th.emplace_back([&, s]() {
            const bool last_stage = s + 1 == n_st;
            for (int c = 0; c < n_chunks && !failed; ++c) {
                if (s > 0) {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&] { return done[s - 1] > c || failed; });
                    if (failed) {
                        break;
                    }
                }
                const size_t off = (size_t) c*n_ubatch;
                const int n = (int) std::min<size_t>(n_ubatch, toks.size() - off);
                common_batch batch(st[s].ctx);
                for (int i = 0; i < n; ++i) {
                    batch.add(toks[off + i], pos0 + (llama_pos) (off + i), 0, last_stage && c == n_chunks - 1 && i == n - 1);
                }
                if (s > 0) {
                    llama_cascade_set_hc(st[s].ctx, out[s - 1][c].data(), n);
                    std::vector<float>().swap(out[s - 1][c]);
                }
                const auto t0 = clk::now();
                if (llama_process(st[s].ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    LOG_ERR("cascade: pipe stage %d decode failed at chunk %d\n", s, c);
                    failed = true;
                    cv.notify_all();
                    break;
                }
                if (!last_stage) {
                    int32_t n_out = 0;
                    const float * o = llama_cascade_get_hc(st[s].ctx, &n_out);
                    if (!o || n_out != n) {
                        LOG_ERR("cascade: pipe stage %d returned %d rows, expected %d\n", s, n_out, n);
                        failed = true;
                        cv.notify_all();
                        break;
                    }
                    out[s][c].assign(o, o + (size_t) n*n_hc);
                } else {
                    llama_synchronize(st[s].ctx);
                }
                st[s].ms += ms_since(t0);
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    done[s]++;
                }
                cv.notify_all();
            }
        });
    }
    for (auto & t : th) {
        t.join();
    }
    return !failed;
}

static bool ref_decode(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0, int n_ubatch) {
    for (size_t off = 0; off < toks.size(); off += n_ubatch) {
        const int n = (int) std::min<size_t>(n_ubatch, toks.size() - off);
        common_batch batch(ctx);
        for (int i = 0; i < n; ++i) {
            batch.add(toks[off + i], pos0 + (llama_pos) (off + i), 0, off + n == toks.size() && i == n - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("cascade: reference decode failed at pos %d\n", pos0 + (int) off);
            return false;
        }
    }
    llama_synchronize(ctx);
    return true;
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params, /*model_only*/ true);
    llama_model * model = init->model();
    if (!model) {
        LOG_ERR("cascade: failed to load the model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_hc = llama_cascade_n_hc(model);
    const int n_layer = llama_model_n_layer(model);

    std::vector<int> bounds = {0};
    {
        const char * env = getenv("CASCADE_SPLIT");
        std::string s = env ? env : "14,28";
        size_t p = 0;
        while (p < s.size()) {
            size_t q = s.find(',', p);
            bounds.push_back(std::stoi(s.substr(p, q == std::string::npos ? std::string::npos : q - p)));
            p = q == std::string::npos ? s.size() : q + 1;
        }
        bounds.push_back(-1);
    }

    llama_context_params cp = common_context_params_to_llama(params);
    const int n_ubatch = (int) cp.n_ubatch;

    std::vector<stage> st;
    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        stage s;
        s.il_begin = bounds[i];
        s.il_end   = bounds[i + 1];
        llama_context_params c = cp;
        c.cascade_il_begin = s.il_begin;
        c.cascade_il_end   = s.il_end;
        s.ctx = llama_init_from_model(model, c);
        if (!s.ctx) {
            LOG_ERR("cascade: failed to create stage [%d, %d)\n", s.il_begin, s.il_end);
            return 1;
        }
        st.push_back(s);
        LOG_INF("cascade: stage %zu = layers [%d, %d)\n", i, s.il_begin, s.il_end < 0 ? n_layer : s.il_end);
    }

    // CASCADE_EARLY=1: each non-last stage also outputs logits of the output head applied to its stream
    const bool early = getenv("CASCADE_EARLY") && atoi(getenv("CASCADE_EARLY"));
    g_early = early;
    const int n_bound = (int) bounds.size() - 2; // stage boundaries
    std::vector<int> early_top1(n_bound, 0), early_top4(n_bound, 0);
    int n_early = 0;
    std::vector<std::vector<int>> early_top(n_bound);
    auto early_guess = [&]() {
        for (int b = 0; b < n_bound; ++b) {
            const float * lg = llama_get_logits_ith(st[b].ctx, -1);
            if (!lg) {
                LOG_ERR("cascade: stage %d has no early logits\n", b);
                return false;
            }
            std::vector<int> idx(n_vocab);
            for (int i = 0; i < n_vocab; ++i) idx[i] = i;
            std::partial_sort(idx.begin(), idx.begin() + 4, idx.end(), [&](int x, int y) { return lg[x] > lg[y]; });
            early_top[b].assign(idx.begin(), idx.begin() + 4);
        }
        return true;
    };

    llama_context * ref = nullptr;
    if (getenv("CASCADE_REF") && atoi(getenv("CASCADE_REF"))) {
        ref = llama_init_from_model(model, cp);
        if (!ref) {
            LOG_ERR("cascade: failed to create the reference context\n");
            return 1;
        }
    }

    std::vector<llama_token> prompt = common_tokenize(vocab, params.prompt, true, true);
    if (prompt.empty()) {
        LOG_ERR("cascade: empty prompt\n");
        return 1;
    }
    const int n_gen = params.n_predict > 0 ? params.n_predict : 64;
    LOG_INF("cascade: prompt %zu tokens, generating %d, n_ctx %u, n_ubatch %d, n_hc %d\n", prompt.size(), n_gen, cp.n_ctx, n_ubatch, n_hc);

    // prompt: CASCADE_PIPE=1 reads it twice, first one stage after the other, then pipelined, and compares the two
    const bool pipe = getenv("CASCADE_PIPE") && atoi(getenv("CASCADE_PIPE"));
    double ms_prompt_seq = 0;
    std::vector<float> logits_seq;
    auto t0 = clk::now();
    if (pipe) {
        if (!chain_decode(st, prompt, 0, n_ubatch, n_hc)) {
            return 1;
        }
        ms_prompt_seq = ms_since(t0);
        const float * l = llama_get_logits_ith(st.back().ctx, -1);
        logits_seq.assign(l, l + n_vocab);
        for (auto & s : st) {
            llama_memory_clear(llama_get_memory(s.ctx), true);
            s.ms = 0;
        }
        t0 = clk::now();
        if (!pipe_decode(st, prompt, 0, n_ubatch, n_hc)) {
            return 1;
        }
    } else if (!chain_decode(st, prompt, 0, n_ubatch, n_hc)) {
        return 1;
    }
    const double ms_prompt_chain = ms_since(t0);
    if (pipe) {
        const float * l = llama_get_logits_ith(st.back().ctx, -1);
        double d = 0;
        for (int i = 0; i < n_vocab; ++i) {
            d = std::max(d, (double) std::fabs(l[i] - logits_seq[i]));
        }
        LOG("cascade: prompt %zu tokens: one stage after the other %.1f ms (%.1f t/s), pipelined %.1f ms (%.1f t/s), %.2fx\n",
            prompt.size(), ms_prompt_seq, 1000.0*prompt.size()/ms_prompt_seq, ms_prompt_chain, 1000.0*prompt.size()/ms_prompt_chain, ms_prompt_seq/ms_prompt_chain);
        for (size_t s = 0; s < st.size(); ++s) {
            LOG("cascade: pipelined prompt stage %zu busy %.1f ms of %.1f ms (%.0f%%)\n", s, st[s].ms, ms_prompt_chain, 100.0*st[s].ms/ms_prompt_chain);
        }
        LOG("cascade: CHECK pipelined prompt %s: max logit diff vs one-after-the-other %.5f\n", d == 0 ? "PASS" : (d < 1e-3 ? "PASS (tiny diff)" : "FAIL"), d);
    }
    double ms_prompt_ref = 0;
    if (ref) {
        t0 = clk::now();
        if (!ref_decode(ref, prompt, 0, n_ubatch)) {
            return 1;
        }
        ms_prompt_ref = ms_since(t0);
    }

    int n_mismatch = 0;
    double max_diff = 0;
    auto compare = [&](int step) {
        const float * a = llama_get_logits_ith(st.back().ctx, -1);
        const float * b = llama_get_logits_ith(ref, -1);
        double d = 0;
        for (int i = 0; i < n_vocab; ++i) {
            d = std::max(d, (double) std::fabs(a[i] - b[i]));
        }
        max_diff = std::max(max_diff, d);
        const int ta = argmax(a, n_vocab), tb = argmax(b, n_vocab);
        if (ta != tb) {
            n_mismatch++;
            LOG_WRN("cascade: step %d token differs: chain %d, reference %d (max logit diff %.4f)\n", step, ta, tb, d);
        }
    };
    if (ref) {
        compare(-1);
    }

    // greedy generation, one token per step
    std::vector<llama_token> out;
    llama_pos pos = (llama_pos) prompt.size();
    for (auto & s : st) {
        s.ms = 0;
    }
    double ms_ref = 0;
    t0 = clk::now();
    double ms_chain = 0;
    for (int i = 0; i < n_gen; ++i) {
        const llama_token tok = argmax(llama_get_logits_ith(st.back().ctx, -1), n_vocab);
        out.push_back(tok);
        if (llama_vocab_is_eog(vocab, tok)) {
            break;
        }
        auto t1 = clk::now();
        if (!chain_decode(st, {tok}, pos, n_ubatch, n_hc)) {
            return 1;
        }
        ms_chain += ms_since(t1);
        if (early) {
            if (!early_guess()) {
                return 1;
            }
            const int final_tok = argmax(llama_get_logits_ith(st.back().ctx, -1), n_vocab);
            n_early++;
            for (int b = 0; b < n_bound; ++b) {
                early_top1[b] += early_top[b][0] == final_tok;
                early_top4[b] += std::find(early_top[b].begin(), early_top[b].end(), final_tok) != early_top[b].end();
            }
        }
        if (ref) {
            auto t2 = clk::now();
            if (!ref_decode(ref, {tok}, pos, n_ubatch)) {
                return 1;
            }
            ms_ref += ms_since(t2);
            compare(i);
        }
        pos++;
    }

    std::string text;
    for (auto t : out) {
        text += common_token_to_piece(vocab, t);
    }
    const int n = (int) out.size();
    LOG("\n--- output (%d tokens) ---\n%s\n---\n", n, text.c_str());
    LOG("cascade: prompt %zu tokens: chain %.1f ms (%.1f t/s)", prompt.size(), ms_prompt_chain, 1000.0*prompt.size()/ms_prompt_chain);
    if (ref) {
        LOG(", reference %.1f ms (%.1f t/s)", ms_prompt_ref, 1000.0*prompt.size()/ms_prompt_ref);
    }
    LOG("\ncascade: generation: chain %.2f ms/token (%.1f t/s)", ms_chain/n, 1000.0*n/ms_chain);
    if (ref) {
        LOG(", reference %.2f ms/token (%.1f t/s)", ms_ref/n, 1000.0*n/ms_ref);
    }
    LOG("\n");
    for (size_t s = 0; s < st.size(); ++s) {
        LOG("cascade: stage %zu layers [%d, %d): %.2f ms/token\n", s, st[s].il_begin, st[s].il_end < 0 ? n_layer : st[s].il_end, st[s].ms/n);
    }
    for (int b = 0; b < n_bound && n_early > 0; ++b) {
        LOG("cascade: early exit after layer %d: top-1 matches the final token %.1f%%, top-4 contains it %.1f%% (%d tokens)\n",
            bounds[b + 1], 100.0*early_top1[b]/n_early, 100.0*early_top4[b]/n_early, n_early);
    }
    if (ref) {
        LOG("cascade: CHECK %s: %d of %d tokens differ, max logit diff %.5f\n", n_mismatch == 0 ? "PASS" : "FAIL", n_mismatch, n, max_diff);
    }

    for (auto & s : st) {
        llama_free(s.ctx);
    }
    if (ref) {
        llama_free(ref);
    }
    llama_backend_free();
    return n_mismatch == 0 ? 0 : 2;
}
