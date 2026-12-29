// llama-cascade-server: a drop-in for llama-server on the cascade stage engine.
//
// Takes llama-server's command line. The model is split into one stage context per device, along the layers each
// device holds; prompts run pipelined through the stages, generation can use the model's MTP head (--spec-type
// draft-mtp, --spec-draft-n-max N). Requests are parsed and the output is parsed back into messages by llama-server's
// own code (server-context), so templates, reasoning and tool calls behave the same. A model that cannot be split at
// the device boundaries runs as one stage (llama.cpp's own layer split).
//
// Sampling: the last stage returns the top CASCADE_GPU_TOPK candidates of each row and the picker samples them in
// llama.cpp's default order (top-k, top-p, min-p, temperature). A request that needs more (grammar, json_schema,
// response_format, tool call grammars, penalties, logit_bias, DRY, XTC, typical-p, mirostat, top-n-sigma, top-k above
// the GPU top-k or off, ...) gets the full logits rows and llama.cpp's own sampler, with no drafts.
//
// Slots: --parallel N serves N requests together (one sequence each in a shared context, one decode batch for all
// generating slots and their MTP drafts, prompt chunks between the decode steps); remote stages too.
//
// Prompt cache: the stage memory keeps each slot's last request's tokens. A new request reuses the longest common
// prefix: directly when it extends everything in memory, otherwise from a saved recurrent state checkpoint (the
// DeltaNet state cannot be rolled back far). Checkpoints are saved at the start of the last assistant turn and before
// the last prompt token, which covers regenerate and the next turn of a chat.
//
// Endpoints: /health, /v1/models, /models, /props, /v1/chat/completions, /chat/completions, /v1/messages(/count_tokens). logprobs / top_logprobs /
// n_probs come from the GPU top-k candidates (full rows when the request needs llama.cpp's sampler or more than
// CASCADE_GPU_TOPK of them); logprobs requests do not draft. A request that needs llama.cpp's sampler (a grammar,
// such as the tool-call grammar every request with tools gets, penalties, a reasoning budget) keeps its MTP drafts:
// each row is sampled with that sampler and a draft is kept only when it matches, as llama-server checks drafts.
// The model's recommended sampling (GGUF general.sampling.*) is the default, as in llama-server.
// Layout: -ts, --cascade-gpu-layers (cascade/tools/cascade-plan.py writes it from measured cards) or --cascade-ts;
// with none, llama.cpp's own split.
// Settings by environment: CASCADE_SPLIT=15,28 (stage bounds, default: by device), CASCADE_TS (tensor split when -ts is
// not given), CASCADE_PLE_HOST (default 1), CASCADE_SPEC_MIN_P, CASCADE_SPEC_COST, CASCADE_DRAFT_VOCAB (default 65536,
// 0 = full), CASCADE_SPEC_SAMPLE (default 1), CASCADE_GPU_TOPK (default 64, 0 = copy the full logits), CASCADE_MTP,
// CASCADE_PROMPT_SPAN (prompt chunks per step when no slot is generating, default 8).

#include "cascade-args.h"
#include "cascade-load.h"
#include "cascade-core.h"

#include "build-info.h"
#include "chat.h"
#include "ngram-map.h"
#include "sampling.h"
#include "speculative.h"
#include "server-common.h"
#include "server-chat.h"
#include "server-schema.h"
#include "server-task.h"

#include <cpp-httplib/httplib.h>

#include <csignal>
#include <cstdio>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <deque>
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

// probability of a sampled token and of the top candidates (logprobs / n_probs); empty when not asked for
struct tok_prob {
    bool  set = false;
    float p   = 0.0f;
    std::vector<std::pair<llama_token, float>> top;
};

// gets each new token in order, returns false to stop
using tok_fn = std::function<bool(llama_token, const tok_prob &)>;

// recurrent state checkpoint of one sequence
struct ckpt {
    llama_pos    pos = -1; // recurrent state after tokens [0, pos), -1 = empty
    std::vector<float> h;  // hidden row of token pos - 1
    std::vector<std::vector<uint8_t>> rs; // recurrent state of each stage, in host memory
};

// prompt cache of one sequence
struct seq_cache {
    std::vector<llama_token> mem;    // tokens in the stage memory, by position
    std::vector<float>       h_last; // target hidden row of mem.back(), for the next MTP entry
    std::vector<ckpt>        ck;     // the turn checkpoints and one every ck_every prompt tokens, at most ck_max + 2
};

// one request for the batched engine loop (--parallel > 1): the loop fills out, the request's thread reads it
struct job {
    std::vector<llama_token> prompt;
    picker pk;
    std::shared_ptr<common_sampler> smpl;
    int n_max = -1;
    int n_probs = 0;
    bool post_probs = false;

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::pair<llama_token, tok_prob>> out;
    bool done = false;
    bool ok   = true;
    std::string err;
    gen_stats gs;
    std::atomic<bool> cancel{false};

    explicit job(const picker & p) : pk(p) {}
};

// a separate draft model (-md): greedy drafts on this machine for requests without MTP drafts, checked by the stages
// like prompt-lookup drafts. Its KV cache keeps the tokens it has seen and is cut back to what the target kept.
struct draft_model {
    llama_model   * model = nullptr;
    llama_context * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_vocab  = 0;
    int n_ctx    = 0;
    int n_ubatch = 512;
    int n_max    = 0;
    std::vector<llama_token> kept; // the tokens in ctx's KV cache, in order

    ~draft_model() {
        if (ctx) {
            llama_free(ctx);
        }
        if (model) {
            llama_model_free(model);
        }
    }

    bool load(common_params & params, const llama_model * tgt, int tgt_n_ctx) {
        auto & dp = params.speculative.draft;
        llama_model_params mp = common_model_params_to_llama(params);
        // all of it on one card of this machine: the card of the model's last layer by default (the output head is
        // there, and the planner's --draft-model budgets it there), CASCADE_DRAFT_GPU=i picks another. -ngld below all is refused while CASCADE_SKIP_TENSORS is set,
        // as that regex would also leave the draft's host layers unread.
        const char * skip = getenv("CASCADE_SKIP_TENSORS");
        if (skip && *skip && dp.n_gpu_layers >= 0 && dp.n_gpu_layers < 999) {
            LOG_ERR("cascade-serve: a draft model partly on the CPU cannot load with --cascade-skip-tensors set\n");
            return false;
        }
        const int last_dev = llama_cascade_layer_dev(tgt, llama_model_n_layer(tgt) - 1);
        mp.n_gpu_layers          = dp.n_gpu_layers < 0 ? 999 : dp.n_gpu_layers;
        if (!dp.devices.empty()) {
            mp.devices = dp.devices.data();
        }
        mp.split_mode            = LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu              = std::max(0, env_int("CASCADE_DRAFT_GPU", std::max(0, last_dev)));
        mp.tensor_split          = nullptr;
        mp.kv_overrides          = nullptr;
        mp.tensor_buft_overrides = dp.tensor_buft_overrides.empty() ? nullptr : dp.tensor_buft_overrides.data();
        model = llama_model_load_from_file(dp.mparams.path.c_str(), mp);
        if (!model) {
            LOG_ERR("cascade-serve: failed to load the draft model %s\n", dp.mparams.path.c_str());
            return false;
        }
        {
            // MTP-style drafters that read the target's own context (its KV cache or the hidden rows of several layers)
            // cannot run here: that context is split over the stages
            char arch[64] = {0};
            llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
            const std::string a = arch;
            if (a == "dflash" || a == "eagle3" || a == "gemma4-assistant") {
                LOG_ERR("cascade-serve: the draft model %s (%s) reads the model's own context, which is split over the "
                        "stages here: use a small model of the same family as the draft model\n", dp.mparams.path.c_str(), arch);
                return false;
            }
        }
        if (!common_speculative_are_compatible(tgt, model)) {
            LOG_ERR("cascade-serve: the draft model's vocabulary does not match the model's, drafting with it off\n");
            return false;
        }
        vocab   = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);
        llama_context_params cp = common_context_params_to_llama(params);
        // its own context, CASCADE_DRAFT_CTX (32768 by default, at most the model's): past it the draft model stops
        // drafting, as a cache at the model's full context could take more than the model's own layers on that card
        cp.n_ctx       = (uint32_t) std::min(tgt_n_ctx, std::max(256, env_int("CASCADE_DRAFT_CTX", 32768)));
        cp.n_seq_max   = 1;
        cp.kv_unified  = false;
        cp.type_k      = dp.cache_type_k;
        cp.type_v      = dp.cache_type_v;
        cp.embeddings  = false;
        if (dp.n_ubatch > 0) {
            cp.n_ubatch = dp.n_ubatch;
        }
        n_ubatch = (int) cp.n_ubatch;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            LOG_ERR("cascade-serve: no context for the draft model\n");
            return false;
        }
        n_ctx = (int) llama_n_ctx(ctx);
        n_max = std::max(1, dp.n_max);
        return true;
    }

    void reset() {
        if (ctx) {
            llama_memory_clear(llama_get_memory(ctx), true);
        }
        kept.clear();
    }

    bool decode_from(const std::vector<llama_token> & toks, size_t from) {
        for (size_t i = from; i < toks.size(); i += (size_t) n_ubatch) {
            const size_t n = std::min(toks.size() - i, (size_t) n_ubatch);
            common_batch b(ctx);
            for (size_t j = 0; j < n; ++j) {
                b.add(toks[i + j], (llama_pos) (i + j), 0, i + j + 1 == toks.size());
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                return false;
            }
            kept.insert(kept.end(), toks.begin() + i, toks.begin() + i + n);
        }
        return true;
    }

    // up to n greedy tokens after hist + last; empty when the draft model cannot follow
    std::vector<llama_token> draft(const std::vector<llama_token> & hist, llama_token last, int n) {
        std::vector<llama_token> d;
        if (!ctx || n <= 0 || (int) hist.size() + 1 + n >= n_ctx) {
            return d;
        }
        std::vector<llama_token> full = hist;
        full.push_back(last);
        size_t c = 0;
        while (c < kept.size() && c < full.size() && kept[c] == full[c]) {
            c++;
        }
        // the logits of the last token are needed: decode it again when the cache already holds all of full
        c = std::min(c, full.size() - 1);
        if (c < kept.size()) {
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) c, -1)) {
                reset();
                c = 0;
            } else {
                kept.resize(c);
            }
        }
        if (!decode_from(full, c)) {
            reset();
            return d;
        }
        for (int i = 0; i < n; ++i) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            llama_token best = 0;
            for (llama_token t = 1; t < n_vocab; ++t) {
                if (lg[t] > lg[best]) {
                    best = t;
                }
            }
            if (llama_vocab_is_eog(vocab, best)) {
                break;
            }
            d.push_back(best);
            if (i + 1 < n) {
                std::vector<llama_token> one = kept;
                one.push_back(best);
                if (!decode_from(one, kept.size())) {
                    reset();
                    break;
                }
            }
        }
        return d;
    }
};

// an image or audio chunk of a prompt: in the token list it holds n_pos placeholder entries (negative ids from its
// hash), so a list index stays the model position; in the stages it takes n_tokens cells
struct media_in {
    size_t at = 0;
    llama_pos n_pos = 0;
    mtmd::input_chunk_ptr chunk;
};

struct engine {
    common_params & params;
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_vocab = 0, n_hc = 0, n_layer = 0, n_ubatch = 0;
    uint32_t n_ctx = 0;
    int n_par = 1; // slots: sequences in every stage context

    std::vector<stage> st;
    llama_context * last = nullptr;
    mtp_state m;
    int   n_draft    = 0;
    float spec_min_p = 0.0f;
    bool  spec_cost  = false;
    bool  spec_sample = false; // speculative sampling instead of draft == sampled target token
    int   n_vd       = 0;
    int   out_k      = 0;
    int   cur_k      = 0; // GPU top-k the last stage uses now: out_k, or 0 (full logits) for llama.cpp's sampler
    int   draft_k    = 0; // GPU top-k of the draft head, 0 for its whole row
    int   n_look     = 0; // prompt lookup (llama.cpp's ngram-simple): at most this many drafts per step, no MTP drafts
    mtmd::context_ptr mctx; // --mmproj: the media encoder, on this machine (slot 0 only)
    std::unique_ptr<draft_model> dm; // -md: drafts from a separate model instead of prompt lookup (same limits)
    bool  dm_ok      = false;
    int   look_n     = 12; // n-gram that must match the end of the text
    int   look_short = 4;  // without a look_n match, a second try with this shorter n-gram (0 = none)
    bool  spec_pipe  = true; // lookup drafts: the first stages start on the next draft batch while the last checks this one
    int   spec_stream = 2; // pipelined drafts go to a remote stage without waiting for each reply: 0 off, 1 on, 2 auto
                           // (chains always; a lone stage when its round trip is long enough to be worth hiding)
    llama_token tok_im_start = LLAMA_TOKEN_NULL;

    // prompt cache, one per sequence
    std::vector<seq_cache> sc;
    int ck_every = 16384;
    int ck_max   = 16;

    explicit engine(common_params & p) : params(p) {}

    ~engine() {
        stop_loop();
        for (auto & s : st) {
            if (s.ctx) {
                llama_free(s.ctx);
            }
        }
        if (m.ctx) {
            llama_free(m.ctx);
        }
    }

    bool init(llama_model * mdl, int draft, int n_parallel) {
        model   = mdl;
        vocab   = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);
        n_hc    = llama_cascade_n_hc(model);
        n_layer = llama_model_n_layer(model);
        n_draft = draft;
        n_par   = std::max(1, n_parallel);
        if (n_draft > 0 && llama_model_n_layer_nextn(model) <= 0) {
            // the flags ask for MTP drafts (e.g. --spec-type draft-mtp) but this model has no MTP head: one token per step
            LOG_WRN("cascade-serve: the model has no MTP head, drafting off\n");
            n_draft = 0;
        }
        if (n_draft > 0 && n_hc <= 0) {
            LOG_WRN("cascade-serve: the model has no stage stream for the MTP head, drafting off\n");
            n_draft = 0;
        }
        spec_min_p = env_float("CASCADE_SPEC_MIN_P", 0.0f);
        spec_cost  = env_int("CASCADE_SPEC_COST", 0) != 0;
        spec_sample = env_int("CASCADE_SPEC_SAMPLE", 1) != 0;
        out_k      = env_int("CASCADE_GPU_TOPK", 64); // candidates picked on the GPU; a request that needs more uses llama.cpp's sampler
        cur_k      = out_k;

        std::vector<int> bounds = {0};
        const bool split_set = getenv("CASCADE_SPLIT") != nullptr;
        if (split_set) {
            std::string s = getenv("CASCADE_SPLIT");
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
        // one sequence per slot; checkpoints go to host memory, extra sequences would double the compute buffers at 262K.
        // Several slots share one K/V cache of n_ctx cells, as llama-server's unified cache.
        cp.n_seq_max = n_par;
        if (n_par > 1) {
            cp.kv_unified = true;
        }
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
        if (n_par > n_ubatch) {
            LOG_ERR("cascade-serve: --parallel %d is more than the ubatch size %d\n", n_par, n_ubatch);
            return false;
        }
        // prompt lookup drafts for requests without MTP drafts: one slot only. A recurrent model rolls back through
        // per-position states, which a remote stage keeps for 2 positions only, so it drafts locally only.
        // llama.cpp's own n-gram drafter (--spec-type ngram-simple and its --spec-ngram-simple-* sizes), on for every
        // request without MTP drafts; CASCADE_LOOKUP=0 turns it off
        n_look = (int) params.speculative.ngram_simple.size_m;
        look_n = std::max<int>(1, params.speculative.ngram_simple.size_n);
        spec_pipe = env_int("CASCADE_SPEC_PIPE", 1) != 0;
        {
            const char * v = getenv("CASCADE_SPEC_STREAM");
            const std::string sv = v && *v ? v : "auto";
            spec_stream = sv == "0" || sv == "off" ? 0 : (sv == "1" || sv == "on" ? 1 : 2);
        }
        look_short = std::max(0, env_int("CASCADE_LOOKUP_SHORT", 4));
        if (look_short >= look_n) {
            look_short = 0;
        }
        n_look = std::max(0, env_int("CASCADE_LOOKUP", n_look));
        const bool recurrent = llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
        if (recurrent) {
            n_look = std::min(n_look, 8); // each draft position keeps a recurrent state for the rollback
        }
        n_look = std::min(n_look, n_ubatch - 1);
        dm_ok = n_par == 1 && !(!remote.empty() && recurrent);
        if (n_par > 1 || (!remote.empty() && recurrent)) {
            n_look = 0;
        }
        if (n_draft > 0 && n_par*(n_draft + 1) > n_ubatch) {
            const int d = std::max(0, n_ubatch/n_par - 1);
            LOG_WRN("cascade-serve: %d slots with %d drafts each do not fit the ubatch size %d: %d drafts\n", n_par, n_draft, n_ubatch, d);
            n_draft = d;
        }
        // rows cross the network as f16 by default: half the bytes, and greedy output measured identical
        const bool rows_f16 = env_int("CASCADE_NET_F16", 1) != 0;

        for (;;) {
            bool retry_one = false;
            for (size_t i = 0; i + 1 < bounds.size(); ++i) {
                stage s;
                s.il_begin = bounds[i];
                s.il_end   = bounds[i + 1];
                if (remote.count((int) i)) {
                    // remote stages next to each other: [i, j]
                    size_t j = i;
                    while (j + 2 < bounds.size() && remote.count((int) j + 1)) {
                        j++;
                    }
                    if (i == 0 || j + 2 == bounds.size()) {
                        LOG_ERR("cascade-serve: stage %zu cannot be remote, only a middle stage can\n", i == 0 ? i : j);
                        return false;
                    }
                    std::vector<std::shared_ptr<cnet::remote_stage>> mem;
                    std::vector<std::string> addrs;
                    for (size_t k = i; k <= j; ++k) {
                        auto r = std::make_shared<cnet::remote_stage>();
                        r->f16 = rows_f16;
                        const std::string & a = remote[(int) k];
                        const int b0 = bounds[k], b1 = bounds[k + 1];
                        // the stage server may still be loading (CASCADE_REMOTE_WAIT seconds); it resizes its window to ours
                        if (!r->connect(a, cp.n_ctx, env_int("CASCADE_REMOTE_WAIT", 900), (uint32_t) n_par)) {
                            LOG_ERR("cascade-serve: cannot reach the stage server at %s\n", a.c_str());
                            return false;
                        }
                        if (r->n_hc != n_hc || r->il_begin != b0 || r->il_end != b1 || r->n_ctx < cp.n_ctx) {
                            LOG_ERR("cascade-serve: the stage server at %s has layers [%d, %d), n_hc %d, n_ctx %u; this stage needs [%d, %d), n_hc %d, n_ctx %u\n",
                                    a.c_str(), r->il_begin, r->il_end, r->n_hc, r->n_ctx, b0, b1, n_hc, cp.n_ctx);
                            return false;
                        }
                        r->rtt_ms = r->ping_ms();
                        LOG_INF("cascade-serve: %s answers an empty request in %.2f ms\n", a.c_str(), r->rtt_ms);
                        mem.push_back(r);
                        addrs.push_back(a);
                    }
                    // --cascade-chain: auto (default) chains them when that measures faster, on always, off never
                    const char * cm = getenv("CASCADE_CHAIN");
                    const std::string cms = cm && *cm ? cm : "auto";
                    const int mode = cms == "off" || cms == "0" ? 0 : (cms == "on" || cms == "1" ? 1 : 2);
                    std::shared_ptr<cnet::remote_stage> chain;
                    if (mem.size() > 1 && mode != 0) {
                        std::string why;
                        chain = cnet::make_chain(mem, addrs, mode, why);
                        LOG_INF("cascade-serve: stages %zu-%zu %s a chain: %s\n", i, j, chain ? "run as" : "do not run as", why.c_str());
                    }
                    {
                        // a stage that exits or loses its machine between requests ends this engine too
                        std::vector<int> fds;
                        for (const auto & r : chain ? std::vector<std::shared_ptr<cnet::remote_stage>>{ chain } : mem) {
                            for (int fd : { r->fd, r->fd_rx }) {
                                if (fd >= 0) fds.push_back(fd);
                            }
                            fds.insert(fds.end(), r->members.begin(), r->members.end());
                        }
                        std::sort(fds.begin(), fds.end());
                        fds.erase(std::unique(fds.begin(), fds.end()), fds.end());
                        cnet::watch_closed(fds, cascade_stage_lost);
                    }
                    if (chain) {
                        s.il_end = bounds[j + 1];
                        s.rem = chain;
                        st.push_back(s);
                        std::string list;
                        for (const auto & a : addrs) {
                            list += (list.empty() ? "" : " -> ") + a;
                        }
                        LOG_INF("cascade-serve: stage %zu = layers [%d, %d) on the chain %s%s\n", i, s.il_begin, s.il_end, list.c_str(),
                                rows_f16 ? " (f16 rows)" : "");
                    } else {
                        for (size_t k = i; k <= j; ++k) {
                            stage r;
                            r.il_begin = bounds[k];
                            r.il_end   = bounds[k + 1];
                            r.rem      = mem[k - i];
                            st.push_back(r);
                            LOG_INF("cascade-serve: stage %zu = layers [%d, %d) on %s%s\n", k, r.il_begin, r.il_end, addrs[k - i].c_str(),
                                    rows_f16 ? " (f16 rows)" : "");
                        }
                    }
                    i = j;
                    continue;
                }
                llama_context_params c = cp;
                c.cascade_il_begin = s.il_begin;
                c.cascade_il_end   = s.il_end;
                c.cascade_out_topk = i + 2 == bounds.size() ? out_k : 0;
                // at most one row per slot plus its drafts: the output head's buffers are sized for this many
                // rows instead of a whole ubatch (n_ubatch x n_vocab logits), as llama-server does
                c.n_outputs_max = (uint32_t) std::max(1, n_par*(std::max(n_draft, n_look) + 1));
                // n_rs_seq 0 crashed on the first request (the batch reached a stage in a different split); every
                // tested configuration has at least 2
                c.n_rs_seq = std::max({n_draft, n_look, 2});
                s.ctx = llama_init_from_model(model, c);
                if (!s.ctx) {
                    if (bounds.size() > 2 && remote.empty()) {
                        retry_one = true;
                        break;
                    }
                    LOG_ERR("cascade-serve: failed to create stage [%d, %d)\n", s.il_begin, s.il_end);
                    return false;
                }
                st.push_back(s);
                LOG_INF("cascade-serve: stage %zu = layers [%d, %d)\n", i, s.il_begin, s.il_end < 0 ? n_layer : s.il_end);
            }
            if (!retry_one) {
                break;
            }
            // e.g. llm_graph_context::build_cascade_cut refuses these layer boundaries for this model
            LOG_WRN("cascade-serve: the model cannot run as %zu stages at layers %s; running it as ONE stage on the same devices "
                    "(llama.cpp's own layer split, no stage pipelining)\n", bounds.size() - 1,
                    [&] { std::string b; for (size_t i = 1; i + 1 < bounds.size(); ++i) b += (b.empty() ? "" : ",") + std::to_string(bounds[i]); return b; }().c_str());
            for (auto & s : st) {
                if (s.ctx) {
                    llama_free(s.ctx);
                }
            }
            st.clear();
            bounds = {0, -1};
        }
        last = st.back().ctx;
        n_ctx = llama_n_ctx(last);
        ck_every = std::max(n_ubatch, env_int("CASCADE_CKPT_EVERY", 16384));
        ck_max   = std::max(0, env_int("CASCADE_CKPT_MAX", 16));
        sc.assign(n_par, {});

        if (n_draft > 0) {
            llama_set_embeddings_nextn(last, true, /*masked*/ false);
            llama_context_params c = cp;
            c.ctx_type   = LLAMA_CONTEXT_TYPE_MTP;
            c.n_seq_max  = n_par;
            c.kv_unified = n_par > 1;
            c.n_rs_seq   = 0;
            // drafts are picked from the same top list as the target's; greedy min-p needs the whole row
            draft_k      = spec_min_p > 0.0f ? 0 : out_k;
            c.cascade_out_topk = draft_k;
            c.n_ubatch   = std::min<uint32_t>(c.n_ubatch, (uint32_t) env_int("CASCADE_MTP_UBATCH", 64)); // its compute buffer must fit next to the last stage at 262K
            // --cascade-mtp-cache f16: the draft layer's cache in f16. With a quantized cache its batches work from an
            // f16 copy of the whole cache, so f16 takes less at its peak (the copy is the cache); its drafts read twice
            // the bytes of q8. The planner asks for it only when a layout needs the memory.
            {
                const char * mc = getenv("CASCADE_MTP_CACHE");
                if (mc && std::string(mc) == "f16") {
                    c.type_k = GGML_TYPE_F16;
                    c.type_v = GGML_TYPE_F16;
                    LOG_INF("cascade-serve: the MTP draft layer keeps its cache in f16\n");
                }
            }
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
        LOG_INF("cascade-serve: prompt lookup (ngram-simple): n %d (then %d), up to %d drafts, pipelined %d\n", look_n, look_short, n_look, spec_pipe);
        LOG_INF("cascade-serve: n_ctx %u, n_ubatch %d, slots %d, MTP drafts %d (min_p %.2f, cost-aware %d, draft vocab %d, speculative sampling %d), gpu top-k %d\n",
                n_ctx, n_ubatch, n_par, n_draft, spec_min_p, spec_cost, n_vd, spec_sample, out_k);
        return true;
    }

    // GPU top-k of the last stage for the next decodes: out_k, or 0 for full logits rows (llama.cpp's sampler)
    void set_topk(int k) {
        if (k != cur_k) {
            llama_cascade_set_out_topk(last, k);
            cur_k = k;
        }
    }

    void clear() {
        for (auto & s : st) {
            stage_clear(s);
        }
        if (dm) {
            dm->reset();
        }
        if (m.ctx) {
            llama_memory_clear(llama_get_memory(m.ctx), true);
        }
        for (auto & c : sc) {
            c = {};
        }
    }

    // drop one sequence from every stage
    void clear_seq(llama_seq_id seq) {
        if (n_par == 1) {
            clear();
            return;
        }
        for (auto & s : st) {
            stage_seq_clear(s, seq);
        }
        if (m.ctx) {
            llama_memory_seq_rm(llama_get_memory(m.ctx), seq, -1, -1);
        }
        sc[seq] = {};
    }

    // put the memory of seq at the longest usable prefix of prompt, return its length
    size_t prepare(const std::vector<llama_token> & prompt, llama_seq_id seq = 0) {
        seq_cache & c = sc[seq];
        const size_t L = prompt.size();
        size_t lcp = 0;
        while (lcp < c.mem.size() && lcp < L && c.mem[lcp] == prompt[lcp]) {
            lcp++;
        }
        // never inside a media chunk: its cells all sit at its first position
        while (lcp > 0 && lcp < L && prompt[lcp - 1] < 0 && prompt[lcp] == prompt[lcp - 1]) {
            lcp--;
        }
        if (lcp > 0 && lcp == c.mem.size() && lcp < L) {
            return lcp;
        }
        int best = -1;
        for (int i = 0; i < (int) c.ck.size(); ++i) {
            if (c.ck[i].pos > 0 && (size_t) c.ck[i].pos <= std::min(lcp, L - 1) && (best < 0 || c.ck[i].pos > c.ck[best].pos)) {
                best = i;
            }
        }
        if (best >= 0) {
            const llama_pos p0 = c.ck[best].pos;
            bool ok = true;
            for (size_t i = 0; i < st.size() && ok; ++i) {
                const auto & b = c.ck[best].rs[i];
                ok = stage_kv_rm(st[i], p0, seq) && stage_state_set(st[i], b, seq);
            }
            if (ok && m.ctx) {
                ok = llama_memory_seq_rm(llama_get_memory(m.ctx), seq, p0, -1);
            }
            if (ok) {
                c.mem.resize(p0);
                c.h_last = c.ck[best].h;
                c.ck.erase(std::remove_if(c.ck.begin(), c.ck.end(), [&](const ckpt & k) { return k.pos > p0; }), c.ck.end());
                LOG_INF("cascade-serve: prompt cache: restored the checkpoint at %d of %zu common tokens (slot %d)\n", p0, lcp, seq);
                return p0;
            }
            LOG_WRN("cascade-serve: checkpoint restore at %d failed, clearing the cache (slot %d)\n", p0, seq);
        }
        clear_seq(seq);
        return 0;
    }

    // keep the newest checkpoint and, when full, drop the one whose loss leaves the smallest gap
    void add_ckpt(ckpt && k, llama_seq_id seq = 0) {
        auto & ck = sc[seq].ck;
        ck.erase(std::remove_if(ck.begin(), ck.end(), [&](const ckpt & o) { return o.pos == k.pos; }), ck.end());
        ck.push_back(std::move(k));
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

    void save_ckpt(llama_pos pos, const std::vector<float> & h, llama_seq_id seq = 0) {
        ckpt k;
        k.pos = pos;
        k.h   = h;
        for (auto & s : st) {
            k.rs.push_back(stage_state_get(s, seq));
        }
        add_ckpt(std::move(k), seq);
    }

    // where a prompt [a, L) gets checkpoints: the start of its last turn and its last token
    std::vector<size_t> prompt_cuts(const std::vector<llama_token> & prompt, size_t a) const {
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
        return cuts;
    }

    // encode one media chunk on this machine and run it through the stages at its positions (slot 0)
    bool media_prefill(const media_in & mi) {
        const auto t0 = clk::now();
        const mtmd_input_chunk * ch = mi.chunk.get();
        if (mtmd_encode_chunk(mctx.get(), ch) != 0) {
            LOG_ERR("cascade-serve: the media encoder failed\n");
            return false;
        }
        const float * embd = mtmd_get_output_embd(mctx.get());
        const int n = (int) mtmd_input_chunk_get_n_tokens(ch);
        const llama_pos p0 = (llama_pos) mi.at;
        std::vector<llama_pos> pos4((size_t) 4*n);
        const auto * img = mtmd_input_chunk_get_tokens_image(ch);
        if (mtmd_decode_use_mrope(mctx.get()) && img) {
            std::vector<mtmd_decoder_pos> rp(n);
            mtmd_helper_image_get_decoder_pos(img, p0, rp.data());
            for (int i = 0; i < n; ++i) {
                pos4[i] = rp[i].t;
                pos4[(size_t) n + i] = rp[i].y;
                pos4[(size_t) 2*n + i] = rp[i].x;
                pos4[(size_t) 3*n + i] = rp[i].z;
            }
        } else {
            for (int j = 0; j < 4; ++j) {
                for (int i = 0; i < n; ++i) {
                    pos4[(size_t) j*n + i] = p0 + i;
                }
            }
        }
        const double ms_enc = ms_since(t0);
        if (!media_decode(st, embd, llama_model_n_embd_inp(model), pos4, n, n_ubatch, n_hc)) {
            return false;
        }
        LOG_INF("cascade-serve: media chunk at %d: %d entries, %d positions, encoded in %.0f ms, through the stages in %.0f ms\n",
                p0, n, mi.n_pos, ms_enc, ms_since(t0) - ms_enc);
        return true;
    }

    // run prompt[a, L) through the stages (pipelined) and the MTP head, saving checkpoints on the way (slot 0)
    bool prefill(const std::vector<llama_token> & prompt, size_t a, const std::vector<media_in> * md = nullptr) {
        seq_cache & sq = sc[0];
        const size_t L = prompt.size();
        std::vector<size_t> cuts = prompt_cuts(prompt, a);
        if (md) {
            for (const auto & mi : *md) {
                if (mi.at >= a) {
                    cuts.push_back(mi.at);
                    cuts.push_back(mi.at + mi.n_pos);
                }
            }
            std::sort(cuts.begin(), cuts.end());
            cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        }

        std::vector<float> h_prev = a > 0 && !sq.h_last.empty() ? sq.h_last : m.zero;
        size_t from = a;
        // a long prompt read logs its progress every 30 s (once the last stage has the chunk)
        const auto t_read = clk::now();
        auto t_log = t_read;
        auto progress = [&](size_t done) {
            if (L - a < 32768 || ms_since(t_log) < 30000.0) {
                return;
            }
            t_log = clk::now();
            const double s_el = ms_since(t_read)/1000.0;
            LOG_INF("cascade-serve: prompt: read %zu of %zu new tokens (%.0f%%), %.0f t/s, %.1f min so far\n",
                    done - a, L - a, 100.0*(double) (done - a)/(double) (L - a), (double) (done - a)/s_el, s_el/60.0);
        };
        for (size_t c : cuts) {
            if (c <= from) {
                continue;
            }
            const media_in * mi = nullptr;
            for (size_t i = 0; md && i < md->size(); ++i) {
                if ((*md)[i].at == from) {
                    mi = &(*md)[i];
                }
            }
            if (mi) {
                if (!media_prefill(*mi)) {
                    return false;
                }
                h_prev = m.zero;
                from = c;
                if (c < L) {
                    save_ckpt((llama_pos) c, h_prev);
                }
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
            if (L - a >= 32768 && pend.empty()) {
                on_chunk = [&](int s, size_t end) {
                    if (s + 1 == (int) st.size()) {
                        progress(base + end);
                    }
                };
            }
            if (!pend.empty()) {
                on_chunk = [&](int s, size_t end) {
                    if (s + 1 == (int) st.size()) {
                        progress(base + end);
                    }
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
            } else if (on_chunk) {
                want_state = [](int, size_t) { return false; }; // progress only: remote stages keep streaming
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
        sq.mem = prompt;
        sq.h_last = h_prev;
        return true;
    }

    // logprobs of token t sampled from row i of the last stage, as llama-server gives them: before sampling, the
    // softmax of the row (of the GPU top-k candidates on the fast path); post: the sampler's final candidates
    tok_prob calc_prob(int i, llama_token t, const picker & pk, common_sampler * smpl, int n, bool post) {
        std::vector<std::pair<llama_token, float>> c;
        if (post && smpl) {
            const auto * cur = common_sampler_get_candidates(smpl, true);
            for (size_t k = 0; k < cur->size; ++k) {
                c.emplace_back(cur->data[k].id, cur->data[k].p);
            }
        } else if (post) {
            const float * row = llama_get_logits_ith(last, i);
            if (pk.temp <= 0.0f) {
                c.emplace_back(t, 1.0f);
            } else {
                for (const auto & e : pk.probs(cur_k > 0 ? pk.top_of_topk(row, cur_k) : pk.top_of(row, n_vocab))) {
                    c.emplace_back(e.first, (float) e.second);
                }
            }
        } else if (cur_k == 0) {
            for (const auto & d : get_token_probabilities(last, i, n)) {
                c.emplace_back(d.id, d.p);
            }
        } else {
            const float * row = llama_get_logits_ith(last, i);
            std::vector<std::pair<float, int>> top(cur_k);
            for (int k = 0; k < cur_k; ++k) {
                top[k] = {row[k], (int) row[cur_k + k]};
            }
            std::sort(top.begin(), top.end(), [](const std::pair<float, int> & a, const std::pair<float, int> & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            double sum = 0;
            for (const auto & e : top) {
                sum += std::exp((double) (e.first - top[0].first));
            }
            for (const auto & e : top) {
                c.emplace_back(e.second, (float) (std::exp((double) (e.first - top[0].first))/sum));
            }
        }
        tok_prob r;
        r.set = true;
        for (const auto & e : c) {
            if (e.first == t) {
                r.p = e.second;
                break;
            }
        }
        for (size_t k = 0; k < c.size() && (int) k < n && c[k].second > 0.0f; ++k) {
            r.top.push_back(c[k]);
        }
        return r;
    }

    // one request on slot 0 (--parallel 1).
    // llama.cpp's ngram-simple drafter: the look_n match first, then the shorter one (after an edit the long match
    // needs look_n tokens of unchanged text again; the short one picks up sooner)
    std::vector<llama_token> look_draft(const common_ngram_simple_config & cfg, const std::vector<llama_token> & hist, llama_token last) const {
        std::vector<llama_token> d = common_ngram_simple_draft(cfg, hist, last);
        if (d.empty() && look_short > 0) {
            const common_ngram_simple_config c2 = { (uint16_t) look_short, cfg.size_mgram };
            d = common_ngram_simple_draft(c2, hist, last);
        }
        d.erase(std::find_if(d.begin(), d.end(), [](llama_token t) { return t < 0; }), d.end());
        return d;
    }

    // Pipelined lookup drafts, two or more stages, one sequence. Stage 0 drafts the next batch from the text so far
    // plus the guesses still in flight (as if they are kept) and starts on it while the later stages work on the
    // batches before it; the last stage (this thread) checks every guess in order, against the row before it. A rejected
    // guess: the batches behind it are dropped, drafting restarts from the corrected token, and each stage rolls back when
    // it next gets a batch starting below where it stopped. Without a draft the pipeline drains and the last row samples
    // the next token, as in the plain loop. In: seq (text, the last token not decoded yet, at position p).
    template <typename EmitF, typename PickF>
    bool pipe_generate(std::vector<llama_token> & seq, llama_token & x, llama_pos & p, bool & go, EmitF & emit, gen_stats & gs,
            picker & pick, PickF & pick_row, bool ssamp, int k_out, const common_ngram_simple_config & look_cfg, int k_look) {
        struct pbatch {
            std::vector<llama_token> t;
            llama_pos pos = 0;
            uint64_t epoch = 0;
            std::vector<float> rows;
        };
        const int n_st = (int) st.size();
        const int depth = std::max(2, env_int("CASCADE_SPEC_PIPE_DEPTH", n_st));
        stage_links(st, false);

        std::mutex pm;
        std::condition_variable pcv;
        std::vector<std::deque<pbatch>> inq(n_st);
        bool stop = false, failed = false, starved = false, restart = true;
        uint64_t epoch = 0;
        int in_flight = 0;
        int k_cur = std::min(k_look, 8);
        std::vector<llama_token> head = seq; // tokens by position: the text, then the guesses sent
        llama_pos sent = p;                  // positions below this went to stage 0

        const auto fail = [&]() {
            std::lock_guard<std::mutex> lk(pm);
            failed = true;
            pcv.notify_all();
        };
        // one stage on one batch: rolls back first when the batch starts below where the stage stopped
        const auto run_stage = [&](int s, pbatch & b, llama_pos & np, bool last_stage) -> bool {
            const int n = (int) b.t.size();
            const auto t0 = clk::now();
            if (b.pos < np && !stage_seq_rm(st[s], b.pos)) {
                LOG_ERR("cascade-serve: stage %d could not roll back to pos %d\n", s, b.pos);
                return false;
            }
            if (st[s].rem) {
                const float * o = nullptr;
                if (!stage_remote_decode(st[s], b.t.data(), b.pos, n, b.rows.data(), &o, 0)) {
                    return false;
                }
                b.rows.assign(o, o + (size_t) n*n_hc);
            } else {
                common_batch batch(st[s].ctx);
                for (int i = 0; i < n; ++i) {
                    batch.add(b.t[i], b.pos + i, 0, last_stage);
                }
                if (s > 0) {
                    llama_cascade_set_hc(st[s].ctx, b.rows.data(), n);
                }
                if (llama_process(st[s].ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    LOG_ERR("cascade-serve: pipelined stage %d decode failed at pos %d\n", s, b.pos);
                    return false;
                }
                if (last_stage) {
                    llama_synchronize(st[s].ctx);
                } else {
                    int32_t n_out = 0;
                    const float * o = llama_cascade_get_hc(st[s].ctx, &n_out);
                    if (!o || n_out != n) {
                        return false;
                    }
                    b.rows.assign(o, o + (size_t) n*n_hc);
                }
            }
            np = b.pos + n;
            st[s].ms += ms_since(t0);
            return true;
        };

        std::vector<std::thread> th;
        // stage 0: drafts and starts each batch
        th.emplace_back([&]() {
            llama_pos np = p;
            for (;;) {
                pbatch b;
                {
                    std::unique_lock<std::mutex> lk(pm);
                    for (;;) {
                        if (stop || failed) {
                            return;
                        }
                        if (restart || (!starved && in_flight < depth)) {
                            break;
                        }
                        pcv.wait(lk);
                    }
                    const llama_pos lim = (llama_pos) n_ctx - 1; // positions below lim, as the plain loop
                    if (restart) {
                        b.t = { head[sent] };
                    }
                    std::vector<llama_token> hist(head.begin(), head.end() - 1);
                    std::vector<llama_token> d = look_draft(look_cfg, hist, head.back());
                    const int room = (int) (lim - sent - (llama_pos) b.t.size());
                    d.resize(std::min<size_t>(d.size(), (size_t) std::max(0, std::min(k_cur, room))));
                    if (d.empty() && !restart) {
                        starved = true; // nothing to guess: the last stage samples once the batches in flight are checked
                        pcv.notify_all();
                        continue;
                    }
                    restart = false;
                    b.t.insert(b.t.end(), d.begin(), d.end());
                    head.insert(head.end(), d.begin(), d.end());
                    b.pos = sent;
                    sent += (llama_pos) b.t.size();
                    b.epoch = epoch;
                    in_flight++;
                }
                if (!run_stage(0, b, np, n_st == 1)) {
                    fail();
                    return;
                }
                std::lock_guard<std::mutex> lk(pm);
                if (b.epoch == epoch) {
                    inq[1].push_back(std::move(b));
                    pcv.notify_all();
                }
            }
        });
        // the middle stages
        for (int s = 1; s + 1 < n_st; ++s) {
            // a draft rejected after its batch went out costs that batch's remote compute; streaming pays when the
            // round trip it hides is longer: measured 0.06 ms on one machine (6% slower streamed), 0.5 ms over 1 GbE
            // (4% faster)
            if (st[s].rem && (st[s].rem->fd_rx >= 0 || spec_stream == 1 ||
                    (spec_stream == 2 && st[s].rem->rtt_ms >= (getenv("CASCADE_SPEC_STREAM_MS") ? atof(getenv("CASCADE_SPEC_STREAM_MS")) : 0.25)))) {
                // a remote stage streams: batches go out as they come and the replies are read in order, so a chain's
                // stages (or the network and the remote card) work on several batches at once. A batch sent before a
                // rejection cannot be called back: its reply is read and dropped.
                auto fl   = std::make_shared<std::deque<pbatch>>(); // sent, reply not read yet (under pm)
                auto done = std::make_shared<bool>(false);          // the sender stopped
                th.emplace_back([&, s, fl, done]() {
                    llama_pos np = p;
                    double ms = 0;
                    for (;;) {
                        pbatch b;
                        {
                            std::unique_lock<std::mutex> lk(pm);
                            pcv.wait(lk, [&] { return stop || failed || !inq[s].empty(); });
                            if (stop || failed) {
                                *done = true;
                                st[s].ms += ms;
                                pcv.notify_all();
                                return;
                            }
                            b = std::move(inq[s].front());
                            inq[s].pop_front();
                            if (b.epoch != epoch) {
                                continue;
                            }
                        }
                        const auto t0 = clk::now();
                        const int n = (int) b.t.size();
                        if ((b.pos < np && !stage_seq_rm(st[s], b.pos)) ||
                                !st[s].rem->send_decode(b.t.data(), b.pos, n, b.rows.data(), false, 0)) {
                            LOG_ERR("cascade-serve: remote stage [%d, %d) send failed at pos %d\n", st[s].il_begin, st[s].il_end, b.pos);
                            cascade_stage_lost();
                            std::lock_guard<std::mutex> lk(pm);
                            *done = true;
                            failed = true;
                            pcv.notify_all();
                            return;
                        }
                        np = b.pos + n;
                        ms += ms_since(t0);
                        std::vector<float>().swap(b.rows);
                        std::lock_guard<std::mutex> lk(pm);
                        fl->push_back(std::move(b));
                        pcv.notify_all();
                    }
                });
                th.emplace_back([&, s, fl, done]() {
                    double ms = 0;
                    for (;;) {
                        pbatch b;
                        {
                            std::unique_lock<std::mutex> lk(pm);
                            // after a stop the replies of what was sent are still read, so the connection stays in step
                            pcv.wait(lk, [&] { return failed || !fl->empty() || *done; });
                            if (failed || fl->empty()) {
                                st[s].ms += ms;
                                return;
                            }
                            b = std::move(fl->front());
                            fl->pop_front();
                        }
                        const auto t0 = clk::now();
                        const int n = (int) b.t.size();
                        if (!st[s].rem->recv_decode(n)) {
                            LOG_ERR("cascade-serve: remote stage [%d, %d) failed at pos %d\n", st[s].il_begin, st[s].il_end, b.pos);
                            cascade_stage_lost();
                            fail();
                            std::lock_guard<std::mutex> lk(pm);
                            st[s].ms += ms;
                            return;
                        }
                        ms += ms_since(t0);
                        b.rows.assign(st[s].rem->rows.begin(), st[s].rem->rows.end());
                        std::lock_guard<std::mutex> lk(pm);
                        if (b.epoch == epoch && !stop) {
                            inq[s + 1].push_back(std::move(b));
                            pcv.notify_all();
                        }
                    }
                });
                continue;
            }
            th.emplace_back([&, s]() {
                llama_pos np = p;
                for (;;) {
                    pbatch b;
                    {
                        std::unique_lock<std::mutex> lk(pm);
                        pcv.wait(lk, [&] { return stop || failed || !inq[s].empty(); });
                        if (stop || failed) {
                            return;
                        }
                        b = std::move(inq[s].front());
                        inq[s].pop_front();
                        if (b.epoch != epoch) {
                            continue;
                        }
                    }
                    if (!run_stage(s, b, np, false)) {
                        fail();
                        return;
                    }
                    std::lock_guard<std::mutex> lk(pm);
                    if (b.epoch == epoch) {
                        inq[s + 1].push_back(std::move(b));
                        pcv.notify_all();
                    }
                }
            });
        }

        // the last stage checks, in this thread (emit calls back into the request)
        const int L = n_st - 1;
        llama_pos np_last = p;
        std::vector<std::pair<int, double>> P_next; // distribution of the next position (speculative sampling)
        llama_token t_next = -1;                    // the target's own token for the next position (matching)
        bool ok = true;
        const auto restart_at = [&](llama_token t) {
            // t is the confirmed token at position seq.size() - 1, not decoded yet; under pm
            head = seq;
            sent = (llama_pos) seq.size() - 1;
            epoch++;
            in_flight = 0;
            for (auto & q : inq) {
                q.clear();
            }
            starved = false;
            restart = true;
            x = t;
            pcv.notify_all();
        };
        while (go && (llama_pos) seq.size() < (llama_pos) n_ctx) {
            pbatch b;
            {
                std::unique_lock<std::mutex> lk(pm);
                pcv.wait(lk, [&] { return failed || !inq[L].empty() || (starved && in_flight == 0); });
                if (failed) {
                    ok = false;
                    break;
                }
                if (inq[L].empty()) {
                    // drained without a guess: the next token comes from the last row, as in the plain loop
                    const llama_token t = ssamp ? (llama_token) pick.sample(P_next) : t_next;
                    seq.push_back(t);
                    emit(t, tok_prob());
                    restart_at(t);
                    continue;
                }
                b = std::move(inq[L].front());
                inq[L].pop_front();
                if (b.epoch != epoch) {
                    continue;
                }
            }
            if (!run_stage(L, b, np_last, true)) {
                ok = false;
                fail();
                break;
            }
            gs.n_steps++;
            const int n = (int) b.t.size();
            int n_guess = 0, n_kept = 0;
            bool rejected = false;
            for (int i = 0; i < n && go; ++i) {
                const llama_pos q = b.pos + i;
                const llama_token t = b.t[i];
                if (q >= (llama_pos) seq.size()) {
                    // a guess: checked against the row before it
                    n_guess++;
                    int r = -1;
                    bool keep;
                    if (ssamp) {
                        keep = spec_accept(pick, P_next, {{t, 1.0}}, t, r);
                    } else {
                        keep = t == t_next;
                        r = t_next;
                    }
                    if (!keep) {
                        seq.push_back(r);
                        emit(r, tok_prob());
                        rejected = true;
                        std::lock_guard<std::mutex> lk(pm);
                        k_cur = std::max(std::min(2, k_look), n_kept + 1);
                        restart_at(r);
                        break;
                    }
                    n_kept++;
                    seq.push_back(t);
                    emit(t, tok_prob());
                }
                if (ssamp) {
                    const float * lg = llama_get_logits_ith(last, i);
                    P_next = pick.probs(k_out > 0 ? pick.top_of_topk(lg, k_out) : pick.top_of(lg, n_vocab));
                } else {
                    t_next = pick_row(i);
                }
            }
            gs.n_draft += n_guess;
            gs.n_acc   += n_kept;
            if (!rejected) {
                std::lock_guard<std::mutex> lk(pm);
                in_flight = std::max(0, in_flight - 1);
                if (n_guess > 0) {
                    k_cur = std::min(k_look, 2*k_cur);
                }
                pcv.notify_all();
            }
        }
        {
            std::lock_guard<std::mutex> lk(pm);
            stop = true;
            pcv.notify_all();
        }
        for (auto & t : th) {
            t.join();
        }
        if (!ok || failed) {
            return false;
        }
        // decoded: positions below seq.size() - 1; drop the guesses still in the stages
        p = (llama_pos) seq.size() - 1;
        x = seq.back();
        for (auto & s : st) {
            if (!stage_seq_rm(s, p)) {
                return false;
            }
        }
        return true;
    }

    // smpl: the request needs llama.cpp's own sampler (grammar, penalties, ...): the last stage returns full logits rows
    // for it. MTP drafts still run: each row is sampled with smpl (grammar included) and a draft is kept only when it
    // is the sampled token, so smpl only ever accepts tokens that are output. Prompt-lookup drafts stay off for it.
    // n_probs > 0: each token comes with its logprobs, no drafts.
    bool generate(const std::vector<llama_token> & prompt, picker & pick, int n_max,
            const tok_fn & on_tok, gen_stats & gs, common_sampler * smpl = nullptr, int n_probs = 0, bool post_probs = false,
            const std::vector<media_in> * md = nullptr) {
        struct topk_guard {
            engine & e;
            ~topk_guard() { e.set_topk(e.out_k); }
        } tg_guard{*this};
        set_topk(smpl ? 0 : out_k);
        const int k_out = cur_k;
        const int n_draft_req = n_probs > 0 ? 0 : n_draft;
        seq_cache & sq = sc[0];

        const auto t0 = clk::now();
        const size_t L = prompt.size();
        const size_t a = prepare(prompt);
        gs.n_prompt = (int) L;
        gs.n_cache  = (int) a;
        if (!prefill(prompt, a, md)) {
            clear();
            return false;
        }
        gs.ms_prompt = ms_since(t0);

        tok_prob pr;
        auto pick_row = [&](int i) -> llama_token {
            llama_token t;
            if (smpl) {
                t = common_sampler_sample(smpl, last, i);
            } else {
                const float * row = llama_get_logits_ith(last, i);
                t = k_out > 0 ? pick.from_topk(row, k_out) : pick(row, n_vocab);
            }
            if (n_probs > 0) {
                pr = calc_prob(i, t, pick, smpl, n_probs, post_probs);
            }
            if (smpl) {
                common_sampler_accept(smpl, t, true);
            }
            return t;
        };
        std::vector<llama_token> seq = prompt; // prompt and generated tokens, index = position
        bool go = true;
        const tok_prob no_prob;
        auto emit = [&](llama_token t, const tok_prob & tp) {
            if (!go) {
                return;
            }
            gs.n_gen++;
            // on_tok sees an end token too, so the request can tell a natural stop from the length limit
            if (!on_tok(t, tp) || llama_vocab_is_eog(vocab, t) || (n_max >= 0 && gs.n_gen >= n_max) || g_stop) {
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
        emit(x, pr);

        if (n_draft_req == 0) {
            // with an MTP head but no drafts for this request: keep the head's entries in step with the stages
            const bool feed_mtp = m.ctx != nullptr;
            std::vector<llama_token> mt = {x};
            std::vector<std::vector<float>> mh = {sq.h_last};
            // prompt lookup: when the last 3 tokens appeared before, the tokens that followed them are drafted and
            // checked in one pass, kept like MTP drafts (speculative sampling keeps the output distribution)
            const bool use_dm = dm && dm_ok && !smpl && n_probs == 0 &&
                    std::none_of(prompt.begin(), prompt.end(), [](llama_token t) { return t < 0; });
            const int k_look = smpl || n_probs > 0 ? 0 : (use_dm ? std::min(dm->n_max, n_ubatch - 1) : n_look);
            const bool ssamp = spec_sample && pick.temp > 0.0f;
            const common_ngram_simple_config look_cfg = { (uint16_t) look_n, (uint16_t) std::max(k_look, 1) };
            int k_cur = k_look;
            const bool use_pipe = k_look > 0 && !use_dm && !feed_mtp && st.size() >= 2 && spec_pipe &&
                    !llama_model_is_recurrent(model) && !llama_model_is_hybrid(model);
            if (use_pipe) {
                if (!pipe_generate(seq, x, p, go, emit, gs, pick, pick_row, ssamp, k_out, look_cfg, k_look)) {
                    clear();
                    return false;
                }
            } else while (go && p + 1 < (llama_pos) n_ctx) {
                std::vector<llama_token> d;
                if (k_look > 0) {
                    seq.pop_back(); // the drafter takes the history and the last sampled token apart
                    d = use_dm ? dm->draft(seq, x, std::min<int>(k_cur, (int) n_ctx - (int) p - 2)) : look_draft(look_cfg, seq, x);
                    seq.push_back(x);
                    d.resize(std::min<size_t>(d.size(), (size_t) std::max(0, std::min<int>(k_cur, (int) n_ctx - (int) p - 2))));
                }
                const int n_d = (int) d.size();
                std::vector<llama_token> vt = {x};
                vt.insert(vt.end(), d.begin(), d.end());
                if (!chain_decode(st, vt, p, n_ubatch, n_hc, /*all_out*/ n_d > 0)) {
                    clear();
                    return false;
                }
                int n_acc = 0;
                llama_token bonus = -1;
                for (int i = 0; i <= n_d; ++i) {
                    const int row = n_d > 0 ? i : -1;
                    if (n_d > 0 && ssamp) {
                        const float * lg = llama_get_logits_ith(last, row);
                        const auto P = pick.probs(k_out > 0 ? pick.top_of_topk(lg, k_out) : pick.top_of(lg, n_vocab));
                        int r = -1;
                        if (i < n_d && spec_accept(pick, P, {{d[i], 1.0}}, d[i], r)) {
                            n_acc++;
                            continue;
                        }
                        bonus = i < n_d ? r : pick.sample(P);
                        break;
                    }
                    const llama_token t = pick_row(row);
                    if (i < n_d && t == d[i]) {
                        n_acc++;
                        continue;
                    }
                    bonus = t;
                    break;
                }
                if (n_d > 0) {
                    gs.n_draft += n_d;
                    gs.n_acc   += n_acc;
                    // all kept: allow longer drafts again; otherwise at most what was kept, at least 2
                    k_cur = n_acc == n_d ? std::min(k_look, 2*k_cur) : std::max(std::min(2, k_look), n_acc + 1);
                    if (n_acc < n_d) {
                        for (auto & s : st) {
                            if (!stage_seq_rm(s, p + n_acc + 1)) {
                                LOG_ERR("cascade-serve: stage [%d, %d) could not roll back to pos %d\n", s.il_begin, s.il_end, p + n_acc + 1);
                                clear();
                                return false;
                            }
                        }
                    }
                }
                gs.n_steps++;
                if (feed_mtp) {
                    for (int i = 0; i <= n_acc; ++i) {
                        const float * h = n_d > 0 ? llama_get_embeddings_nextn_ith(last, i) : llama_get_embeddings_nextn(last);
                        if (!h) {
                            LOG_ERR("cascade-serve: the last stage has no hidden rows\n");
                            clear();
                            return false;
                        }
                        mh.emplace_back(h, h + n_hc);
                    }
                }
                for (int i = 0; i <= n_acc; ++i) {
                    const llama_token t = i < n_acc ? d[i] : bonus;
                    seq.push_back(t);
                    if (feed_mtp) {
                        mt.push_back(t);
                    }
                    emit(t, i < n_acc ? no_prob : pr);
                }
                x = bonus;
                p += n_acc + 1;
            }
            gs.ctx_full = go;
            sq.mem.assign(seq.begin(), seq.begin() + p);
            if (feed_mtp) {
                // entries [L, p): token at its position with the target row of the token before it
                const size_t n_feed = (size_t) p - L;
                const size_t nb = std::max<size_t>(1, llama_n_batch(m.ctx));
                for (size_t off = 0; off < n_feed; off += nb) {
                    const size_t n = std::min(nb, n_feed - off);
                    std::vector<llama_token> tk(mt.begin() + off, mt.begin() + off + n);
                    std::vector<const float *> hp;
                    for (size_t i = 0; i < n; ++i) {
                        hp.push_back(mh[off + i].data());
                    }
                    if (!mtp_feed(m, tk, (llama_pos) (L + off), hp, false)) {
                        clear();
                        return false;
                    }
                }
                sq.h_last = mh[n_feed];
            } else {
                sq.h_last.clear();
            }
            gs.ms_gen = ms_since(tg);
            gs.timing = timing();
            return true;
        }

        // MTP: entries known to be right, fed to the MTP head at the start of the next draft
        std::vector<llama_token> pend_tok = {x};
        std::vector<std::vector<float>> pend_h = {sq.h_last};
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
            // with llama.cpp's sampler the drafts are greedy and checked by sampling each row (speculative sampling
            // needs the picker's distribution, which a grammar or penalties change)
            const bool ssamp = spec_sample && pick.temp > 0.0f && !smpl;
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
                    const auto P = pick.probs(k_out > 0 ? pick.top_of_topk(row, k_out) : pick.top_of(row, n_vocab));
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
                emit(d[i], no_prob);
            }
            seq.push_back(bonus);
            emit(bonus, no_prob);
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
        sq.mem.assign(seq.begin(), seq.begin() + p);
        sq.h_last = pend_h[p - pend_pos];
        gs.ms_gen = ms_since(tg);
        gs.timing = timing();
        return true;
    }

    //
    // --parallel N > 1: one engine thread serves N slots (sequence i = slot i). Each step decodes the next token of
    // every generating slot (with its MTP drafts) in one batch per draft length, then runs one prompt chunk of one
    // slot that is still reading its prompt (a span of chunks, pipelined, when no slot is generating), so a long
    // prompt delays the others by one chunk per step.
    //
    struct slot {
        llama_seq_id id = 0;
        int state = 0; // 0 idle, 1 prompt, 2 generating
        std::shared_ptr<job> j;
        size_t n_done = 0;               // prompt tokens in memory
        std::vector<size_t> cuts;        // prompt checkpoint positions
        std::vector<llama_token> seq;    // prompt and generated tokens
        llama_token x = LLAMA_TOKEN_NULL; // last sampled token, not decoded yet, at position p
        llama_pos p = 0;
        bool draft = false;              // this request uses MTP drafts
        // MTP entries known to be right, fed to the MTP head at the next draft or at the end
        std::vector<llama_token> pend_tok;
        std::vector<std::vector<float>> pend_h;
        llama_pos pend_pos = 0;
        clk::time_point t0, tg;
        int64_t last_use = 0;
    };
    std::vector<slot> slots;
    std::deque<std::shared_ptr<job>> queue;
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::thread loop_th;
    int64_t tick = 0;
    size_t prompt_rr = 0;
    int prompt_span = 8; // prompt chunks per step when no slot is generating

    void start_loop() {
        slots.assign(n_par, {});
        for (int i = 0; i < n_par; ++i) {
            slots[i].id = i;
        }
        prompt_span = std::max(1, env_int("CASCADE_PROMPT_SPAN", 8));
        loop_th = std::thread([this] { loop(); });
    }

    void stop_loop() {
        if (loop_th.joinable()) {
            g_stop = true;
            q_cv.notify_all();
            loop_th.join();
        }
    }

    // run one request on the engine thread; on_tok runs in the caller's thread
    bool submit(const std::shared_ptr<job> & j, const tok_fn & on_tok, gen_stats & gs, std::string & err) {
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            queue.push_back(j);
        }
        q_cv.notify_all();
        int n_seen = 0;
        bool stopped = false;
        for (;;) {
            std::unique_lock<std::mutex> lk(j->mtx);
            j->cv.wait(lk, [&] { return !j->out.empty() || j->done; });
            if (j->out.empty()) {
                break;
            }
            auto e = std::move(j->out.front());
            j->out.pop_front();
            lk.unlock();
            if (!stopped) {
                n_seen++;
                if (!on_tok(e.first, e.second)) {
                    stopped = true;
                    j->cancel = true;
                }
            }
        }
        gs = j->gs;
        gs.n_gen = n_seen;
        err = j->err;
        return j->ok;
    }

    size_t held(const slot & s) const {
        return s.state == 0 ? sc[s.id].mem.size() : s.state == 1 ? s.n_done : (size_t) s.p;
    }

    // make room for need more cells in the shared cache: drop the caches of idle slots, least recently used first
    bool room(size_t need) {
        size_t used = 0;
        for (const auto & s : slots) {
            used += held(s);
        }
        if (used + need <= n_ctx) {
            return true;
        }
        std::vector<slot *> idle;
        for (auto & s : slots) {
            if (s.state == 0 && !sc[s.id].mem.empty()) {
                idle.push_back(&s);
            }
        }
        std::sort(idle.begin(), idle.end(), [](const slot * a, const slot * b) { return a->last_use < b->last_use; });
        for (slot * s : idle) {
            used -= sc[s->id].mem.size();
            clear_seq(s->id);
            if (used + need <= n_ctx) {
                return true;
            }
        }
        return false;
    }

    // hand a new token to the request; true when the request is complete
    bool send(slot & s, llama_token t, tok_prob && pr) {
        job & j = *s.j;
        {
            std::lock_guard<std::mutex> lk(j.mtx);
            j.gs.n_gen++;
            j.out.emplace_back(t, std::move(pr));
        }
        j.cv.notify_all();
        return llama_vocab_is_eog(vocab, t) || (j.n_max >= 0 && j.gs.n_gen >= j.n_max) || j.cancel;
    }

    llama_token pick_tok(slot & s, int i, tok_prob & pr) {
        job & j = *s.j;
        llama_token t;
        if (j.smpl) {
            t = common_sampler_sample(j.smpl.get(), last, i);
        } else {
            const float * row = llama_get_logits_ith(last, i);
            t = cur_k > 0 ? j.pk.from_topk(row, cur_k) : j.pk(row, n_vocab);
        }
        if (j.n_probs > 0) {
            pr = calc_prob(i, t, j.pk, j.smpl.get(), j.n_probs, j.post_probs);
        }
        if (j.smpl) {
            common_sampler_accept(j.smpl.get(), t, true);
        }
        return t;
    }

    // feed the MTP head the entries [pend_pos, p) of a slot and keep the row of p - 1
    bool mtp_catch_up(slot & s) {
        if (!m.ctx) {
            return true;
        }
        const size_t n_feed = (size_t) (s.p - s.pend_pos);
        const size_t nb = std::max<size_t>(1, llama_n_batch(m.ctx));
        for (size_t off = 0; off < n_feed; off += nb) {
            const size_t n = std::min(nb, n_feed - off);
            std::vector<llama_token> tk(s.pend_tok.begin() + off, s.pend_tok.begin() + off + n);
            std::vector<const float *> hp;
            for (size_t i = 0; i < n; ++i) {
                hp.push_back(s.pend_h[off + i].data());
            }
            if (!mtp_feed(m, tk, s.pend_pos + (llama_pos) off, hp, false, s.id)) {
                return false;
            }
        }
        sc[s.id].h_last = n_feed < s.pend_h.size() ? s.pend_h[n_feed] : std::vector<float>();
        s.pend_tok.clear();
        s.pend_h.clear();
        s.pend_pos = s.p;
        return true;
    }

    void finish(slot & s) {
        job & j = *s.j;
        seq_cache & c = sc[s.id];
        if (s.state == 2) {
            c.mem.assign(s.seq.begin(), s.seq.begin() + s.p);
            j.gs.ms_gen = ms_since(s.tg);
            if (m.ctx && !mtp_catch_up(s)) {
                fail(s, "engine error: MTP update failed");
                return;
            }
            if (!m.ctx) {
                c.h_last.clear();
            }
        } else {
            c.mem.assign(j.prompt.begin(), j.prompt.begin() + s.n_done);
        }
        LOG_INF("cascade-serve: slot %d: prompt %d tokens (%d cached) %.0f ms | gen %d tokens %.1f t/s | drafts %d/%d%s\n", s.id,
                j.gs.n_prompt, j.gs.n_cache, j.gs.ms_prompt, j.gs.n_gen, j.gs.ms_gen > 0 ? 1000.0*j.gs.n_gen/j.gs.ms_gen : 0.0,
                j.gs.n_acc, j.gs.n_draft, j.cancel ? " (stopped by the client)" : "");
        {
            std::lock_guard<std::mutex> lk(j.mtx);
            j.done = true;
        }
        j.cv.notify_all();
        s.j.reset();
        s.state = 0;
        s.last_use = ++tick;
    }

    // the request fails and the slot's memory is dropped (a stage may hold tokens the others do not)
    void fail(slot & s, const std::string & err) {
        LOG_ERR("cascade-serve: slot %d: %s\n", s.id, err.c_str());
        job & j = *s.j;
        clear_seq(s.id);
        {
            std::lock_guard<std::mutex> lk(j.mtx);
            j.ok   = false;
            j.err  = err;
            j.done = true;
        }
        j.cv.notify_all();
        s.j.reset();
        s.state = 0;
        s.last_use = ++tick;
    }

    // a free slot for a prompt: the one that keeps the longest prefix of it, else the least recently used
    slot * free_slot(const std::vector<llama_token> & prompt) {
        slot * best = nullptr;
        size_t best_lcp = 0;
        for (auto & s : slots) {
            if (s.state != 0) {
                continue;
            }
            const auto & mem = sc[s.id].mem;
            size_t lcp = 0;
            while (lcp < mem.size() && lcp < prompt.size() && mem[lcp] == prompt[lcp]) {
                lcp++;
            }
            if (!best || lcp > best_lcp || (lcp == best_lcp && s.last_use < best->last_use)) {
                best = &s;
                best_lcp = lcp;
            }
        }
        return best;
    }

    void start(slot & s, const std::shared_ptr<job> & j) {
        s.j = j;
        s.state = 1;
        s.t0 = clk::now();
        s.draft = n_draft > 0 && !j->smpl && j->n_probs == 0;
        const size_t a = prepare(j->prompt, s.id);
        s.n_done = a;
        s.cuts = prompt_cuts(j->prompt, a);
        j->gs.n_prompt = (int) j->prompt.size();
        j->gs.n_cache  = (int) a;
    }

    // MTP drafts of every slot in ds, one MTP batch per draft position; d[i] and qd[i] get slot ds[i]'s drafts
    bool draft_all(const std::vector<slot *> & ds, std::vector<std::vector<llama_token>> & d,
            std::vector<std::vector<std::vector<std::pair<int, double>>>> & qd) {
        // long pending lists (a slot that could not draft for a while) go in first, all but their last entry
        for (slot * s : ds) {
            const size_t n = s->pend_tok.size();
            if (n > 8) {
                std::vector<llama_token> tk(s->pend_tok.begin(), s->pend_tok.end() - 1);
                std::vector<const float *> hp;
                for (size_t i = 0; i + 1 < n; ++i) {
                    hp.push_back(s->pend_h[i].data());
                }
                if (!mtp_feed(m, tk, s->pend_pos, hp, false, s->id)) {
                    return false;
                }
                s->pend_tok.erase(s->pend_tok.begin(), s->pend_tok.end() - 1);
                s->pend_h.erase(s->pend_h.begin(), s->pend_h.end() - 1);
                s->pend_pos += (llama_pos) (n - 1);
            }
        }
        std::vector<int32_t> idx(ds.size(), -1);
        {
            common_batch b(m.ctx);
            for (size_t k = 0; k < ds.size(); ++k) {
                slot & s = *ds[k];
                for (size_t i = 0; i < s.pend_tok.size(); ++i) {
                    const int32_t id = b.add(s.pend_tok[i], s.pend_pos + (llama_pos) i, s.id, i + 1 == s.pend_tok.size());
                    b.set_embd_state(id, { s.pend_h[i].data(), 1, (size_t) m.n_embd });
                    idx[k] = id;
                }
            }
            if (llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                LOG_ERR("cascade-serve: MTP decode of %zu slots failed\n", ds.size());
                return false;
            }
        }
        for (slot * s : ds) {
            s->pend_tok.clear();
            s->pend_h.clear();
        }
        d.assign(ds.size(), {});
        qd.assign(ds.size(), {});
        std::vector<bool> on(ds.size(), true);
        std::vector<std::vector<float>> rows(ds.size());
        for (int k = 0; k < n_draft; ++k) {
            for (size_t i = 0; i < ds.size(); ++i) {
                if (!on[i]) {
                    continue;
                }
                picker & pk = ds[i]->j->pk;
                const bool ssamp = spec_sample && pk.temp > 0.0f;
                const float * lg = llama_get_logits_ith(m.ctx, idx[i]);
                llama_token t;
                if (ssamp) {
                    qd[i].push_back(pk.probs(draft_k > 0 ? pk.top_of_topk(lg, draft_k) : pk.top_of(lg, n_vd)));
                    t = pk.sample(qd[i].back());
                } else {
                    t = draft_k > 0 ? argmax_topk(lg, draft_k) : argmax(lg, n_vd);
                }
                d[i].push_back(t);
                if (ssamp && spec_min_p > 0.0f) {
                    double q = 0;
                    for (const auto & e : qd[i].back()) {
                        q = e.first == t ? e.second : q;
                    }
                    on[i] = q >= spec_min_p;
                } else if (spec_min_p > 0.0f && draft_k == 0) {
                    double sum = 0;
                    for (int v = 0; v < n_vd; ++v) {
                        sum += std::exp((double) (lg[v] - lg[t]));
                    }
                    on[i] = 1.0/sum >= spec_min_p;
                }
                const float * h = llama_get_embeddings_nextn_ith(m.ctx, idx[i]);
                rows[i].assign(h, h + n_hc);
            }
            if (k + 1 == n_draft || std::none_of(on.begin(), on.end(), [](bool b) { return b; })) {
                break;
            }
            common_batch b(m.ctx);
            for (size_t i = 0; i < ds.size(); ++i) {
                if (on[i]) {
                    const int32_t id = b.add(d[i].back(), ds[i]->p + 1 + k, ds[i]->id, true);
                    b.set_embd_state(id, { rows[i].data(), 1, (size_t) m.n_embd });
                    idx[i] = id;
                }
            }
            if (llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                LOG_ERR("cascade-serve: MTP draft decode failed\n");
                return false;
            }
        }
        // drop the entries built on the MTP head's own rows, they are redone with target rows
        for (slot * s : ds) {
            llama_memory_seq_rm(llama_get_memory(m.ctx), s->id, s->p + 1, -1);
        }
        return true;
    }

    void step_gen() {
        for (auto & s : slots) {
            if (s.state == 2 && s.p + 1 >= (llama_pos) n_ctx) {
                s.j->gs.ctx_full = true;
                finish(s);
            }
        }
        for (;;) {
            size_t n = 0;
            slot * big = nullptr;
            for (auto & s : slots) {
                if (s.state == 2) {
                    n++;
                    big = !big || s.p > big->p ? &s : big;
                }
            }
            if (n == 0 || room(n*(size_t) (n_draft + 1))) {
                break;
            }
            // the shared cache is full: the longest generation stops as if it reached its context size
            big->j->gs.ctx_full = true;
            finish(*big);
        }
        std::vector<slot *> g, ds;
        for (auto & s : slots) {
            if (s.state == 2) {
                g.push_back(&s);
                if (s.draft && s.p + n_draft + 1 < (llama_pos) n_ctx) {
                    ds.push_back(&s);
                }
            }
        }
        if (g.empty()) {
            return;
        }
        std::vector<std::vector<llama_token>> dd;
        std::vector<std::vector<std::vector<std::pair<int, double>>>> qq;
        if (!ds.empty() && !draft_all(ds, dd, qq)) {
            for (slot * s : g) {
                fail(*s, "engine error: MTP draft failed");
            }
            return;
        }
        auto drafts_of = [&](const slot * s) -> int {
            for (size_t i = 0; i < ds.size(); ++i) {
                if (ds[i] == s) {
                    return (int) i;
                }
            }
            return -1;
        };
        // one verify batch per draft length: a ubatch needs the same token count for each sequence
        std::map<size_t, std::vector<slot *>> groups;
        for (slot * s : g) {
            const int k = drafts_of(s);
            groups[1 + (k >= 0 ? dd[k].size() : 0)].push_back(s);
        }
        for (auto & [len, gs_] : groups) {
            std::vector<llama_token> toks;
            std::vector<llama_pos> pos;
            std::vector<llama_seq_id> seqs;
            bool full = false;
            for (slot * s : gs_) {
                const int k = drafts_of(s);
                for (size_t i = 0; i < len; ++i) {
                    toks.push_back(i == 0 ? s->x : dd[k][i - 1]);
                    pos.push_back(s->p + (llama_pos) i);
                    seqs.push_back(s->id);
                }
                full = full || s->j->smpl != nullptr;
            }
            set_topk(full ? 0 : out_k);
            if (!chain_step(st, toks, pos, seqs, n_hc)) {
                for (slot * s : gs_) {
                    fail(*s, "engine error: decode failed");
                }
                continue;
            }
            for (size_t gi = 0; gi < gs_.size(); ++gi) {
                slot & s = *gs_[gi];
                job & j = *s.j;
                const int k = drafts_of(&s);
                const int b = (int) (gi*len);
                const int n_d = (int) len - 1;
                int n_acc = 0;
                llama_token bonus = LLAMA_TOKEN_NULL;
                tok_prob pr;
                try {
                    const bool ssamp = spec_sample && j.pk.temp > 0.0f;
                    for (int i = 0; i <= n_d; ++i) {
                        if (n_d > 0 && ssamp) {
                            const float * row = llama_get_logits_ith(last, b + i);
                            const auto P = j.pk.probs(cur_k > 0 ? j.pk.top_of_topk(row, cur_k) : j.pk.top_of(row, n_vocab));
                            if (i == n_d) {
                                bonus = j.pk.sample(P);
                                break;
                            }
                            int r = -1;
                            if (spec_accept(j.pk, P, qq[k][i], dd[k][i], r)) {
                                n_acc++;
                                continue;
                            }
                            bonus = r;
                            break;
                        }
                        const llama_token t = pick_tok(s, b + i, pr);
                        if (i < n_d && t == dd[k][i]) {
                            n_acc++;
                            continue;
                        }
                        bonus = t;
                        break;
                    }
                } catch (const std::exception & ex) {
                    fail(s, std::string("sampling failed: ") + ex.what());
                    continue;
                }
                if (n_d > 0) {
                    j.gs.n_draft += n_d;
                    j.gs.n_acc   += n_acc;
                    j.gs.n_steps++;
                }
                if (m.ctx) {
                    if (s.pend_tok.empty()) {
                        s.pend_pos = s.p + 1;
                    }
                    for (int i = 0; i <= n_acc; ++i) {
                        s.pend_tok.push_back(i < n_acc ? dd[k][i] : bonus);
                        const float * h = llama_get_embeddings_nextn_ith(last, b + i);
                        s.pend_h.emplace_back(h, h + n_hc);
                    }
                }
                if (n_acc < n_d) {
                    bool ok = true;
                    for (auto & stg : st) {
                        ok = ok && stage_seq_rm(stg, s.p + n_acc + 1, s.id);
                    }
                    if (!ok) {
                        fail(s, "engine error: roll back failed");
                        continue;
                    }
                }
                std::vector<llama_token> nt;
                for (int i = 0; i < n_acc; ++i) {
                    nt.push_back(dd[k][i]);
                }
                nt.push_back(bonus);
                for (llama_token t : nt) {
                    s.seq.push_back(t);
                }
                s.p += n_acc + 1;
                s.x = bonus;
                bool done = false;
                for (size_t i = 0; i < nt.size() && !done; ++i) {
                    done = send(s, nt[i], i + 1 == nt.size() ? std::move(pr) : tok_prob());
                }
                if (done) {
                    finish(s);
                }
            }
        }
    }

    void step_prompt(slot & s, bool others) {
        job & j = *s.j;
        const size_t L = j.prompt.size();
        size_t next_cut = L;
        for (size_t c : s.cuts) {
            if (c > s.n_done) {
                next_cut = c;
                break;
            }
        }
        size_t e = std::min(next_cut, s.n_done + (size_t) n_ubatch*(others ? 1 : prompt_span));
        if (ck_max > 0) {
            const size_t mk = (s.n_done/ck_every + 1)*(size_t) ck_every;
            e = std::min(e, mk);
        }
        if (!room(e - s.n_done)) {
            fail(s, "the context is full: the active requests together need more than n_ctx = " + std::to_string(n_ctx) + " tokens");
            return;
        }
        const bool fin = e == L;
        if (fin) {
            set_topk(j.smpl ? 0 : out_k);
        }
        const std::vector<llama_token> seg(j.prompt.begin() + s.n_done, j.prompt.begin() + e);
        seq_cache & c = sc[s.id];
        bool ok;
        if (m.ctx) {
            // the MTP head sees each prompt token with the target row of the token before it
            std::vector<float> h_prev = s.n_done > 0 && !c.h_last.empty() ? c.h_last : m.zero;
            const size_t base = s.n_done;
            auto feed = [&](size_t off, int n) {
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
                const bool r = mtp_feed(m, tk, (llama_pos) (base + off), hp, false, s.id);
                h_prev.assign(h + (size_t) (n - 1)*n_hc, h + (size_t) n*n_hc);
                return r;
            };
            ok = pipe_decode(st, seg, (llama_pos) s.n_done, n_ubatch, n_hc, feed, nullptr, nullptr, s.id);
            c.h_last = h_prev;
        } else {
            ok = seg.size() > (size_t) n_ubatch ?
                pipe_decode(st, seg, (llama_pos) s.n_done, n_ubatch, n_hc, nullptr, nullptr, nullptr, s.id) :
                chain_decode(st, seg, (llama_pos) s.n_done, n_ubatch, n_hc, false, s.id);
        }
        if (!ok) {
            fail(s, "engine error: prompt decode failed");
            return;
        }
        s.n_done = e;
        if (!fin) {
            if (std::find(s.cuts.begin(), s.cuts.end(), e) != s.cuts.end() || (ck_max > 0 && e % ck_every == 0)) {
                save_ckpt((llama_pos) e, c.h_last, s.id);
            }
            return;
        }
        j.gs.ms_prompt = ms_since(s.t0);
        s.seq = j.prompt;
        s.p = (llama_pos) L;
        s.tg = clk::now();
        s.state = 2;
        llama_token t;
        tok_prob pr;
        try {
            t = pick_tok(s, -1, pr);
        } catch (const std::exception & ex) {
            fail(s, std::string("sampling failed: ") + ex.what());
            return;
        }
        s.seq.push_back(t);
        s.x = t;
        s.pend_tok = {t};
        s.pend_h = {c.h_last};
        s.pend_pos = s.p;
        if (send(s, t, std::move(pr))) {
            finish(s);
        }
    }

    void loop() {
        while (!g_stop) {
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                const bool busy = std::any_of(slots.begin(), slots.end(), [](const slot & s) { return s.state != 0; });
                if (!busy) {
                    q_cv.wait_for(lk, std::chrono::milliseconds(200), [&] { return !queue.empty() || g_stop; });
                }
                while (!queue.empty() && !g_stop) {
                    slot * s = free_slot(queue.front()->prompt);
                    if (!s) {
                        break;
                    }
                    auto j = queue.front();
                    queue.pop_front();
                    lk.unlock();
                    start(*s, j);
                    lk.lock();
                }
            }
            for (auto & s : slots) {
                if (s.state != 0 && s.j->cancel) {
                    finish(s);
                }
            }
            step_gen();
            const bool gen = std::any_of(slots.begin(), slots.end(), [](const slot & s) { return s.state == 2; });
            for (size_t k = 0; k < slots.size(); ++k) {
                slot & s = slots[(prompt_rr + k) % slots.size()];
                if (s.state == 1) {
                    prompt_rr = (s.id + 1) % slots.size();
                    step_prompt(s, gen);
                    break;
                }
            }
        }
        // shutting down: fail what is left
        for (auto & s : slots) {
            if (s.state != 0) {
                fail(s, "the server is stopping");
            }
        }
        std::lock_guard<std::mutex> lk(q_mtx);
        for (auto & j : queue) {
            {
                std::lock_guard<std::mutex> lj(j->mtx);
                j->ok = false;
                j->err = "the server is stopping";
                j->done = true;
            }
            j->cv.notify_all();
        }
        queue.clear();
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

// why a request needs llama.cpp's own sampler on full logits rows ("compatible mode"), empty when the GPU top-k
// picker gives the same distribution: temperature, top-k up to out_k, top-p, min-p, seed, in the default order
static std::string compat_reason(const common_params_sampling & s, int out_k) {
    if (!common_grammar_value(s.grammar).empty()) {
        return "grammar";
    }
    if (!s.logit_bias.empty()) {
        return "logit_bias";
    }
    if (s.penalty_last_n != 0 && (s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f)) {
        return "penalties";
    }
    if (s.dry_multiplier != 0.0f && s.dry_penalty_last_n != 0) {
        return "dry";
    }
    if (s.mirostat != 0) {
        return "mirostat";
    }
    if (out_k > 0 && s.n_probs > 0) {
        return "logprobs"; // probabilities over the whole vocabulary, as stock reports them
    }
    if (!s.reasoning_budget_start.empty() && !s.reasoning_budget_end.empty() &&
            (s.grammar_lazy || s.reasoning_budget_tokens >= 0 || s.reasoning_control)) {
        return "reasoning budget";
    }
    if (s.temp <= 0.0f) {
        return ""; // greedy: the best token of the GPU top-k
    }
    if (s.top_k <= 0 || s.top_k > (out_k > 0 ? out_k : 64)) {
        return "top_k " + std::to_string(s.top_k);
    }
    if (s.typ_p < 1.0f) {
        return "typical_p";
    }
    if (s.xtc_probability > 0.0f && s.xtc_threshold <= 0.5f) {
        return "xtc";
    }
    if (s.top_n_sigma > 0.0f) {
        return "top_n_sigma";
    }
    if (s.dynatemp_range > 0.0f) {
        return "dynatemp";
    }
    if (s.adaptive_target >= 0.0f) {
        return "adaptive_p";
    }
    if (s.min_keep > 1) {
        return "min_keep";
    }
    if (s.samplers != common_params_sampling().samplers) {
        return "samplers";
    }
    return "";
}

// the model's recommended sampling (GGUF general.sampling.*) for what the command line did not set; a copy of
// common_init_sampler_from_model, which is static in common.cpp and runs only when common builds the context
static std::string sampling_from_model(const llama_model * model, common_params_sampling & sp) {
    const uint64_t config = sp.user_sampling_config;
    std::string got;
    auto meta = [&](llama_model_meta_key k, char * buf, size_t n) {
        return llama_model_meta_val_str(model, llama_model_meta_key_str(k), buf, n) > 0;
    };
    auto get_int32 = [&](llama_model_meta_key k, const char * name, int32_t & dst, uint64_t flag) {
        char buf[64] = {0};
        if (!(config & flag) && meta(k, buf, sizeof(buf))) {
            char * end = nullptr;
            const int32_t v = strtol(buf, &end, 10);
            if (end && end != buf) {
                dst = v;
                got += std::string(got.empty() ? "" : ", ") + name + " " + buf;
            }
        }
    };
    auto get_float = [&](llama_model_meta_key k, const char * name, float & dst, uint64_t flag) {
        char buf[128] = {0};
        if (!(config & flag) && meta(k, buf, sizeof(buf))) {
            char * end = nullptr;
            const float v = strtof(buf, &end);
            if (end && end != buf) {
                dst = v;
                got += std::string(got.empty() ? "" : ", ") + name + " " + buf;
            }
        }
    };
    using cfg = common_params_sampling_config;
    if (!(config & cfg::COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS)) {
        char buf[512] = {0};
        if (meta(LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE, buf, sizeof(buf))) {
            const std::vector<std::string> names = string_split<std::string>(std::string(buf), ';');
            if (!names.empty()) {
                sp.samplers = common_sampler_types_from_names(names);
                got += std::string(got.empty() ? "" : ", ") + "samplers " + buf;
            }
        }
    }
    get_int32(LLAMA_MODEL_META_KEY_SAMPLING_TOP_K,           "top_k",           sp.top_k,           cfg::COMMON_PARAMS_SAMPLING_CONFIG_TOP_K);
    get_float(LLAMA_MODEL_META_KEY_SAMPLING_TOP_P,           "top_p",           sp.top_p,           cfg::COMMON_PARAMS_SAMPLING_CONFIG_TOP_P);
    get_float(LLAMA_MODEL_META_KEY_SAMPLING_MIN_P,           "min_p",           sp.min_p,           cfg::COMMON_PARAMS_SAMPLING_CONFIG_MIN_P);
    get_float(LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY, "xtc_probability", sp.xtc_probability, cfg::COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY);
    get_float(LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD,   "xtc_threshold",   sp.xtc_threshold,   cfg::COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD);
    get_float(LLAMA_MODEL_META_KEY_SAMPLING_TEMP,            "temp",            sp.temp,            cfg::COMMON_PARAMS_SAMPLING_CONFIG_TEMP);
    get_int32(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N,  "penalty_last_n",  sp.penalty_last_n,  cfg::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N);
    get_float(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT,  "penalty_repeat",  sp.penalty_repeat,  cfg::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT);
    get_int32(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT,        "mirostat",        sp.mirostat,        cfg::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT);
    get_float(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU,    "mirostat_tau",    sp.mirostat_tau,    cfg::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU);
    get_float(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA,    "mirostat_eta",    sp.mirostat_eta,    cfg::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA);
    return got;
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

#ifdef _WIN32
// Started with no console (by a service or an agent), Windows gives this process a console window of its own. A
// probe or stage server runs in the background: that window only invites a stray Ctrl+C or close, which stops the
// run, and output written to it is lost (the caller's redirect does not reach a new console). Let it go; output
// goes to --log-file. A console shared with a shell or a parent (started from a terminal) is kept.
static void cascade_release_own_console() {
    DWORD pids[2];
    if (GetConsoleWindow() != nullptr && GetConsoleProcessList(pids, 2) == 1) {
        FreeConsole();
    }
}
#endif

int main(int argc, char ** argv) {
    // one binary: --cascade-stage runs the remote stage server, --cascade-run the test harness, --cascade-probe the
    // per-card layer timing for the layout planner
    if (argc > 1 && (strcmp(argv[1], "--cascade-stage") == 0 || strcmp(argv[1], "--cascade-run") == 0 ||
                     strcmp(argv[1], "--cascade-probe") == 0)) {
        const std::string mode = argv[1];
#ifdef _WIN32
        if (mode != "--cascade-run") {
            cascade_release_own_console();
        }
#endif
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
    cascade_network_load(params);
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
    // -np / --parallel: slots served together (-1, the default, is one slot)
    const int n_par = std::max(1, params.n_parallel);

    // the layout: -ts, --cascade-gpu-layers (which writes -ts) or --cascade-ts / CASCADE_TS; else llama.cpp's own split
    bool ts_set = false;
    for (float v : params.tensor_split) {
        ts_set = ts_set || v != 0.0f;
    }
    if (!ts_set && getenv("CASCADE_TS") && *getenv("CASCADE_TS")) {
        const std::string ts = getenv("CASCADE_TS");
        size_t i = 0, p = 0;
        while (p < ts.size() && i < 128) {
            size_t q = ts.find(',', p);
            params.tensor_split[i++] = std::stof(ts.substr(p, q == std::string::npos ? std::string::npos : q - p));
            p = q == std::string::npos ? ts.size() : q + 1;
        }
        ts_set = true;
        LOG_INF("cascade-serve: tensor split %s (--cascade-ts)\n", ts.c_str());
    }
    if (!ts_set && !getenv("CASCADE_SPLIT")) {
        LOG_INF("cascade-serve: no layout given (-ts, --cascade-gpu-layers, --cascade-ts): llama.cpp's own layer split; "
                "cascade/tools/cascade-plan.py measures the cards and writes a launch script with --cascade-gpu-layers\n");
    }

    httplib::Server svr;
    g_svr = &svr;
    svr.set_read_timeout(params.timeout_read);
    svr.set_write_timeout(params.timeout_write);
    if (n_par > 1) {
        // one HTTP thread per waiting client at least; httplib's default pool may be smaller than the slots
        svr.new_task_queue = [n_par] { return new httplib::ThreadPool((size_t) std::max(8, 2*n_par + 4)); };
    }

    std::unique_ptr<common_init_result> init;
    std::unique_ptr<engine> eng;
    server_chat_params chat_opt;
    std::vector<llama_logit_bias> logit_bias_eog;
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
        {
            const std::string got = sampling_from_model(model, params.sampling);
            LOG_INF("cascade-serve: sampling defaults from the model: %s\n", got.empty() ? "none" : got.c_str());
        }
        auto e = std::make_unique<engine>(params);
        if (!e->init(model, n_draft, n_par)) {
            std::exit(1);
        }
        if (!params.speculative.draft.mparams.path.empty()) {
            // -md: a separate draft model on this machine; a model with MTP drafts keeps those
            if (e->n_draft > 0) {
                LOG_WRN("cascade-serve: the model drafts with its MTP head, the draft model %s is not loaded\n",
                        params.speculative.draft.mparams.path.c_str());
            } else if (!e->dm_ok) {
                LOG_WRN("cascade-serve: no draft model with several slots, or a recurrent model with remote stages "
                        "(they keep too few states to roll back drafts): %s is not loaded\n", params.speculative.draft.mparams.path.c_str());
            } else {
                auto d = std::make_unique<draft_model>();
                if (d->load(params, model, (int) e->n_ctx)) {
                    LOG_INF("cascade-serve: draft model %s, up to %d drafts a step (instead of prompt lookup), its context %d\n",
                            params.speculative.draft.mparams.path.c_str(), d->n_max, d->n_ctx);
                    e->dm = std::move(d);
                } else {
                    LOG_WRN("cascade-serve: drafting without the draft model\n");
                }
            }
        }
        if (!params.mmproj.path.empty() && !params.no_mmproj) {
            // --mmproj: images (and audio) are encoded here, on the card of the last layers unless --mmproj-device
            // or CASCADE_MMPROJ_GPU=i says otherwise (the planner's --mmproj budgets it on that card)
            if (n_par > 1) {
                LOG_WRN("cascade-serve: media input needs --parallel 1, %s is not loaded\n", params.mmproj.path.c_str());
            } else {
                mtmd_context_params mp = mtmd_context_params_default();
                mp.use_gpu          = params.mmproj_use_gpu;
                mp.device           = params.mmproj_device;
                mp.print_timings    = false;
                mp.n_threads        = params.cpuparams.n_threads;
                mp.flash_attn_type  = params.flash_attn_type;
                mp.warmup           = params.warmup;
                mp.image_min_tokens = params.image_min_tokens;
                mp.image_max_tokens = params.image_max_tokens;
                mp.media_marker     = get_media_marker();
                if (mp.use_gpu && !params.mmproj_device_set) {
                    // common_params_parse defaults the encoder to the FIRST --device, which in a planned layout is the
                    // card of the first layers and often the fullest one; only an explicit --mmproj-device is kept
                    mp.device = nullptr;
                    // the planner budgets the encoder on the card of the last layers; check it really has room
                    // (a plan made before the mmproj was added has none) and otherwise take the card with the most
                    // free memory, or the CPU, instead of failing the whole load on a cudaMalloc
                    size_t need = 0;
                    {
                        FILE * f = std::fopen(params.mmproj.path.c_str(), "rb");
                        if (f) { std::fseek(f, 0, SEEK_END); need = (size_t) std::max(0L, std::ftell(f)); std::fclose(f); }
                    }
                    need += (size_t) env_int("CASCADE_MMPROJ_BUF_MIB", 1024) << 20; // encoder compute buffer, a large image
                    const int n_dev = llama_cascade_n_devices(model);
                    int want = env_int("CASCADE_MMPROJ_GPU", -1);
                    if (want < 0) {
                        for (int il = llama_model_n_layer(model) - 1; il >= 0 && want < 0; --il) {
                            want = llama_cascade_layer_dev(model, il);
                        }
                    }
                    // try the card of the last layers first, then the others by free memory; a card is taken only
                    // if a buffer of the encoder's size really allocates there (free memory alone has misled us),
                    // and these lines go straight to stderr so a crash later in the load cannot swallow them
                    std::vector<std::pair<size_t, int>> order;
                    for (int i = 0; i < n_dev; ++i) {
                        char name[256] = {0}, desc[256] = {0};
                        size_t fr = 0, tot = 0;
                        if (!llama_cascade_dev_info(model, i, name, sizeof(name), desc, sizeof(desc), &fr, &tot)) {
                            continue;
                        }
                        std::fprintf(stderr, "cascade-serve: media encoder candidate %d %s: %zu MiB free, needs %zu MiB%s\n", i,
                                     name, fr >> 20, need >> 20, i == want ? " (card of the last layers)" : "");
                        order.push_back({ i == want ? SIZE_MAX : fr, i });
                    }
                    std::sort(order.begin(), order.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
                    int pick = -1;
                    char pick_name[256] = {0};
                    for (const auto & o : order) {
                        char name[256] = {0}, desc[256] = {0};
                        size_t fr = 0, tot = 0;
                        llama_cascade_dev_info(model, o.second, name, sizeof(name), desc, sizeof(desc), &fr, &tot);
                        ggml_backend_dev_t dev = ggml_backend_dev_by_name(name);
                        if (!dev) {
                            continue;
                        }
                        ggml_backend_buffer_t trial = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), need);
                        if (trial) {
                            ggml_backend_buffer_free(trial);
                            pick = o.second;
                            std::snprintf(pick_name, sizeof(pick_name), "%s", name);
                            break;
                        }
                        std::fprintf(stderr, "cascade-serve: no room for the media encoder on %s\n", name);
                    }
                    if (pick >= 0) {
                        if (pick != want) {
                            std::fprintf(stderr, "cascade-serve: WARNING the card of the last layers has no room for the media"
                                         " encoder (re-tune with the mmproj so the plan budgets it)\n");
                        }
                        mp.device = ggml_backend_dev_by_name(pick_name);
                        std::fprintf(stderr, "cascade-serve: media encoder goes on %s\n", pick_name);
                    } else {
                        std::fprintf(stderr, "cascade-serve: WARNING no card has %zu MiB free for the media encoder, encoding"
                                     " images on the CPU (re-tune with the mmproj so the plan budgets it)\n", need >> 20);
                        mp.use_gpu = false;
                    }
                    std::fflush(stderr);
                }
                e->mctx.reset(mtmd_init_from_file(params.mmproj.path.c_str(), model, mp));
                if (!e->mctx) {
                    LOG_ERR("cascade-serve: failed to load the media encoder %s\n", params.mmproj.path.c_str());
                    std::exit(1);
                }
                LOG_INF("cascade-serve: media encoder %s on %s: images %s, audio %s\n", params.mmproj.path.c_str(),
                        mp.device ? ggml_backend_dev_name(mp.device) : (mp.use_gpu ? "the default device" : "the CPU"),
                        mtmd_support_vision(e->mctx.get()) ? "yes" : "no", mtmd_support_audio(e->mctx.get()) ? "yes" : "no");
            }
        }
        for (llama_token i = 0; i < e->n_vocab; i++) {
            if (llama_vocab_is_eog(e->vocab, i)) {
                logit_bias_eog.push_back({i, -INFINITY});
            }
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
            chat_opt.allow_image = e->mctx && mtmd_support_vision(e->mctx.get());
            chat_opt.allow_audio = e->mctx && mtmd_support_audio(e->mctx.get());
            chat_opt.allow_video = false;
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
            e->generate(toks, pw, 8, [](llama_token, const tok_prob &) { return true; }, gw);
            e->clear();
            LOG_INF("cascade-serve: warm-up %zu prompt tokens and %d generated in %.0f ms\n", toks.size(), gw.n_gen, ms_since(t_w));
        }
        if (n_par > 1) {
            e->start_loop();
            LOG_INF("cascade-serve: %d slots share the context of %u tokens\n", n_par, e->n_ctx);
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

    // an exception in a handler must not become an empty 500
    svr.set_exception_handler([&](const httplib::Request &, httplib::Response & res, std::exception_ptr ep) {
        std::string msg = "unknown error";
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception & ex) {
            msg = ex.what();
        } catch (...) {
        }
        LOG_ERR("cascade-serve: request failed: %s\n", msg.c_str());
        send_json(res, error_json(500, msg, "server_error"), 500);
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
            {"total_slots", eng->n_par},
            {"model_path", params.model.path},
            {"model_alias", model_name},
            {"chat_template", common_chat_templates_source(chat_opt.tmpls.get())},
            {"modalities", json{{"vision", chat_opt.allow_image}, {"video", false}, {"audio", chat_opt.allow_audio}}},
            {"media_marker", get_media_marker()},
            {"build_info", std::string(llama_build_info()) + "-cascade"},
        });
    });

    auto chat = [&](const httplib::Request & req, httplib::Response & res) {
        // parse with llama-server's code: the chat session, then the sampling fields as a llama-server task
        auto sess = std::make_shared<common_chat_session>();
        auto tp   = std::make_shared<task_params>();
        bool stream = false, include_usage = false;
        // /v1/messages: llama-server's Anthropic conversion in, its Anthropic formatting out
        const bool anth = req.path.rfind("/v1/messages", 0) == 0;
        std::vector<raw_buffer> files;
        try {
            json body = json::parse(req.body);
            if (anth) {
                body = server_chat_convert_anthropic_to_oai(body);
            }
            stream = json_value(body, "stream", false);
            include_usage = json_value(json_value(body, "stream_options", json::object()), "include_usage", false);
            json lp = oaicompat_chat_params_parse(eng->vocab, body, chat_opt, files, *sess);
            if (!files.empty() && !eng->mctx) {
                throw std::invalid_argument("images and audio need --mmproj on llama-cascade-server");
            }
            *tp = server_schema::eval_llama_cmpl_schema(eng->vocab, params, logit_bias_eog, lp);
            if (sess->has_template()) {
                sess->apply_sampling(tp->sampling);
                tp->antiprompt.insert(tp->antiprompt.end(), sess->additional_stops().begin(), sess->additional_stops().end());
            }
            if (tp->n_cmpl > 1) {
                throw std::invalid_argument("n > 1 is not supported by llama-cascade-server");
            }
        } catch (const std::exception & ex) {
            send_json(res, error_json(400, ex.what(), "invalid_request_error"), 400);
            return;
        }

        auto prompt = std::make_shared<std::vector<llama_token>>();
        auto media  = std::make_shared<std::vector<media_in>>();
        size_t extra = 0; // cells the media take beyond their positions
        if (files.empty()) {
            *prompt = common_tokenize(eng->vocab, sess->prompt().str(), true, true);
        } else {
            try {
                server_tokens stoks = process_mtmd_prompt(eng->mctx.get(), sess->prompt().str(), files, mtmd_helper_init_opt_default(), false);
                const server_tokens & tl = stoks;
                for (size_t i = 0; i < tl.size();) {
                    if (tl[i] != LLAMA_TOKEN_NULL) {
                        prompt->push_back(tl[i++]);
                        continue;
                    }
                    const mtmd_input_chunk * ch = stoks.find_chunk(i).get();
                    if (mtmd_decode_use_non_causal(eng->mctx.get(), ch)) {
                        throw std::invalid_argument("this media encoder needs non-causal attention, which llama-cascade-server does not run");
                    }
                    media_in mi;
                    mi.at    = prompt->size();
                    mi.n_pos = mtmd_input_chunk_get_n_pos(ch);
                    mi.chunk.reset(mtmd_input_chunk_copy(ch));
                    const size_t nt = mtmd_input_chunk_get_n_tokens(ch);
                    extra += nt - (size_t) mi.n_pos;
                    // the placeholder: a negative id from the media hash, so the prompt cache reuses only the same media
                    const char * cid = mtmd_input_chunk_get_id(ch);
                    uint32_t h = 2166136261u;
                    for (const char * q = cid ? cid : ""; *q; ++q) {
                        h = (h ^ (uint8_t) *q)*16777619u;
                    }
                    h = (h ^ (uint32_t) media->size())*16777619u;
                    prompt->insert(prompt->end(), (size_t) mi.n_pos, -(llama_token) (1 + (h & 0x3fffffffu)));
                    media->push_back(std::move(mi));
                    i += nt;
                }
            } catch (const std::exception & ex) {
                send_json(res, error_json(400, ex.what(), "invalid_request_error"), 400);
                return;
            }
            if (prompt->empty() || (*prompt)[prompt->size() - 1] < 0) {
                send_json(res, error_json(400, "the prompt must end with text after its media", "invalid_request_error"), 400);
                return;
            }
        }
        if (prompt->empty() || prompt->size() + extra + 1 >= eng->n_ctx) {
            send_json(res, error_json(400, "the request exceeds the available context size (" + std::to_string(prompt->size() + extra) +
                " tokens, n_ctx " + std::to_string(eng->n_ctx) + "), try increasing it", "exceed_context_size_error"), 400);
            return;
        }

        // sampling: the GPU top-k picker when it gives llama.cpp's result, else llama.cpp's sampler on full logits rows
        const auto & sp = tp->sampling;
        uint32_t seed = sp.seed;
        if (seed == LLAMA_DEFAULT_SEED) {
            seed = std::random_device{}();
        }
        auto pk = std::make_shared<picker>(sp.temp, sp.top_k, sp.top_p, seed);
        pk->min_p = sp.min_p;
        if (pk->top_k <= 0) {
            pk->top_k = eng->n_vocab;
        }
        std::shared_ptr<common_sampler> smpl;
        const std::string why = compat_reason(sp, eng->out_k);
        if (!why.empty()) {
            common_params_sampling s2 = sp;
            s2.backend_sampling = false;
            try {
                smpl.reset(common_sampler_init(eng->model, s2), common_sampler_free);
            } catch (const std::exception & ex) {
                send_json(res, error_json(400, std::string("Failed to initialize samplers: ") + ex.what(), "invalid_request_error"), 400);
                return;
            }
            if (!smpl) {
                send_json(res, error_json(400, "Failed to initialize samplers", "invalid_request_error"), 400);
                return;
            }
            for (llama_token t : *prompt) {
                if (t >= 0) {
                    common_sampler_accept(smpl.get(), t, false);
                }
            }
            LOG_INF("cascade-serve: request needs llama.cpp's sampler (%s): full logits, drafts checked by it\n", why.c_str());
        }
        // media take more cells than positions: generation stops before the context is full
        const int n_room = (int) eng->n_ctx - (int) (prompt->size() + extra) - 1;
        const int n_max = media->empty() ? tp->n_predict : (tp->n_predict < 0 ? n_room : std::min(tp->n_predict, n_room));
        const int n_probs = std::max(0, sp.n_probs);
        const bool post_probs = tp->post_sampling_probs;

        std::vector<std::string> stops;
        for (const auto & s : tp->antiprompt) {
            if (!s.empty()) {
                stops.push_back(s);
            }
        }
        const std::set<llama_token> preserved = sp.preserved_tokens;

        const std::string id = gen_chatcmplid();
        const int64_t created = (int64_t) std::time(nullptr);

        // the whole request: generation, stop strings, parsing; emit(json) sends one stream chunk
        const int n_prompt_in = (int) prompt->size();
        auto run = [&eng, &eng_mtx, sess, prompt, media, pk, smpl, n_max, n_probs, post_probs, stops, preserved, id, created, model_name, stream,
                    include_usage, anth, n_prompt_in]
                (const std::function<bool(const json &)> & emit, json * final_out) {
            common_chat_input gen_in;
            size_t sent = 0;
            bool stopped_word = false, stopped_eos = false, client_gone = false;
            std::string err, stop_word;
            bool a_think = false, a_text = false; // Anthropic content blocks already opened
            std::vector<std::string> tc_ids;
            common_chat_msg prev = sess->msg();
            std::vector<completion_token_output> probs_all; // logprobs of every token
            size_t probs_sent = 0;                          // of those, already in a stream chunk
            auto probs_json = [&](size_t from) {
                return json{{"content", completion_token_output::probs_vector_to_json(
                    std::vector<completion_token_output>(probs_all.begin() + from, probs_all.end()), post_probs)}};
            };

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
                const auto diffs = common_chat_msg_diff::compute_diffs(prev, cur);
                if (anth) {
                    server_task_result_cmpl_partial p;
                    p.res_type = TASK_RESPONSE_TYPE_ANTHROPIC;
                    p.n_decoded = 2; // message_start was sent before the first token
                    p.n_prompt_tokens = n_prompt_in;
                    p.n_prompt_tokens_cache = 0;
                    p.oaicompat_cmpl_id = id;
                    p.oaicompat_model = model_name;
                    p.oaicompat_msg_diffs = diffs;
                    p.thinking_block_started = a_think;
                    p.text_block_started = a_text;
                    p.anthropic_has_reasoning = !cur.reasoning_content.empty();
                    const json ev = p.to_json_anthropic();
                    for (const auto & d : diffs) {
                        a_think = a_think || !d.reasoning_content_delta.empty();
                        a_text  = a_text  || !d.content_delta.empty();
                    }
                    prev = cur;
                    return ev.empty() || emit(ev);
                }
                for (size_t i = 0; i < diffs.size(); ++i) {
                    json c = chunk(server_chat_msg_diff_to_json_oaicompat(diffs[i]), nullptr);
                    if (i + 1 == diffs.size() && probs_sent < probs_all.size()) {
                        c["choices"][0]["logprobs"] = probs_json(probs_sent);
                        probs_sent = probs_all.size();
                    }
                    if (!emit(c)) {
                        return false;
                    }
                }
                prev = cur;
                return true;
            };
            auto fail = [&](const std::string & msg) {
                const json e = error_json(500, msg, "server_error");
                if (stream) {
                    emit(anth ? json{{"event", "error"}, {"data", e}} : e);
                } else {
                    *final_out = e;
                }
            };
            if (stream && anth) {
                const json start = json{{"event", "message_start"}, {"data", {
                    {"type", "message_start"},
                    {"message", {
                        {"id", id}, {"type", "message"}, {"role", "assistant"}, {"content", json::array()}, {"model", model_name},
                        {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                        {"usage", {{"cache_read_input_tokens", 0}, {"input_tokens", n_prompt_in}, {"output_tokens", 0}}},
                    }},
                }}};
                if (!emit(start)) {
                    return;
                }
            } else if (stream && !emit(chunk(json{{"role", "assistant"}, {"content", nullptr}}, nullptr))) {
                return;
            }

            // an exception here would leave the engine in the middle of a request: stop the generation instead
            auto on_tok = [&](llama_token t, const tok_prob & tpr) {
                if (llama_vocab_is_eog(eng->vocab, t)) {
                    stopped_eos = true;
                    return false;
                }
                try {
                    const std::string piece = common_token_to_piece(eng->vocab, t, preserved.count(t) > 0);
                    if (n_probs > 0) {
                        completion_token_output o;
                        o.tok = t;
                        o.prob = tpr.set ? tpr.p : 1.0f;
                        o.text_to_send = piece;
                        for (const auto & e : tpr.top) {
                            o.probs.push_back({e.first, common_token_to_piece(eng->vocab, e.first, false), e.second});
                        }
                        probs_all.push_back(std::move(o));
                    }
                    gen_in.append(piece, t);
                    const std::string & text = gen_in.text;
                    size_t end = text.size();
                    for (const auto & s : stops) {
                        const size_t from = sent > s.size() ? sent - s.size() : 0;
                        const size_t at = text.find(s, from);
                        if (at != std::string::npos && at < end) {
                            end = at;
                            stop_word = s;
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
                } catch (const std::exception & ex) {
                    err = ex.what();
                    return false;
                }
                return true;
            };

            gen_stats gs;
            bool ok = true;
            if (eng->n_par > 1) {
                auto j = std::make_shared<job>(*pk);
                j->prompt = *prompt;
                j->smpl   = smpl;
                j->n_max  = n_max;
                j->n_probs = n_probs;
                j->post_probs = post_probs;
                std::string e;
                ok = eng->submit(j, on_tok, gs, e);
                if (!ok) {
                    err = e.empty() ? "engine error" : e;
                }
            } else {
                std::lock_guard<std::mutex> lk(eng_mtx);
                try {
                    ok = eng->generate(*prompt, *pk, n_max, on_tok, gs, smpl.get(), n_probs, post_probs, media.get());
                } catch (const std::exception & ex) {
                    eng->clear();
                    ok = false;
                    err = std::string("engine error: ") + ex.what();
                }
                if (!ok) {
                    LOG_ERR("cascade-serve: engine error, the prompt cache was cleared\n");
                    err = err.empty() ? "engine error" : err;
                }
            }
            if (!ok || !err.empty()) {
                fail(err);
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
            common_chat_msg msg;
            try {
                msg = sess->finish(sent < gen_in.size() ? gen_in.substr(sent) : common_chat_input());
            } catch (const std::exception & ex) {
                fail(std::string("the model output could not be parsed: ") + ex.what());
                return;
            }
            msg.set_tool_call_ids(tc_ids, gen_tool_call_id);
            const std::string finish = (stopped_word || stopped_eos) ? (msg.tool_calls.empty() ? "stop" : "tool_calls") : "length";
            if (anth) {
                if (stream && !push_diffs(msg)) {
                    return;
                }
                server_task_result_cmpl_final f;
                f.res_type = TASK_RESPONSE_TYPE_ANTHROPIC;
                f.stop = stopped_eos ? STOP_TYPE_EOS : (stopped_word ? STOP_TYPE_WORD : STOP_TYPE_LIMIT);
                f.stopping_word = stopped_eos ? std::string() : stop_word;
                f.n_decoded = gs.n_gen;
                f.n_prompt_tokens = gs.n_prompt;
                f.n_prompt_tokens_cache = gs.n_cache;
                f.oaicompat_cmpl_id = id;
                f.oaicompat_model = model_name;
                f.oaicompat_msg = msg;
                if (stream) {
                    emit(f.to_json_anthropic_stream()); // the diffs went out above: this closes the blocks and the message
                } else {
                    *final_out = f.to_json_anthropic();
                }
                return;
            }
            if (stream) {
                if (!push_diffs(msg)) {
                    return;
                }
                json last = chunk(json::object(), finish);
                if (probs_sent < probs_all.size()) {
                    last["choices"][0]["logprobs"] = probs_json(probs_sent);
                    probs_sent = probs_all.size();
                }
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
                json choice = json{{"finish_reason", finish}, {"index", 0}, {"message", msg.to_json_oaicompat()}};
                if (n_probs > 0) {
                    choice["logprobs"] = probs_json(0);
                }
                *final_out = json{
                    {"choices", json::array({choice})},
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
        res.set_chunked_content_provider("text/event-stream", [run, anth](size_t, httplib::DataSink & sink) {
            auto write = [&](const json & j) {
                const std::string s = anth ? format_anthropic_sse(j) : "data: " + j.dump() + "\n\n";
                return sink.write(s.data(), s.size());
            };
            try {
                run(write, nullptr);
            } catch (const std::exception & ex) {
                const json e = error_json(500, ex.what(), "server_error");
                write(anth ? json{{"event", "error"}, {"data", e}} : e);
            }
            if (!anth) {
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
            }
            sink.done();
            return true;
        });
    };
    svr.Post("/v1/chat/completions", chat);
    svr.Post("/chat/completions", chat);
    svr.Post("/v1/messages", chat);
    svr.Post("/v1/messages/count_tokens", [&](const httplib::Request & req, httplib::Response & res) {
        try {
            json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
            std::vector<raw_buffer> files;
            common_chat_session sess;
            oaicompat_chat_params_parse(eng->vocab, body, chat_opt, files, sess);
            size_t n = 0;
            if (files.empty()) {
                n = common_tokenize(eng->vocab, sess.prompt().str(), true, true).size();
            } else if (eng->mctx) {
                n = process_mtmd_prompt(eng->mctx.get(), sess.prompt().str(), files, mtmd_helper_init_opt_default(), false).size();
            } else {
                throw std::invalid_argument("images and audio need --mmproj on llama-cascade-server");
            }
            send_json(res, json{{"input_tokens", (int64_t) n}}, 200);
        } catch (const std::exception & ex) {
            send_json(res, error_json(400, ex.what(), "invalid_request_error"), 400);
        }
    });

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
