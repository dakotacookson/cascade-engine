// cascade-run: one request through the model split into stage contexts, one per card.
//
// mode chain   : stages run one after the other (same work as stock llama.cpp), output must match the reference
// env:
//   CASCADE_SPLIT=14,28   first layer of each stage after the first
//   CASCADE_REF=1         also run a normal full-model context and compare logits and tokens
//   CASCADE_PIPE=1        read the prompt one stage after the other, then pipelined, and compare
//   CASCADE_SERVE=<fifo>  load once, then run one test per line: split=16,27 ctx=16384 ref=1 pipe=1 n=32 prompt=FILE name=X
//
// usage: llama-cascade-run -m model.gguf [llama.cpp flags] -f prompt.txt -n 64

#include "cascade-args.h"
#include "cascade-load.h"
#include "cascade-core.h"

#include <memory>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

struct test_cfg {
    std::string split = "14,28";
    uint32_t    n_ctx = 0;     // 0 = from the command line
    bool        ref   = false; // also run a normal full-model context and compare
    bool        pipe  = false; // read the prompt twice: one stage after the other, then pipelined
    bool        early = false; // early-exit guesses after each stage
    bool        ple_host = false; // gather the engram rows on the host, no CPU split in the graph
    int         mtp   = 0;     // > 0: speculative generation with this many MTP drafts per step
    bool        cascade = false; // generation cascade: front stages run ahead on the MTP guess while the last stage checks
    int         nseq    = 0;     // > 0: every stage gets this many sequences in a unified cache (overhead check)
    int         pbranch = 1;     // pgen with a tree of guesses: the top B MTP candidates at each level (B > 1)
    bool        pgen    = false; // pipelined generation: each stage works on a different token, the front stages on MTP guesses
    bool        rank    = false; // log where the true token ranks among the MTP's top 4 (costs a vocab sort per draft)
    int         suffix  = 0;     // > 0: when the recent text repeats earlier text, draft up to this many tokens by copying it
    std::string ddump;           // MTP path: per guess at draft positions 1-2, the MTP hidden row, top-8 and the true token (binary)
    std::string dump;            // plain generation: write "step token hash-of-all-logits" lines here (bitwise compare across runs)
    int         draft_vocab = 0; // > 0: the MTP head scores only the first N token ids
    float       temp  = 1.0f;  // target sampling, default the farm settings: temp 1, top-k 20, top-p 0.95 (temp=0: greedy)
    int         top_k = 20;
    float       top_p = 0.95f;
    uint32_t    seed  = 1234;
    bool        gpu_topk = false; // the last stage picks the top k on the GPU, only k scores and ids come back
    bool        spec_cost  = false; // pick the draft count per step from measured cost and acceptance, 0 drafts allowed (Strata's STRATA_SPEC_COST)
    float       spec_min_p = 0.0f; // > 0: draft a further token only while the MTP head was this sure of the last one (Strata's --spec-min-p)
    bool        spec_sample = false; // speculative sampling: drafts drawn from the MTP head, kept with probability min(1, p/q)
    int         n_gen = 64;
    std::string prompt;
    std::string name;
};

// CASCADE_PROF=A:B calls cudaProfilerStart at decode step A and cudaProfilerStop at step B, for
// nsys --capture-range=cudaProfilerApi; the runtime is looked up at run time, no CUDA headers needed
static void prof_tick(int step) {
    static int a = -1, b = -1;
    static bool init = false;
    if (!init) {
        init = true;
        const char * e = getenv("CASCADE_PROF");
        if (e && sscanf(e, "%d:%d", &a, &b) != 2) {
            a = b = -1;
        }
    }
    if (step != a && step != b) {
        return;
    }
    using fn_t = int (*)();
    const char * name = step == a ? "cudaProfilerStart" : "cudaProfilerStop";
#ifdef _WIN32
    fn_t fn = nullptr;
    for (const char * dll : { "cudart64_12.dll", "cudart64_13.dll", "cudart64_110.dll" }) {
        if (HMODULE m = GetModuleHandleA(dll)) {
            fn = (fn_t) GetProcAddress(m, name);
            break;
        }
    }
#else
    auto fn = (fn_t) dlsym(RTLD_DEFAULT, name);
#endif
    LOG("cascade: profiler %s at step %d%s\n", step == a ? "start" : "stop", step, fn ? "" : " (no CUDA runtime found)");
    if (fn) {
        fn();
    }
}

static bool read_file(const std::string & path, std::string & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    out.clear();
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        out.append(buf, n);
    }
    fclose(f);
    return true;
}

// one test on an already loaded model: creates the stage contexts, runs, frees them
static int run_test(llama_model * model, common_params & params, const test_cfg & cfg) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_hc = llama_cascade_n_hc(model);
    const int n_layer = llama_model_n_layer(model);
    LOG("cascade: TEST %s: split %s, ctx %u, ref %d, pipe %d, early %d, ple_host %d, mtp %d, cascade %d, suffix %d, dvocab %d, temp %.2f top-k %d top-p %.2f seed %u, gpu_topk %d, min_p %.2f, cost %d, ssamp %d, n %d\n", cfg.name.c_str(), cfg.split.c_str(), cfg.n_ctx, cfg.ref, cfg.pipe, cfg.early, cfg.ple_host, cfg.mtp, cfg.cascade, cfg.suffix, cfg.draft_vocab, cfg.temp, cfg.top_k, cfg.top_p, cfg.seed, cfg.gpu_topk, cfg.spec_min_p, cfg.spec_cost, cfg.spec_sample, cfg.n_gen);
    cascade_setenv("CASCADE_PLE_HOST", cfg.ple_host ? "1" : "0");

    std::vector<int> bounds = {0};
    {
        std::string s = cfg.split;
        size_t p = 0;
        while (p < s.size()) {
            size_t q = s.find(',', p);
            bounds.push_back(std::stoi(s.substr(p, q == std::string::npos ? std::string::npos : q - p)));
            p = q == std::string::npos ? s.size() : q + 1;
        }
        bounds.push_back(-1);
    }

    llama_context_params cp = common_context_params_to_llama(params);
    if (cfg.n_ctx > 0) {
        cp.n_ctx = cfg.n_ctx;
    }
    const int n_ubatch = (int) cp.n_ubatch;

    // contexts of this test, freed on every exit path so a long-lived engine does not leak VRAM
    std::vector<stage> st;
    llama_context * ref = nullptr;
    struct guard_t {
        std::vector<stage> & st;
        llama_context *& ref;
        ~guard_t() {
            for (auto & s : st) {
                llama_free(s.ctx);
            }
            st.clear();
            if (ref) {
                llama_free(ref);
                ref = nullptr;
            }
        }
    } guard{st, ref};

    // GPU top-k on the last stage: not with the plain path's logit-by-logit reference compare or the early exit stats
    const bool spec_path = cfg.mtp > 0 || cfg.suffix > 0 || cfg.cascade;
    const int  out_k     = cfg.gpu_topk && (spec_path || !cfg.ref) && !cfg.early ? (cfg.temp > 0 ? cfg.top_k : 1) : 0;
    if (cfg.gpu_topk && out_k == 0) {
        LOG("cascade: gpu_topk ignored (the plain path's reference compare and early exit need full logits)\n");
    }

    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        stage s;
        s.il_begin = bounds[i];
        s.il_end   = bounds[i + 1];
        llama_context_params c = cp;
        c.cascade_il_begin = s.il_begin;
        c.cascade_il_end   = s.il_end;
        c.cascade_out_topk = i + 2 == bounds.size() ? out_k : 0;
        if (cfg.mtp > 0 || cfg.suffix > 0) {
            c.n_rs_seq = std::max(cfg.mtp, cfg.suffix); // roll back up to the longest draft
        }
        if (cfg.nseq > 0) {
            c.n_seq_max  = cfg.nseq;
            c.kv_unified = true;
        }
        if (cfg.pgen && cfg.pbranch > 1 && s.il_end >= 0 && s.il_end < n_layer) {
            // branching: the decided prefix, the B nodes of one level and the B*B of the next, a sequence each
            c.n_seq_max  = cfg.pbranch*cfg.pbranch + cfg.pbranch + 2;
            c.kv_unified = true;
        } else if (cfg.pgen && s.il_end >= 0 && s.il_end < n_layer) {
            // front stages: seq 1..4 hold the recurrent state saved before each token, by position % 4
            c.n_seq_max  = 5;
            c.kv_unified = true;
        } else if (cfg.cascade && s.il_end >= 0 && s.il_end < n_layer) {
            // front stages run the guess in its own ubatch: a second sequence holds the saved recurrent state
            c.n_seq_max  = 2;
            c.kv_unified = true;
        }
        s.ctx = llama_init_from_model(model, c);
        if (!s.ctx) {
            LOG_ERR("cascade: failed to create stage [%d, %d)\n", s.il_begin, s.il_end);
            return 1;
        }
        st.push_back(s);
        LOG_INF("cascade: stage %zu = layers [%d, %d)\n", i, s.il_begin, s.il_end < 0 ? n_layer : s.il_end);
    }

    // CASCADE_EARLY=1: each non-last stage also outputs logits of the output head applied to its stream
    const bool early = cfg.early;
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

    if (cfg.ref) {
        ref = llama_init_from_model(model, cp);
        if (!ref) {
            LOG_ERR("cascade: failed to create the reference context\n");
            return 1;
        }
    }

    std::vector<llama_token> prompt = common_tokenize(vocab, cfg.prompt, true, true);
    picker pick    (cfg.temp, cfg.top_k, cfg.top_p, cfg.seed);
    picker pick_ref(cfg.temp, cfg.top_k, cfg.top_p, cfg.seed);
    // target token from output row i of the last stage (full logits, or k scores + k ids with gpu_topk)
    auto pick_last = [&](llama_context * lc, int i) {
        const float * row = llama_get_logits_ith(lc, i);
        return out_k > 0 ? pick.from_topk(row, out_k) : pick(row, n_vocab);
    };
    if (cfg.n_ctx > 0 && prompt.size() + cfg.n_gen + 16 > cfg.n_ctx) {
        // keep the end of the prompt (the question is there), drop the start
        const size_t keep = cfg.n_ctx - cfg.n_gen - 16;
        LOG("cascade: prompt has %zu tokens, more than ctx %u allows with %d to generate: keeping the last %zu\n", prompt.size(), cfg.n_ctx, cfg.n_gen, keep);
        prompt.erase(prompt.begin() + 1, prompt.end() - (keep - 1)); // keep BOS
    }
    if (prompt.empty()) {
        LOG_ERR("cascade: empty prompt\n");
        return 1;
    }
    const int n_gen = cfg.n_gen;
    LOG_INF("cascade: prompt %zu tokens, generating %d, n_ctx %u, n_ubatch %d, n_hc %d\n", prompt.size(), n_gen, cp.n_ctx, n_ubatch, n_hc);

    if (cfg.mtp > 0 || cfg.cascade || cfg.suffix > 0 || cfg.pgen) {
        const int n_draft = std::max(1, cfg.mtp);
        llama_context * last = st.back().ctx;
        llama_set_embeddings_nextn(last, true, /*masked*/ false);

        mtp_state m;
        {
            llama_context_params c = cp;
            c.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            if (cfg.draft_vocab > 0) {
                cascade_setenv("CASCADE_DRAFT_VOCAB", std::to_string(cfg.draft_vocab).c_str());
            } else {
                cascade_unsetenv("CASCADE_DRAFT_VOCAB");
            }
            c.n_rs_seq = 0;
            if (cfg.pgen && cfg.pbranch > 1) {
                // the children guesses of B nodes in one batch, a sequence each
                c.n_seq_max  = cfg.pbranch + 1;
                c.kv_unified = true;
            }
            // at 262K the MTP layer's prompt compute buffer at ubatch 1024 (1.5 GiB) does not fit next to the last stage
            c.n_ubatch = std::min<uint32_t>(c.n_ubatch, 256);
            m.ctx = llama_init_from_model(model, c);
            if (!m.ctx) {
                LOG_ERR("cascade: failed to create the MTP context\n");
                return 1;
            }
            llama_set_embeddings_nextn(m.ctx, true, /*masked*/ true);
        }
        struct mtp_guard_t { llama_context * c; ~mtp_guard_t() { llama_free(c); } } mtp_guard{m.ctx};
        m.n_embd = n_hc;
        const int n_vd = cfg.draft_vocab > 0 ? std::min(cfg.draft_vocab, n_vocab) : n_vocab; // draft argmax range
        m.zero.assign(n_hc, 0.0f);

        // prompt: the MTP head sees each prompt token with the target row of the token before it
        std::vector<float> h_prev = m.zero;
        auto feed_chunk = [&](size_t off, int n) {
            std::vector<llama_token> tk(prompt.begin() + off, prompt.begin() + off + n);
            std::vector<std::vector<float>> rows(n);
            const float * h = llama_get_embeddings_nextn(last);
            if (!h) {
                LOG_ERR("cascade: the last stage has no hidden rows\n");
                return false;
            }
            std::vector<const float *> hp(n);
            hp[0] = h_prev.data();
            for (int i = 1; i < n; ++i) {
                hp[i] = h + (size_t) (i - 1)*n_hc;
            }
            const bool ok = mtp_feed(m, tk, (llama_pos) off, hp, false);
            h_prev.assign(h + (size_t) (n - 1)*n_hc, h + (size_t) n*n_hc);
            return ok;
        };
        auto t0 = clk::now();
        if (cfg.pipe) {
            if (!pipe_decode(st, prompt, 0, n_ubatch, n_hc, feed_chunk)) {
                return 1;
            }
        } else {
            for (size_t off = 0; off < prompt.size(); off += n_ubatch) {
                const int n = (int) std::min<size_t>(n_ubatch, prompt.size() - off);
                std::vector<llama_token> tk(prompt.begin() + off, prompt.begin() + off + n);
                if (!chain_decode(st, tk, (llama_pos) off, n_ubatch, n_hc) || !feed_chunk(off, n)) {
                    return 1;
                }
            }
        }
        const double ms_prompt = ms_since(t0);

        if (cfg.pgen && cfg.pbranch > 1) {
            // branching pipelined generation: as pgen, but the front stages run a tree of guesses, the top B MTP
            // candidates at each level. Each node has its own sequence in each front stage, copied from its parent's,
            // so a wrong branch is dropped with a seq_rm and nothing is restored. The last stage runs only decided
            // tokens, in order, on seq 0, and samples every token itself: the output is plain one-token decode.
            const int n_st = (int) st.size();
            const int B    = cfg.pbranch;
            const int n_front = n_st - 1;
            struct node {
                llama_pos pos;
                llama_token tok;
                int  parent;            // node index, -1 once its parent is decided and gone
                int  next = 0;          // next stage to run it
                bool decided = false;
                bool alive = true;
                std::vector<int> seq;   // its sequence in each front stage, -1 = not run there yet
                std::vector<float> hc;  // stream row for the stage it runs next
            };
            std::vector<node> nodes;
            std::vector<std::vector<int>> free_seq(n_front);
            std::vector<int> base(n_front, 0); // per front stage: the sequence holding the decided prefix
            for (int s = 0; s < n_front; ++s) {
                for (int k = llama_n_seq_max(st[s].ctx) - 1; k >= 1; --k) {
                    free_seq[s].push_back(k);
                }
            }
            auto mem_of = [&](int s) { return llama_get_memory(st[s].ctx); };
            auto drop_seq = [&](int s, int k) {
                llama_memory_seq_rm(mem_of(s), k, -1, -1);
                free_seq[s].push_back(k);
            };
            // a node and everything below it, unless decided (a decided node's sequences belong to base)
            std::function<void(int)> discard = [&](int i) {
                for (size_t j = 0; j < nodes.size(); ++j) {
                    if (nodes[j].alive && nodes[j].parent == i) {
                        discard((int) j);
                    }
                }
                auto & n = nodes[i];
                if (!n.decided) {
                    for (int s = 0; s < n_front; ++s) {
                        if (n.seq[s] >= 0) {
                            drop_seq(s, n.seq[s]);
                        }
                    }
                }
                n.alive = false;
                std::vector<float>().swap(n.hc);
            };
            auto add_node = [&](llama_pos pos, llama_token tok, int parent, bool decided) {
                node n;
                n.pos = pos; n.tok = tok; n.parent = parent; n.decided = decided;
                n.seq.assign(n_front, -1);
                nodes.push_back(std::move(n));
                return (int) nodes.size() - 1;
            };
            auto top_b = [&](const float * lg) {
                std::vector<int> idx(n_vd);
                for (int i = 0; i < n_vd; ++i) idx[i] = i;
                std::nth_element(idx.begin(), idx.begin() + B, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
                std::sort(idx.begin(), idx.begin() + B, [&](int a, int b) { return lg[a] > lg[b]; });
                return std::vector<llama_token>(idx.begin(), idx.begin() + B);
            };

            // MTP: true entries up to mtp_pos, its top B for mtp_pos + 1, its own hidden row
            llama_pos mtp_pos = -1;
            std::vector<llama_token> mtp_top;
            std::vector<float> mtp_row;
            auto mtp_true = [&](llama_token tok, llama_pos pos, const float * h) {
                llama_memory_seq_rm(llama_get_memory(m.ctx), 0, pos, -1);
                if (!mtp_feed(m, {tok}, pos, {h}, true)) {
                    return false;
                }
                mtp_pos = pos;
                mtp_top = top_b(llama_get_logits_ith(m.ctx, -1));
                const float * r = llama_get_embeddings_nextn_ith(m.ctx, -1);
                mtp_row.assign(r, r + n_hc);
                return true;
            };
            // children candidates of the given nodes, all at mtp_pos or all at mtp_pos + 1 (one batch, a sequence each)
            auto mtp_children = [&](const std::vector<int> & ns, std::vector<std::vector<llama_token>> & res) {
                res.assign(ns.size(), {});
                std::vector<int> deep;
                for (size_t i = 0; i < ns.size(); ++i) {
                    const auto & n = nodes[ns[i]];
                    if (n.pos == mtp_pos) {
                        res[i] = mtp_top;
                    } else if (n.pos == mtp_pos + 1) {
                        deep.push_back((int) i);
                    }
                }
                if (deep.empty()) {
                    return true;
                }
                auto * mm = llama_get_memory(m.ctx);
                common_batch b(m.ctx);
                for (size_t j = 0; j < deep.size(); ++j) {
                    const int k = 1 + (int) j;
                    llama_memory_seq_cp(mm, 0, k, -1, -1);
                    const auto & n = nodes[ns[deep[j]]];
                    const int32_t idx = b.add(n.tok, n.pos, k, true);
                    b.set_embd_state(idx, { mtp_row.data(), 1, (size_t) m.n_embd });
                }
                if (llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                    LOG_ERR("cascade: pbranch MTP decode failed\n");
                    return false;
                }
                for (size_t j = 0; j < deep.size(); ++j) {
                    res[deep[j]] = top_b(llama_get_logits_ith(m.ctx, (int32_t) j));
                }
                for (size_t j = 0; j < deep.size(); ++j) {
                    llama_memory_seq_rm(mm, 1 + (int) j, -1, -1);
                }
                return true;
            };

            // one persistent worker per stage
            struct worker {
                std::thread th;
                std::mutex mx;
                std::condition_variable cv;
                std::function<bool()> job;
                bool has = false, done = false, ok = true, quit = false;
            };
            stage_links(st, false); // these workers read each stage's rows on the host
            std::vector<std::unique_ptr<worker>> wk;
            for (int i = 0; i < n_st; ++i) {
                wk.emplace_back(new worker());
                worker * w = wk.back().get();
                w->th = std::thread([w]() {
                    while (true) {
                        std::unique_lock<std::mutex> lk(w->mx);
                        w->cv.wait(lk, [w] { return w->has || w->quit; });
                        if (w->quit) {
                            return;
                        }
                        auto job = std::move(w->job);
                        w->has = false;
                        lk.unlock();
                        const bool ok = job();
                        lk.lock();
                        w->ok = ok;
                        w->done = true;
                        w->cv.notify_all();
                    }
                });
            }
            struct pool_guard_t {
                std::vector<std::unique_ptr<worker>> & wk;
                ~pool_guard_t() {
                    for (auto & w : wk) {
                        {
                            std::lock_guard<std::mutex> lk(w->mx);
                            w->quit = true;
                        }
                        w->cv.notify_all();
                        w->th.join();
                    }
                }
            } pool_guard{wk};

            std::vector<double> busy(n_st, 0.0);
            std::vector<int64_t> n_tok_stage(n_st, 0);
            // stage s runs its nodes in one batch, a sequence each (in sequence order, which the ubatch keeps)
            auto run_stage = [&](int s, std::vector<int> & ns) {
                const auto t = clk::now();
                const bool last_stage = s + 1 == n_st;
                common_batch b(st[s].ctx);
                std::vector<float> hc_in;
                for (int i : ns) {
                    const auto & n = nodes[i];
                    b.add(n.tok, n.pos, last_stage ? 0 : n.seq[s], last_stage);
                    if (s > 0) {
                        hc_in.insert(hc_in.end(), n.hc.begin(), n.hc.end());
                    }
                }
                if (s > 0) {
                    llama_cascade_set_hc(st[s].ctx, hc_in.data(), (int32_t) ns.size());
                }
                if (llama_process(st[s].ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                    LOG_ERR("cascade: pbranch stage %d decode failed (%zu tokens)\n", s, ns.size());
                    return false;
                }
                if (!last_stage) {
                    int32_t n_out = 0;
                    const float * o = llama_cascade_get_hc(st[s].ctx, &n_out);
                    if (!o || n_out != (int32_t) ns.size()) {
                        LOG_ERR("cascade: pbranch stage %d returned %d rows, expected %zu\n", s, n_out, ns.size());
                        return false;
                    }
                    for (size_t j = 0; j < ns.size(); ++j) {
                        nodes[ns[j]].hc.assign(o + j*n_hc, o + (j + 1)*n_hc);
                    }
                } else {
                    llama_synchronize(st[s].ctx);
                }
                busy[s] += ms_since(t);
                n_tok_stage[s] += (int64_t) ns.size();
                return true;
            };

            std::vector<llama_token> out;
            llama_token x = pick_last(last, -1);
            out.push_back(x);
            const llama_pos L = (llama_pos) prompt.size();
            if (!mtp_true(x, L, h_prev.data())) {
                return 1;
            }
            add_node(L, x, -1, true);
            int n_hit = 0, n_miss = 0, n_ticks = 0, n_stall = 0, n_hit_rank[8] = {0};
            int64_t max_front = 0;
            double ms_par = 0, ms_book = 0;
            const auto tg = clk::now();
            while ((int) out.size() < n_gen && !llama_vocab_is_eog(vocab, out.back())) {
                auto t1 = clk::now();
                // who runs where this tick; front stages give each node its own copy of its parent's sequence
                std::vector<std::vector<int>> at(n_st);
                for (size_t i = 0; i < nodes.size(); ++i) {
                    if (nodes[i].alive && nodes[i].next < n_st) {
                        at[nodes[i].next].push_back((int) i);
                    }
                }
                for (int s = 0; s < n_front; ++s) {
                    for (int i : at[s]) {
                        auto & n = nodes[i];
                        const int src = n.parent >= 0 && nodes[n.parent].alive && nodes[n.parent].seq[s] >= 0 ?
                            nodes[n.parent].seq[s] : base[s];
                        if (free_seq[s].empty()) {
                            LOG_ERR("cascade: pbranch stage %d is out of sequences\n", s);
                            return 1;
                        }
                        const int k = free_seq[s].back();
                        free_seq[s].pop_back();
                        llama_memory_seq_cp(mem_of(s), src, k, -1, -1);
                        n.seq[s] = k;
                        if (n.decided) {
                            // a decided node's sequence is the new decided prefix of this stage
                            if (base[s] != k) {
                                drop_seq(s, base[s]);
                            }
                            base[s] = k;
                        }
                    }
                    std::sort(at[s].begin(), at[s].end(), [&](int a, int b) { return nodes[a].seq[s] < nodes[b].seq[s]; });
                    max_front = std::max<int64_t>(max_front, (int64_t) at[s].size());
                }
                ms_book += ms_since(t1);

                t1 = clk::now();
                std::vector<int> used;
                for (int s = 0; s < n_st; ++s) {
                    if (at[s].empty()) {
                        continue;
                    }
                    worker * w = wk[s].get();
                    std::vector<int> * ns = &at[s];
                    {
                        std::lock_guard<std::mutex> lk(w->mx);
                        w->job = [&, s, ns]() { return run_stage(s, *ns); };
                        w->has = true;
                        w->done = false;
                    }
                    w->cv.notify_all();
                    used.push_back(s);
                }
                bool ok = true;
                for (int s : used) {
                    worker * w = wk[s].get();
                    std::unique_lock<std::mutex> lk(w->mx);
                    w->cv.wait(lk, [w] { return w->done; });
                    ok = ok && w->ok;
                }
                if (!ok) {
                    return 1;
                }
                for (int s = 0; s < n_st; ++s) {
                    for (int i : at[s]) {
                        nodes[i].next++;
                    }
                }
                ms_par += ms_since(t1);
                n_ticks++;

                t1 = clk::now();
                // the last stage decided the token after its node
                if (!at[n_st - 1].empty()) {
                    const int d = at[n_st - 1][0];
                    const llama_token y = pick_last(last, -1);
                    const float * h = llama_get_embeddings_nextn_ith(last, 0);
                    out.push_back(y);
                    if (!mtp_true(y, nodes[d].pos + 1, h)) {
                        return 1;
                    }
                    int hit = -1, rank = 0;
                    for (size_t j = 0; j < nodes.size(); ++j) {
                        if (nodes[j].alive && nodes[j].parent == d) {
                            if (nodes[j].tok == y) {
                                hit = (int) j;
                            }
                        }
                    }
                    // the rank of the hit among its siblings, in creation order (= MTP rank)
                    if (hit >= 0) {
                        for (size_t j = 0; j < (size_t) hit; ++j) {
                            rank += nodes[j].alive && nodes[j].parent == d;
                        }
                    }
                    // detach d's children from d, then drop the wrong ones
                    for (size_t j = 0; j < nodes.size(); ++j) {
                        if (nodes[j].alive && nodes[j].parent == d) {
                            nodes[j].parent = -1;
                            if ((int) j != hit) {
                                discard((int) j);
                            }
                        }
                    }
                    nodes[d].alive = false;
                    std::vector<float>().swap(nodes[d].hc);
                    if (hit >= 0) {
                        n_hit++;
                        n_hit_rank[std::min(rank, 7)]++;
                        auto & c = nodes[hit];
                        c.decided = true;
                        for (int s = 0; s < n_front; ++s) {
                            if (c.seq[s] >= 0 && base[s] != c.seq[s]) {
                                drop_seq(s, base[s]);
                                base[s] = c.seq[s];
                            }
                        }
                    } else {
                        n_miss++;
                        add_node(nodes[d].pos + 1, y, -1, true);
                    }
                }
                // children for the nodes that just left stage 0
                std::vector<int> ns;
                for (size_t i = 0; i < nodes.size(); ++i) {
                    if (nodes[i].alive && nodes[i].next == 1) {
                        bool has_child = false;
                        for (size_t j = i + 1; j < nodes.size() && !has_child; ++j) {
                            has_child = nodes[j].alive && nodes[j].parent == (int) i;
                        }
                        if (!has_child) {
                            ns.push_back((int) i);
                        }
                    }
                }
                if (!ns.empty()) {
                    std::vector<std::vector<llama_token>> cand;
                    if (!mtp_children(ns, cand)) {
                        return 1;
                    }
                    for (size_t i = 0; i < ns.size(); ++i) {
                        if (cand[i].empty()) {
                            n_stall++;
                            continue;
                        }
                        const llama_pos pos = nodes[ns[i]].pos + 1;
                        for (llama_token t : cand[i]) {
                            add_node(pos, t, ns[i], false);
                        }
                    }
                }
                // compact once the dead nodes pile up: indices are only kept by parent links of live nodes
                if (nodes.size() > 4096) {
                    std::vector<int> remap(nodes.size(), -1);
                    std::vector<node> keep;
                    for (size_t i = 0; i < nodes.size(); ++i) {
                        if (nodes[i].alive) {
                            remap[i] = (int) keep.size();
                            keep.push_back(std::move(nodes[i]));
                        }
                    }
                    for (auto & n : keep) {
                        n.parent = n.parent >= 0 ? remap[n.parent] : -1;
                    }
                    nodes.swap(keep);
                }
                ms_book += ms_since(t1);
            }
            const double ms_gen = ms_since(tg);
            const int n_new = (int) out.size() - 1;
            std::string text;
            for (auto t : out) {
                text += common_token_to_piece(vocab, t);
            }
            LOG("\n--- output (%zu tokens) ---\n%s\n---\n", out.size(), text.c_str());
            LOG("cascade: prompt %zu tokens %s: %.1f ms (%.1f t/s)\n", prompt.size(), cfg.pipe ? "pipelined" : "one stage after the other", ms_prompt, 1000.0*prompt.size()/ms_prompt);
            LOG("cascade: BRANCHING GENERATION (B=%d): %d tokens, %.1f t/s, %.2f ms/token | %d ticks (%.2f ms: stages %.2f, MTP+bookkeeping %.2f) | branch hit %d, miss %d (%.1f%%), stalls %d, widest front batch %lld\n",
                B, n_new, 1000.0*n_new/ms_gen, ms_gen/n_new, n_ticks, ms_gen/n_ticks, ms_par/n_ticks, ms_book/n_ticks,
                n_hit, n_miss, 100.0*n_hit/std::max(1, n_hit + n_miss), n_stall, (long long) max_front);
            std::string rk;
            for (int r = 0; r < B && r < 8; ++r) {
                rk += " " + std::to_string(r + 1) + ":" + std::to_string(n_hit_rank[r]);
            }
            LOG("cascade: hits by candidate rank:%s\n", rk.c_str());
            for (int s = 0; s < n_st; ++s) {
                LOG("cascade: stage %d layers [%d, %d): busy %.2f ms/tick (%.0f%% of the time), %.2f tokens/tick\n", s, st[s].il_begin,
                    st[s].il_end < 0 ? n_layer : st[s].il_end, busy[s]/n_ticks, 100.0*busy[s]/ms_gen, (double) n_tok_stage[s]/n_ticks);
            }
            if (ref) {
                if (!ref_decode(ref, prompt, 0, n_ubatch)) {
                    return 1;
                }
                std::vector<llama_token> rout;
                llama_pos rp = (llama_pos) prompt.size();
                const auto t2 = clk::now();
                while (rout.size() < out.size()) {
                    const llama_token t = pick_ref(llama_get_logits_ith(ref, -1), n_vocab);
                    rout.push_back(t);
                    if (llama_vocab_is_eog(vocab, t) || rout.size() == out.size()) {
                        break;
                    }
                    if (!ref_decode(ref, {t}, rp++, n_ubatch)) {
                        return 1;
                    }
                }
                LOG("cascade: reference (stock, one token per step): %.1f t/s\n", 1000.0*rout.size()/ms_since(t2));
                for (size_t i = 0; i < std::min(out.size(), rout.size()); ++i) {
                    if (out[i] != rout[i]) {
                        LOG("cascade: CHECK DIFF at token %zu of %zu\n", i, out.size());
                        return 2;
                    }
                }
                LOG("cascade: CHECK PASS: all %zu tokens identical to the stock model\n", out.size());
            }
            return 0;
        }

        if (cfg.pgen) {
            // pipelined generation: every tick each stage runs one token, stage s on position p + (n_st - 1 - s).
            // The last stage only gets checked tokens, so its output is the same as plain one-token decode.
            // The front stages run MTP guesses; they save their recurrent state before each token and restore it
            // when a guess turns out wrong.
            const int n_st = (int) st.size();
            const int R = 4; // checkpoint sequences 1..R, by position % R
            struct item {
                llama_pos pos;
                llama_token tok;
                int next; // next stage to run it
                std::vector<float> hc;
            };
            std::vector<item> fl; // in flight, by position
            std::vector<llama_pos> done_upto(n_st, (llama_pos) prompt.size() - 1);
            std::vector<double> busy(n_st, 0.0);

            // one persistent worker per stage
            struct worker {
                std::thread th;
                std::mutex mx;
                std::condition_variable cv;
                std::function<bool()> job;
                bool has = false, done = false, ok = true, quit = false;
            };
            stage_links(st, false); // these workers read each stage's rows on the host
            std::vector<std::unique_ptr<worker>> wk;
            for (int i = 0; i < n_st; ++i) {
                wk.emplace_back(new worker());
                worker * w = wk.back().get();
                w->th = std::thread([w]() {
                    while (true) {
                        std::unique_lock<std::mutex> lk(w->mx);
                        w->cv.wait(lk, [w] { return w->has || w->quit; });
                        if (w->quit) {
                            return;
                        }
                        auto job = std::move(w->job);
                        w->has = false;
                        lk.unlock();
                        const bool ok = job();
                        lk.lock();
                        w->ok = ok;
                        w->done = true;
                        w->cv.notify_all();
                    }
                });
            }
            struct pool_guard_t {
                std::vector<std::unique_ptr<worker>> & wk;
                ~pool_guard_t() {
                    for (auto & w : wk) {
                        {
                            std::lock_guard<std::mutex> lk(w->mx);
                            w->quit = true;
                        }
                        w->cv.notify_all();
                        w->th.join();
                    }
                }
            } pool_guard{wk};

            auto run_job = [&](int s, item & it) {
                const bool last_stage = s + 1 == n_st;
                const auto t = clk::now();
                if (!last_stage) {
                    llama_cascade_rs_save(st[s].ctx, 0, 1 + (it.pos % R));
                }
                common_batch b(st[s].ctx);
                b.add(it.tok, it.pos, 0, last_stage);
                if (s > 0) {
                    llama_cascade_set_hc(st[s].ctx, it.hc.data(), 1);
                }
                if (llama_process(st[s].ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                    LOG_ERR("cascade: pgen stage %d decode failed at pos %d\n", s, it.pos);
                    return false;
                }
                if (!last_stage) {
                    int32_t n_out = 0;
                    const float * o = llama_cascade_get_hc(st[s].ctx, &n_out);
                    it.hc.assign(o, o + n_hc);
                } else {
                    llama_synchronize(st[s].ctx);
                }
                done_upto[s] = it.pos;
                busy[s] += ms_since(t);
                return true;
            };

            // MTP: true entries up to mtp_pos; mtp_next is its guess for mtp_pos + 1, mtp_row its own hidden row
            llama_pos mtp_pos = -1;
            llama_token mtp_next = -1;
            std::vector<float> mtp_row;
            auto mtp_true = [&](llama_token tok, llama_pos pos, const float * h) {
                llama_memory_seq_rm(llama_get_memory(m.ctx), 0, pos, -1);
                if (!mtp_feed(m, {tok}, pos, {h}, true)) {
                    return false;
                }
                mtp_pos = pos;
                mtp_next = argmax(llama_get_logits_ith(m.ctx, -1), n_vd);
                const float * r = llama_get_embeddings_nextn_ith(m.ctx, -1);
                mtp_row.assign(r, r + n_hc);
                return true;
            };
            // guess for position q, -1 if MTP cannot reach it
            auto guess = [&](llama_pos q, llama_token tok_prev) -> llama_token {
                if (q == mtp_pos + 1) {
                    return mtp_next;
                }
                if (q == mtp_pos + 2) {
                    if (!mtp_feed(m, {tok_prev}, q - 1, {mtp_row.data()}, true)) {
                        return -1;
                    }
                    const llama_token g = argmax(llama_get_logits_ith(m.ctx, -1), n_vd);
                    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, q - 1, -1);
                    return g;
                }
                return -1;
            };

            std::vector<llama_token> out;
            llama_token x = pick_last(last, -1);
            out.push_back(x);
            const llama_pos L = (llama_pos) prompt.size();
            if (!mtp_true(x, L, h_prev.data())) {
                return 1;
            }
            fl.push_back({L, x, 0, {}});
            int n_hit = 0, n_miss = 0, n_ticks = 0, n_stall = 0;
            double ms_par = 0, ms_mtp = 0;
            const auto tg = clk::now();
            while ((int) out.size() < n_gen && !llama_vocab_is_eog(vocab, out.back())) {
                // run every in-flight item on its next stage, in parallel
                auto t1 = clk::now();
                std::vector<int> used;
                for (auto & it : fl) {
                    if (it.next >= n_st) {
                        continue;
                    }
                    worker * w = wk[it.next].get();
                    item * ip = &it;
                    const int s = it.next;
                    {
                        std::lock_guard<std::mutex> lk(w->mx);
                        w->job = [&, s, ip]() { return run_job(s, *ip); };
                        w->has = true;
                        w->done = false;
                    }
                    w->cv.notify_all();
                    used.push_back(s);
                }
                bool ok = true;
                for (int s : used) {
                    worker * w = wk[s].get();
                    std::unique_lock<std::mutex> lk(w->mx);
                    w->cv.wait(lk, [w] { return w->done; });
                    ok = ok && w->ok;
                }
                if (!ok) {
                    return 1;
                }
                for (auto & it : fl) {
                    it.next++;
                }
                ms_par += ms_since(t1);
                n_ticks++;

                t1 = clk::now();
                if (!fl.empty() && fl.front().next == n_st) {
                    const item a = fl.front();
                    fl.erase(fl.begin());
                    const llama_token y = pick_last(last, -1);
                    const float * h = llama_get_embeddings_nextn_ith(last, 0);
                    out.push_back(y);
                    if (!mtp_true(y, a.pos + 1, h)) {
                        return 1;
                    }
                    if (!fl.empty() && fl.front().pos == a.pos + 1) {
                        if (fl.front().tok == y) {
                            n_hit++;
                        } else {
                            n_miss++;
                            for (int s = 0; s + 1 < n_st; ++s) {
                                if (done_upto[s] >= a.pos + 1) {
                                    if (!llama_cascade_rs_restore(st[s].ctx, 0, 1 + ((a.pos + 1) % R), a.pos + 1)) {
                                        LOG_ERR("cascade: pgen stage %d could not roll back to pos %d\n", s, a.pos + 1);
                                        return 1;
                                    }
                                    done_upto[s] = a.pos;
                                }
                            }
                            fl.clear();
                            fl.push_back({a.pos + 1, y, 0, {}});
                        }
                    } else {
                        fl.push_back({a.pos + 1, y, 0, {}});
                    }
                }
                // a new guess into stage 0 when it is free
                if (!fl.empty() && fl.back().next >= 1 && fl.back().next < n_st) {
                    const llama_token g = guess(fl.back().pos + 1, fl.back().tok);
                    if (g >= 0) {
                        fl.push_back({fl.back().pos + 1, g, 0, {}});
                    } else {
                        n_stall++;
                    }
                }
                ms_mtp += ms_since(t1);
            }
            const double ms_gen = ms_since(tg);
            const int n_new = (int) out.size() - 1;
            std::string text;
            for (auto t : out) {
                text += common_token_to_piece(vocab, t);
            }
            LOG("\n--- output (%zu tokens) ---\n%s\n---\n", out.size(), text.c_str());
            LOG("cascade: prompt %zu tokens %s: %.1f ms (%.1f t/s)\n", prompt.size(), cfg.pipe ? "pipelined" : "one stage after the other", ms_prompt, 1000.0*prompt.size()/ms_prompt);
            LOG("cascade: PIPELINED GENERATION: %d tokens, %.1f t/s, %.2f ms/token | %d ticks (%.2f ms: stages %.2f, MTP+bookkeeping %.2f) | guess right %d, wrong %d (%.1f%%), stalls %d\n",
                n_new, 1000.0*n_new/ms_gen, ms_gen/n_new, n_ticks, ms_gen/n_ticks, ms_par/n_ticks, ms_mtp/n_ticks, n_hit, n_miss, 100.0*n_hit/std::max(1, n_hit + n_miss), n_stall);
            for (int s = 0; s < n_st; ++s) {
                LOG("cascade: stage %d layers [%d, %d): busy %.2f ms/tick (%.0f%% of the time)\n", s, st[s].il_begin, st[s].il_end < 0 ? n_layer : st[s].il_end,
                    busy[s]/n_ticks, 100.0*busy[s]/ms_gen);
            }
            if (ref) {
                if (!ref_decode(ref, prompt, 0, n_ubatch)) {
                    return 1;
                }
                std::vector<llama_token> rout;
                llama_pos rp = (llama_pos) prompt.size();
                const auto t2 = clk::now();
                while (rout.size() < out.size()) {
                    const llama_token t = pick_ref(llama_get_logits_ith(ref, -1), n_vocab);
                    rout.push_back(t);
                    if (llama_vocab_is_eog(vocab, t) || rout.size() == out.size()) {
                        break;
                    }
                    if (!ref_decode(ref, {t}, rp++, n_ubatch)) {
                        return 1;
                    }
                }
                LOG("cascade: reference (stock, one token per step): %.1f t/s\n", 1000.0*rout.size()/ms_since(t2));
                for (size_t i = 0; i < std::min(out.size(), rout.size()); ++i) {
                    if (out[i] != rout[i]) {
                        LOG("cascade: CHECK DIFF at token %zu of %zu\n", i, out.size());
                        return 2;
                    }
                }
                LOG("cascade: CHECK PASS: all %zu tokens identical to the stock model\n", out.size());
            }
            return 0;
        }

        if (cfg.cascade) {
            // one token per step; thread A: last stage checks x at p; thread B: MTP guesses p+1, front stages run it
            const int n_st = (int) st.size();
            stage_links(st, false); // these workers read each stage's rows on the host
            auto run_stage = [&](int s, llama_token tok, llama_pos pos, const std::vector<float> * hc_in, std::vector<float> * hc_out) {
                common_batch b(st[s].ctx);
                b.add(tok, pos, 0, s + 1 == n_st);
                if (hc_in) {
                    llama_cascade_set_hc(st[s].ctx, hc_in->data(), 1);
                }
                const auto t = clk::now();
                if (llama_process(st[s].ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                    LOG_ERR("cascade: stage %d decode failed at pos %d\n", s, pos);
                    return false;
                }
                if (hc_out) {
                    int32_t n_out = 0;
                    const float * o = llama_cascade_get_hc(st[s].ctx, &n_out);
                    hc_out->assign(o, o + n_hc);
                } else {
                    llama_synchronize(st[s].ctx);
                }
                st[s].ms += ms_since(t);
                return true;
            };
            // run token tok at pos through the front stages (all but the last), result: stream into the last stage
            auto run_front = [&](llama_token tok, llama_pos pos, std::vector<float> & hc) {
                std::vector<float> a, b2;
                const std::vector<float> * in = nullptr;
                for (int s = 0; s + 1 < n_st; ++s) {
                    std::vector<float> & o = (s % 2 == 0) ? a : b2;
                    if (!run_stage(s, tok, pos, in, &o)) {
                        return false;
                    }
                    in = &o;
                }
                hc = *in;
                return true;
            };

            std::vector<llama_token> out;
            llama_token x = pick_last(last, -1);
            out.push_back(x);
            llama_pos p = (llama_pos) prompt.size();
            std::vector<float> hc_x;
            for (auto & s : st) {
                s.ms = 0;
            }
            int n_hit = 0, n_miss = 0;
            double ms_a = 0, ms_b = 0, ms_fix = 0;
            const auto tg = clk::now();
            if (!run_front(x, p, hc_x)) {
                return 1;
            }
            while ((int) out.size() < n_gen && !llama_vocab_is_eog(vocab, x)) {
                llama_token t_true = -1, guess = -1;
                std::vector<float> h_p, hc_guess;
                bool ok_a = true, ok_b = true;
                std::thread ta([&]() {
                    const auto t1 = clk::now();
                    ok_a = run_stage(n_st - 1, x, p, &hc_x, nullptr);
                    if (ok_a) {
                        t_true = pick_last(last, -1);
                        const float * h = llama_get_embeddings_nextn_ith(last, 0); // unmasked rows: index by batch position
                        h_p.assign(h, h + n_hc);
                    }
                    ms_a += ms_since(t1);
                });
                {
                    const auto t1 = clk::now();
                    ok_b = mtp_feed(m, {x}, p, {h_prev.data()}, true);
                    if (ok_b) {
                        guess = argmax(llama_get_logits_ith(m.ctx, -1), n_vd);
                        for (int s = 0; s + 1 < n_st; ++s) {
                            llama_cascade_rs_save(st[s].ctx, 0, 1);
                        }
                        ok_b = run_front(guess, p + 1, hc_guess);
                    }
                    ms_b += ms_since(t1);
                }
                ta.join();
                if (!ok_a || !ok_b) {
                    return 1;
                }
                const auto t1 = clk::now();
                out.push_back(t_true);
                if (t_true == guess) {
                    n_hit++;
                    hc_x.swap(hc_guess);
                } else {
                    n_miss++;
                    for (int s = 0; s + 1 < n_st; ++s) {
                        if (!llama_cascade_rs_restore(st[s].ctx, 0, 1, p + 1)) {
                            LOG_ERR("cascade: stage %d could not roll back the wrong guess at pos %d\n", s, p + 1);
                            return 1;
                        }
                    }
                    if (!run_front(t_true, p + 1, hc_x)) {
                        return 1;
                    }
                }
                ms_fix += ms_since(t1);
                h_prev.swap(h_p);
                x = t_true;
                p++;
            }
            const double ms_gen = ms_since(tg);
            const int n_new = (int) out.size() - 1;
            std::string text;
            for (auto t : out) {
                text += common_token_to_piece(vocab, t);
            }
            LOG("\n--- output (%zu tokens) ---\n%s\n---\n", out.size(), text.c_str());
            LOG("cascade: prompt %zu tokens %s: %.1f ms (%.1f t/s)\n", prompt.size(), cfg.pipe ? "pipelined" : "one stage after the other", ms_prompt, 1000.0*prompt.size()/ms_prompt);
            LOG("cascade: GENERATION CASCADE: %d tokens, %.1f t/s, %.2f ms/token | guess right %d, wrong %d (%.1f%%) | "
                "last stage %.2f ms, MTP+front %.2f ms, after-join %.2f ms per token\n",
                n_new, 1000.0*n_new/ms_gen, ms_gen/n_new, n_hit, n_miss, 100.0*n_hit/std::max(1, n_hit + n_miss), ms_a/n_new, ms_b/n_new, ms_fix/n_new);
            for (int s = 0; s < n_st; ++s) {
                LOG("cascade: stage %d layers [%d, %d): busy %.2f ms/token (%.0f%% of the time)\n", s, st[s].il_begin, st[s].il_end < 0 ? n_layer : st[s].il_end,
                    st[s].ms/n_new, 100.0*st[s].ms/ms_gen);
            }
            if (ref) {
                if (!ref_decode(ref, prompt, 0, n_ubatch)) {
                    return 1;
                }
                std::vector<llama_token> rout;
                llama_pos rp = (llama_pos) prompt.size();
                const auto t2 = clk::now();
                while (rout.size() < out.size()) {
                    const llama_token t = pick_ref(llama_get_logits_ith(ref, -1), n_vocab);
                    rout.push_back(t);
                    if (llama_vocab_is_eog(vocab, t) || rout.size() == out.size()) {
                        break;
                    }
                    if (!ref_decode(ref, {t}, rp++, n_ubatch)) {
                        return 1;
                    }
                }
                LOG("cascade: reference (stock, one token per step): %.1f t/s\n", 1000.0*rout.size()/ms_since(t2));
                for (size_t i = 0; i < std::min(out.size(), rout.size()); ++i) {
                    if (out[i] != rout[i]) {
                        LOG("cascade: CHECK DIFF at token %zu of %zu\n", i, out.size());
                        return 2;
                    }
                }
                LOG("cascade: CHECK PASS: all %zu tokens identical to the stock model\n", out.size());
            }
            return 0;
        }

        // generation
        std::vector<llama_token> out;
        llama_token x = pick_last(last, -1);
        out.push_back(x);
        llama_pos p = (llama_pos) prompt.size();
        // MTP entries that are known to be right, fed at the start of the next draft
        std::vector<llama_token> pend_tok = {x};
        std::vector<std::vector<float>> pend_h = {h_prev};
        llama_pos pend_pos = p;

        int n_steps = 0, n_acc_total = 0;
        std::vector<std::vector<int>> cands;              // [draft pos] top-4 MTP candidates of this step
        struct dd_entry { std::vector<int32_t> top; std::vector<float> lg, h; };
        std::vector<dd_entry> dd_rec;
        FILE * fddump = cfg.ddump.empty() ? nullptr : fopen(cfg.ddump.c_str(), "wb");
        std::vector<std::array<int64_t, 6>> rank(n_draft); // [pos] rank 0..3, 4 = not in top 4, 5 = samples
        const int n_draft_max = std::max(n_draft, cfg.suffix);
        std::vector<int> acc_hist(n_draft_max + 1, 0);
        std::vector<llama_token> hist = prompt; // prompt and generated text, for the suffix drafter
        hist.push_back(x);
        int n_suffix_steps = 0, n_suffix_acc = 0;
        int n_short = 0; // steps where min_p stopped drafting early
        // cost-aware window: running estimates of P(draft i right | earlier ones right), ms per draft, verify ms per window
        std::vector<double> est_acc(n_draft, 0.7);
        std::vector<double> est_verify(n_draft + 1, -1.0);
        double est_draft = -1.0;
        std::vector<int> k_hist(n_draft + 1, 0);
        const auto choose_k = [&](int step) {
            if (!cfg.spec_cost) {
                return n_draft;
            }
            // try every window size early on, and window 1 now and then so the estimates stay fresh
            for (int k = 0; k <= n_draft; ++k) {
                if (est_verify[k] < 0) {
                    return k;
                }
            }
            if (step % 16 == 0) {
                return std::max(1, n_draft);
            }
            int best = 0;
            double best_rate = 0;
            double expect = 1, run = 1;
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
        const auto ema = [](double & v, double x) { v = v < 0 ? x : 0.85*v + 0.15*x; };
        double ms_draft = 0, ms_verify = 0, ms_fix = 0;
        for (auto & s : st) {
            s.ms = 0;
        }
        t0 = clk::now();
        while ((int) out.size() < n_gen && !llama_vocab_is_eog(vocab, x)) {
            // draft
            auto t1 = clk::now();
            std::vector<llama_token> d;
            std::vector<std::vector<std::pair<int, double>>> qd; // draft distributions (speculative sampling)
            const bool ssamp = cfg.spec_sample && cfg.temp > 0.0f;
            bool used_mtp = false;
            if (cfg.suffix > 0) {
                d = suffix_draft(hist, cfg.suffix);
            }
            const int k_step = choose_k(n_steps);
            k_hist[k_step]++;
            if (d.empty() && cfg.mtp > 0 && k_step > 0) {
                used_mtp = true;
                std::vector<const float *> hp;
                for (auto & h : pend_h) {
                    hp.push_back(h.data());
                }
                if (!mtp_feed(m, pend_tok, pend_pos, hp, true)) {
                    return 1;
                }
                pend_tok.clear();
                pend_h.clear();
                cands.assign(n_draft, {});
                dd_rec.clear();
                for (int k = 0; k < k_step; ++k) {
                    const float * lg = llama_get_logits_ith(m.ctx, -1);
                    if (fddump && k < 2) {
                        // record: int32 pos, int32 truth (filled later), int32 top8[8], float logit8[8], float h[n_hc]
                        std::vector<int> idx(n_vd);
                        for (int i = 0; i < n_vd; ++i) idx[i] = i;
                        std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
                        dd_rec.emplace_back();
                        auto & r = dd_rec.back();
                        r.top.assign(idx.begin(), idx.begin() + 8);
                        for (int i = 0; i < 8; ++i) r.lg.push_back(lg[idx[i]]);
                        const float * h = llama_get_embeddings_nextn_ith(m.ctx, -1);
                        r.h.assign(h, h + n_hc);
                    }
                    if (cfg.rank) {
                        std::vector<int> idx(n_vd);
                        for (int i = 0; i < n_vd; ++i) idx[i] = i;
                        std::partial_sort(idx.begin(), idx.begin() + 4, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
                        cands[k].assign(idx.begin(), idx.begin() + 4);
                    }
                    llama_token t;
                    if (ssamp) {
                        qd.push_back(pick.probs(pick.top_of(lg, n_vd)));
                        t = pick.sample(qd.back());
                    } else {
                        t = argmax(lg, n_vd);
                    }
                    d.push_back(t);
                    if (k + 1 == k_step) {
                        break;
                    }
                    if (ssamp && cfg.spec_min_p > 0.0f) {
                        double q = 0;
                        for (const auto & e : qd.back()) {
                            q = e.first == t ? e.second : q;
                        }
                        if (q < cfg.spec_min_p) {
                            n_short++;
                            break;
                        }
                    } else if (cfg.spec_min_p > 0.0f) {
                        // the MTP head's probability of its own guess: stop drafting when it is unsure
                        double sum = 0;
                        for (int j = 0; j < n_vd; ++j) {
                            sum += std::exp((double) (lg[j] - lg[t]));
                        }
                        if (1.0/sum < cfg.spec_min_p) {
                            n_short++;
                            break;
                        }
                    }
                    std::vector<float> hr(llama_get_embeddings_nextn_ith(m.ctx, -1), llama_get_embeddings_nextn_ith(m.ctx, -1) + n_hc);
                    if (!mtp_feed(m, {t}, p + 1 + k, {hr.data()}, true)) {
                        return 1;
                    }
                }
                // drop the entries built on the MTP head's own rows, they are redone with target rows
                llama_memory_seq_rm(llama_get_memory(m.ctx), 0, p + 1, -1);
            }
            const double ms_d = ms_since(t1);
            ms_draft += ms_d;
            if (used_mtp && !d.empty()) {
                ema(est_draft, ms_d/d.size());
            }

            // verify [x, d...] in one pass through the stages
            t1 = clk::now();
            std::vector<llama_token> vt = {x};
            vt.insert(vt.end(), d.begin(), d.end());
            if (!chain_decode(st, vt, p, n_ubatch, n_hc, /*all_out*/ true)) {
                return 1;
            }
            const double ms_v = ms_since(t1);
            ms_verify += ms_v;
            if ((int) d.size() <= n_draft) {
                ema(est_verify[d.size()], ms_v);
            }

            t1 = clk::now();
            int n_acc = 0;
            llama_token bonus = -1;
            const int n_d = (int) d.size();
            for (int i = 0; i <= n_d; ++i) {
                if (ssamp && used_mtp) {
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
                const llama_token t = pick_last(last, i);
                if (i < n_d && t == d[i]) {
                    n_acc++;
                    continue;
                }
                bonus = t;
                break;
            }
            for (int i = 0; fddump && used_mtp && i <= n_acc && i < (int) dd_rec.size(); ++i) {
                const int32_t hdr[2] = { i, (int32_t) (i < n_acc ? d[i] : bonus) };
                fwrite(hdr, sizeof(hdr), 1, fddump);
                fwrite(dd_rec[i].top.data(), sizeof(int32_t), 8, fddump);
                fwrite(dd_rec[i].lg.data(), sizeof(float), 8, fddump);
                fwrite(dd_rec[i].h.data(), sizeof(float), n_hc, fddump);
            }
            // rank of the true token among the MTP candidates, at each position up to the first miss
            for (int i = 0; cfg.rank && used_mtp && i <= n_acc && i < n_draft; ++i) {
                const llama_token truth = i < n_acc ? d[i] : bonus;
                int r = 4;
                for (int k = 0; k < 4; ++k) {
                    if (cands[i][k] == truth) {
                        r = k;
                        break;
                    }
                }
                rank[i][r]++;
                rank[i][5]++;
            }
            for (int i = 0; used_mtp && i < n_d && i <= n_acc && i < n_draft; ++i) {
                double & a = est_acc[i];
                a = 0.9*a + 0.1*(i < n_acc ? 1.0 : 0.0);
            }
            for (int i = 0; i < n_acc; ++i) {
                out.push_back(d[i]);
            }
            out.push_back(bonus);
            hist.insert(hist.end(), d.begin(), d.begin() + n_acc);
            hist.push_back(bonus);
            if (!used_mtp && n_d > 0) {
                n_suffix_steps++;
                n_suffix_acc += n_acc;
            }
            acc_hist[n_acc]++;
            n_acc_total += n_acc;
            n_steps++;
            prof_tick(n_steps);

            // keep the target rows of the kept tokens before the stages roll back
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
                    if (!llama_memory_seq_rm(llama_get_memory(s.ctx), 0, p + n_acc + 1, -1)) {
                        LOG_ERR("cascade: stage [%d, %d) could not roll back to pos %d\n", s.il_begin, s.il_end, p + n_acc + 1);
                        return 1;
                    }
                }
            }
            ms_fix += ms_since(t1);
            x = bonus;
            p += n_acc + 1;
        }
        const double ms_gen = ms_since(t0);
        const int n_new = (int) out.size() - 1; // the first token came from the prompt pass

        std::string text;
        for (auto t : out) {
            text += common_token_to_piece(vocab, t);
        }
        LOG("\n--- output (%zu tokens) ---\n%s\n---\n", out.size(), text.c_str());
        LOG("cascade: prompt %zu tokens %s: %.1f ms (%.1f t/s)\n", prompt.size(), cfg.pipe ? "pipelined" : "one stage after the other", ms_prompt, 1000.0*prompt.size()/ms_prompt);
        if (fddump) {
            fclose(fddump);
            fddump = nullptr;
        }
        LOG("cascade: MTP generation: %d tokens in %d steps, %.2f tokens/step, %.1f t/s (%.2f ms/step: draft %.2f, verify %.2f, accept+rollback %.2f)\n",
            n_new, n_steps, (double) n_new/n_steps, 1000.0*n_new/ms_gen, ms_gen/n_steps, ms_draft/n_steps, ms_verify/n_steps, ms_fix/n_steps);
        std::string hist_s;
        for (int i = 0; i <= n_draft_max; ++i) {
            hist_s += " " + std::to_string(i) + ":" + std::to_string(acc_hist[i]);
        }
        if (cfg.suffix > 0) {
            LOG("cascade: suffix drafter used on %d of %d steps, %.2f drafts accepted per use\n", n_suffix_steps, n_steps, (double) n_suffix_acc/std::max(1, n_suffix_steps));
        }
        LOG("cascade: accepted drafts per step:%s\n", hist_s.c_str());
        if (cfg.spec_min_p > 0.0f) {
            LOG("cascade: min_p %.2f stopped drafting early on %d of %d steps\n", cfg.spec_min_p, n_short, n_steps);
        }
        if (cfg.spec_cost) {
            std::string kh;
            for (int k = 0; k <= n_draft; ++k) {
                kh += " " + std::to_string(k) + ":" + std::to_string(k_hist[k]);
            }
            LOG("cascade: cost-aware window, drafts tried per step:%s (est. ms/draft %.2f)\n", kh.c_str(), est_draft);
        }
        for (int i = 0; cfg.rank && i < n_draft; ++i) {
            const double n = (double) std::max<int64_t>(1, rank[i][5]);
            LOG("cascade: MTP draft pos %d (earlier ones right): true token is top1 %.1f%%, in top2 %.1f%%, top3 %.1f%%, top4 %.1f%% (%lld samples)\n",
                i + 1, 100*rank[i][0]/n, 100*(rank[i][0] + rank[i][1])/n, 100*(rank[i][0] + rank[i][1] + rank[i][2])/n,
                100*(rank[i][0] + rank[i][1] + rank[i][2] + rank[i][3])/n, (long long) rank[i][5]);
        }
        for (size_t s = 0; s < st.size(); ++s) {
            LOG("cascade: stage %zu layers [%d, %d): %.2f ms/step\n", s, st[s].il_begin, st[s].il_end < 0 ? n_layer : st[s].il_end, st[s].ms/n_steps);
        }

        if (ref) {
            // the stock model, one token at a time, greedy: the text must be the same
            if (!ref_decode(ref, prompt, 0, n_ubatch)) {
                return 1;
            }
            std::vector<llama_token> rout;
            llama_pos rp = (llama_pos) prompt.size();
            auto t2 = clk::now();
            while (rout.size() < out.size()) {
                const llama_token t = pick_ref(llama_get_logits_ith(ref, -1), n_vocab);
                rout.push_back(t);
                if (llama_vocab_is_eog(vocab, t) || rout.size() == out.size()) {
                    break;
                }
                if (!ref_decode(ref, {t}, rp++, n_ubatch)) {
                    return 1;
                }
            }
            const double ms_r = ms_since(t2);
            size_t first_diff = std::string::npos;
            for (size_t i = 0; i < std::min(out.size(), rout.size()); ++i) {
                if (out[i] != rout[i]) {
                    first_diff = i;
                    break;
                }
            }
            LOG("cascade: reference (stock, one token per step): %.1f t/s\n", 1000.0*rout.size()/ms_r);
            if (first_diff == std::string::npos) {
                LOG("cascade: CHECK PASS: all %zu tokens identical to the stock model\n", out.size());
            } else {
                LOG("cascade: CHECK DIFF at token %zu of %zu (cascade %d '%s', stock %d '%s')\n", first_diff, out.size(),
                    out[first_diff], common_token_to_piece(vocab, out[first_diff]).c_str(), rout[first_diff], common_token_to_piece(vocab, rout[first_diff]).c_str());
                return 2;
            }
        }
        return 0;
    }

    // prompt: CASCADE_PIPE=1 reads it twice, first one stage after the other, then pipelined, and compares the two
    const bool pipe = cfg.pipe;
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
        if (out_k > 0) {
            // k scores and k ids in no set order: compare the sorted (score, id) lists
            auto sorted = [&](const float * row) {
                std::vector<std::pair<float, float>> v(out_k);
                for (int i = 0; i < out_k; ++i) {
                    v[i] = {row[i], row[out_k + i]};
                }
                std::sort(v.begin(), v.end());
                return v;
            };
            const auto a = sorted(l), b = sorted(logits_seq.data());
            for (int i = 0; i < out_k; ++i) {
                d = std::max({d, (double) std::fabs(a[i].first - b[i].first), (double) std::fabs(a[i].second - b[i].second)});
            }
        } else {
            for (int i = 0; i < n_vocab; ++i) {
                d = std::max(d, (double) std::fabs(l[i] - logits_seq[i]));
            }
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
    FILE * fdump = cfg.dump.empty() ? nullptr : fopen(cfg.dump.c_str(), "w");
    struct fdump_guard_t { FILE * f; ~fdump_guard_t() { if (f) fclose(f); } } fdump_guard{fdump};
    for (int i = 0; i < n_gen; ++i) {
        const float * lg = llama_get_logits_ith(st.back().ctx, -1);
        const llama_token tok = pick_last(st.back().ctx, -1);
        out.push_back(tok);
        if (fdump) {
            uint64_t h = 1469598103934665603ull; // FNV-1a over the raw logit bytes
            const auto * b = (const unsigned char *) lg;
            for (size_t j = 0; j < (size_t) (out_k > 0 ? 2*out_k : n_vocab)*sizeof(float); ++j) {
                h = (h ^ b[j]) * 1099511628211ull;
            }
            fprintf(fdump, "%d %d %016llx\n", i, tok, (unsigned long long) h);
        }
        if (llama_vocab_is_eog(vocab, tok)) {
            break;
        }
        auto t1 = clk::now();
        if (!chain_decode(st, {tok}, pos, n_ubatch, n_hc)) {
            return 1;
        }
        ms_chain += ms_since(t1);
        prof_tick(i + 1);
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


    return n_mismatch == 0 ? 0 : 2;
}

static bool env_on(const char * name) {
    const char * v = getenv(name);
    return v && atoi(v) != 0;
}

// parse "key=value key=value ...": split ctx ref pipe early n prompt(file) name
static bool parse_test(const std::string & line, test_cfg & cfg) {
    size_t p = 0;
    while (p < line.size()) {
        while (p < line.size() && line[p] == ' ') p++;
        size_t q = line.find(' ', p);
        if (q == std::string::npos) q = line.size();
        const std::string kv = line.substr(p, q - p);
        p = q;
        if (kv.empty()) continue;
        const size_t e = kv.find('=');
        if (e == std::string::npos) {
            LOG_ERR("cascade: bad test field '%s'\n", kv.c_str());
            return false;
        }
        const std::string k = kv.substr(0, e), v = kv.substr(e + 1);
        if      (k == "split")  cfg.split = v;
        else if (k == "ctx")    cfg.n_ctx = (uint32_t) std::stoul(v);
        else if (k == "ref")    cfg.ref   = v != "0";
        else if (k == "pipe")   cfg.pipe  = v != "0";
        else if (k == "early")  cfg.early = v != "0";
        else if (k == "ple_host") cfg.ple_host = v != "0";
        else if (k == "mtp")    cfg.mtp   = std::stoi(v);
        else if (k == "cascade") cfg.cascade = v != "0";
        else if (k == "pgen")    cfg.pgen    = v != "0";
        else if (k == "pbranch") cfg.pbranch = std::max(1, std::min(8, std::stoi(v)));
        else if (k == "nseq")    cfg.nseq    = std::stoi(v);
        else if (k == "suffix") cfg.suffix = std::stoi(v);
        else if (k == "rank")   cfg.rank   = v != "0";
        else if (k == "ddump")  cfg.ddump  = v;
        else if (k == "dump")   cfg.dump   = v;
        else if (k == "dvocab") cfg.draft_vocab = std::stoi(v);
        else if (k == "temp")   cfg.temp  = std::stof(v);
        else if (k == "topk")   cfg.top_k = std::stoi(v);
        else if (k == "topp")   cfg.top_p = std::stof(v);
        else if (k == "seed")   cfg.seed  = (uint32_t) std::stoul(v);
        else if (k == "gpu_topk") cfg.gpu_topk = v != "0";
        else if (k == "min_p")  cfg.spec_min_p = std::stof(v);
        else if (k == "cost")   cfg.spec_cost  = v != "0";
        else if (k == "ssamp")  cfg.spec_sample = v != "0";
        else if (k == "n")      cfg.n_gen = std::stoi(v);
        else if (k == "name")   cfg.name  = v;
        else if (k == "prompt") {
            if (!read_file(v, cfg.prompt)) {
                LOG_ERR("cascade: cannot read prompt file %s\n", v.c_str());
                return false;
            }
        } else {
            LOG_ERR("cascade: unknown test field '%s'\n", k.c_str());
            return false;
        }
    }
    return true;
}

int cascade_run_main(int argc, char ** argv) {
    common_params params;
    common_init();
    cascade_args cargs(argc, argv);
    if (!cargs.ok || !common_params_parse(cargs.argc(), cargs.argv(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    cascade_network_load(params);
    llama_backend_init();
    llama_numa_init(params.numa);

    // the MTP block is needed for MTP generation and the generation cascade
    params.load_mtp = true;

    const auto t_load = clk::now();
    auto init = common_init_from_params(params, /*model_only*/ true);
    llama_model * model = init->model();
    if (!model) {
        LOG_ERR("cascade: failed to load the model\n");
        return 1;
    }
    LOG("cascade: model loaded in %.0f s\n", ms_since(t_load)/1000.0);

    // CASCADE_SERVE=<fifo>: keep the model loaded and run one test per line written to the fifo, "quit" ends
    const char * serve = getenv("CASCADE_SERVE");
    if (serve) {
        LOG("cascade: READY, reading tests from %s\n", serve);
        while (true) {
            FILE * f = fopen(serve, "r");
            if (!f) {
                LOG_ERR("cascade: cannot open %s\n", serve);
                return 1;
            }
            char line[8192];
            bool quit = false;
            while (fgets(line, sizeof(line), f)) {
                std::string l(line);
                while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
                if (l.empty()) continue;
                if (l == "quit") { quit = true; break; }
                test_cfg cfg;
                cfg.prompt = params.prompt;
                int rc = 1;
                if (parse_test(l, cfg)) {
                    rc = run_test(model, params, cfg);
                }
                LOG("cascade: TEST-DONE %s rc %d\n", cfg.name.c_str(), rc);
                fflush(stdout);
                fflush(stderr);
            }
            fclose(f);
            if (quit) break;
        }
        llama_backend_free();
        return 0;
    }

    test_cfg cfg;
    cfg.split  = getenv("CASCADE_SPLIT") ? getenv("CASCADE_SPLIT") : "14,28";
    cfg.ref    = env_on("CASCADE_REF");
    cfg.pipe   = env_on("CASCADE_PIPE");
    cfg.early  = env_on("CASCADE_EARLY");
    cfg.ple_host = env_on("CASCADE_PLE_HOST");
    cfg.nseq   = getenv("CASCADE_NSEQ") ? atoi(getenv("CASCADE_NSEQ")) : 0;
    cfg.n_gen  = params.n_predict > 0 ? params.n_predict : 64;
    cfg.prompt = params.prompt;
    cfg.name   = "cli";
    const int rc = run_test(model, params, cfg);
    llama_backend_free();
    return rc;
}

#ifndef CASCADE_NO_MAIN
int main(int argc, char ** argv) {
    return cascade_run_main(argc, argv);
}
#endif
