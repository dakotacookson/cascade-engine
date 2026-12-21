// cascade-core.h: the stage engine pieces shared by llama-cascade-run (tests) and llama-cascade-serve (server):
// stage contexts, one-after-the-other and pipelined decode through the stages, the MTP drafter feed, the target
// token picker, the suffix drafter and the reference decode.
#pragma once

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "cascade-net.h"

#include <algorithm>
#include <limits>
#include <array>
#include <cmath>
#include <random>
#include <cstring>
#include <atomic>
#include <functional>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;

static double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

struct stage {
    llama_context * ctx = nullptr; // null for a remote stage
    std::shared_ptr<cnet::remote_stage> rem;
    int il_begin = 0;
    int il_end   = -1;
    double ms    = 0; // time spent in this stage
    bool linked  = false; // hands its stream to the next stage on the device, see stage_links
};

// a remote rollback does not wait for its reply: a failure comes back with the next reply
static bool stage_seq_rm(stage & s, llama_pos p0, llama_seq_id seq = 0) {
    return s.rem ? s.rem->post(cnet::OP_SEQ_RM, p0, seq) : llama_memory_seq_rm(llama_get_memory(s.ctx), seq, p0, -1);
}

static bool stage_kv_rm(stage & s, llama_pos p0, llama_seq_id seq = 0) {
    return s.rem ? s.rem->post(cnet::OP_KV_RM, p0, seq) : llama_cascade_kv_rm(s.ctx, seq, p0);
}

// drop one whole sequence
static bool stage_seq_clear(stage & s, llama_seq_id seq) {
    return s.rem ? s.rem->post(cnet::OP_SEQ_CLEAR, 0, seq) : llama_memory_seq_rm(llama_get_memory(s.ctx), seq, -1, -1);
}

static void stage_clear(stage & s) {
    if (s.rem) {
        s.rem->simple(cnet::OP_CLEAR, 0);
    } else {
        llama_memory_clear(llama_get_memory(s.ctx), true);
    }
}

// partial sequence state; a remote stage keeps it and returns a handle
static std::vector<uint8_t> stage_state_get(stage & s, llama_seq_id seq = 0) {
    if (s.rem) {
        return s.rem->state_get(seq);
    }
    std::vector<uint8_t> b(llama_state_seq_get_size_ext(s.ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    b.resize(llama_state_seq_get_data_ext(s.ctx, b.data(), b.size(), seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    return b;
}

static bool stage_state_set(stage & s, const std::vector<uint8_t> & b, llama_seq_id seq = 0) {
    if (s.rem) {
        return s.rem->state_set(b, seq);
    }
    return llama_state_seq_set_data_ext(s.ctx, b.data(), b.size(), seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == b.size();
}

// a stage on another machine failed (its connection dropped or it answered with an error): the whole run ends, like a
// llama.cpp RPC run. Exiting closes this engine's connections, so every other stage server exits too.
[[noreturn]] static void cascade_stage_lost() {
    fprintf(stderr, "cascade: a stage server failed: stopping this engine and, through its connections, every stage\n");
    fflush(stderr);
    std::_Exit(1);
}

// a middle stage on another machine: the input rows go out, its output rows come back
static bool stage_remote_decode(stage & s, const llama_token * toks, llama_pos pos0, int n, const float * hc, const float ** out,
        llama_seq_id seq = 0) {
    const auto t0 = clk::now();
    if (!s.rem->decode(toks, pos0, n, hc, seq)) {
        LOG_ERR("cascade: remote stage [%d, %d) decode failed at pos %d (n = %d)\n", s.il_begin, s.il_end, pos0, n);
        cascade_stage_lost();
        return false;
    }
    s.rem->ms_net += ms_since(t0);
    *out = s.rem->rows.data();
    return true;
}

// target token choice: greedy (temp <= 0) or top-k -> top-p -> min-p -> temperature sampling (llama.cpp's default
// order) with its own seeded generator.
// One draw per output token, in order, so a speculative run and a one-token-per-step run with the same seed must
// produce the same tokens (the same rule llama-server uses: sample the target, keep the draft only if they match).
struct picker {
    float temp  = 0.0f;
    int   top_k = 20;
    float top_p = 0.95f;
    float min_p = 0.0f; // keep tokens with p >= min_p*p_max (on the untempered scores), 0 = off
    std::mt19937 rng;

    picker(float temp, int top_k, float top_p, uint32_t seed) : temp(temp), top_k(top_k), top_p(top_p), rng(seed) {}

    int operator()(const float * v, int n) {
        if (temp <= 0.0f) {
            int best = 0;
            for (int i = 1; i < n; ++i) {
                if (v[i] > v[best]) {
                    best = i;
                }
            }
            return best;
        }
        // top-k in one pass: a small array sorted high to low
        const int k = std::max(1, std::min(top_k, n));
        std::vector<std::pair<float, int>> top;
        top.reserve(k + 1);
        for (int i = 0; i < n; ++i) {
            if ((int) top.size() == k && v[i] <= top.back().first) {
                continue;
            }
            auto it = std::upper_bound(top.begin(), top.end(), std::make_pair(v[i], i),
                    [](const std::pair<float, int> & a, const std::pair<float, int> & b) { return a.first > b.first; });
            top.insert(it, {v[i], i});
            if ((int) top.size() > k) {
                top.pop_back();
            }
        }
        return draw(top);
    }

    // a row from a cascade_out_topk stage: k scores then k ids as floats, unordered
    int from_topk(const float * row, int k) {
        std::vector<std::pair<float, int>> top(k);
        for (int i = 0; i < k; ++i) {
            top[i] = {row[i], (int) row[k + i]};
        }
        // the order the one-pass CPU search gives: score high to low, ties by lower id first
        std::sort(top.begin(), top.end(), [](const std::pair<float, int> & a, const std::pair<float, int> & b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        if (temp <= 0.0f) {
            return top[0].second;
        }
        if ((int) top.size() > top_k) {
            top.resize(top_k);
        }
        return draw(top);
    }

    // speculative sampling helpers: the top-k list of a full row or a cascade_out_topk row, and its final distribution
    std::vector<std::pair<float, int>> top_of(const float * v, int n) const {
        const int k = std::max(1, std::min(top_k, n));
        std::vector<std::pair<float, int>> top;
        top.reserve(k + 1);
        for (int i = 0; i < n; ++i) {
            if ((int) top.size() == k && v[i] <= top.back().first) {
                continue;
            }
            auto it = std::upper_bound(top.begin(), top.end(), std::make_pair(v[i], i),
                    [](const std::pair<float, int> & a, const std::pair<float, int> & b) { return a.first > b.first; });
            top.insert(it, {v[i], i});
            if ((int) top.size() > k) {
                top.pop_back();
            }
        }
        return top;
    }

    std::vector<std::pair<float, int>> top_of_topk(const float * row, int k) const {
        std::vector<std::pair<float, int>> top(k);
        for (int i = 0; i < k; ++i) {
            top[i] = {row[i], (int) row[k + i]};
        }
        std::sort(top.begin(), top.end(), [](const std::pair<float, int> & a, const std::pair<float, int> & b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        if ((int) top.size() > top_k) {
            top.resize(top_k);
        }
        return top;
    }

    // (id, probability) of a top list sorted high to low, in llama.cpp's default sampler order: top-p and min-p cut on
    // the untempered scores, then the temperature
    std::vector<std::pair<int, double>> probs(const std::vector<std::pair<float, int>> & top) const {
        size_t keep = top.size();
        if (top_p < 1.0f) {
            double sum = 0;
            for (const auto & e : top) {
                sum += std::exp((double) (e.first - top[0].first));
            }
            double cum = 0;
            for (size_t i = 0; i < top.size(); ++i) {
                cum += std::exp((double) (top[i].first - top[0].first))/sum;
                if (cum >= top_p) {
                    keep = i + 1;
                    break;
                }
            }
        }
        if (min_p > 0.0f) {
            const float cut = top[0].first + std::log(min_p);
            size_t n = 1;
            while (n < keep && top[n].first >= cut) {
                n++;
            }
            keep = n;
        }
        std::vector<std::pair<int, double>> out(keep);
        double tot = 0;
        for (size_t i = 0; i < keep; ++i) {
            out[i] = {top[i].second, std::exp((double) (top[i].first - top[0].first)/temp)};
            tot += out[i].second;
        }
        for (auto & e : out) {
            e.second /= tot;
        }
        return out;
    }

    double uniform() {
        return std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    }

    int sample(const std::vector<std::pair<int, double>> & d) {
        double tot = 0;
        for (const auto & e : d) {
            tot += e.second;
        }
        const double u = uniform()*tot;
        double acc = 0;
        for (const auto & e : d) {
            acc += e.second;
            if (u < acc) {
                return e.first;
            }
        }
        return d.back().first;
    }

    int draw(const std::vector<std::pair<float, int>> & top) {
        return sample(probs(top));
    }
};

// speculative sampling (Leviathan et al.): keep draft d drawn from Q with probability min(1, P(d)/Q(d)), otherwise
// draw from max(0, P - Q). The kept tokens follow P exactly. Returns true if d is kept, else the replacement in out.
static bool spec_accept(picker & pk, const std::vector<std::pair<int, double>> & P, const std::vector<std::pair<int, double>> & Q, int d, int & out) {
    double pd = 0, qd = 0;
    for (const auto & e : P) {
        if (e.first == d) {
            pd = e.second;
        }
    }
    for (const auto & e : Q) {
        if (e.first == d) {
            qd = e.second;
        }
    }
    if (qd > 0 && pk.uniform() < std::min(1.0, pd/qd)) {
        return true;
    }
    std::vector<std::pair<int, double>> r;
    double sum = 0;
    for (const auto & e : P) {
        double q = 0;
        for (const auto & f : Q) {
            if (f.first == e.first) {
                q = f.second;
            }
        }
        const double v = std::max(0.0, e.second - q);
        if (v > 0) {
            r.push_back({e.first, v});
            sum += v;
        }
    }
    out = sum > 0 ? pk.sample(r) : pk.sample(P);
    return false;
}

static int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

// best of a cascade_out_topk row (k scores then k ids), ties by lower id as argmax
static int argmax_topk(const float * row, int k) {
    int best = 0;
    for (int i = 1; i < k; ++i) {
        if (row[i] > row[best] || (row[i] == row[best] && row[k + i] < row[k + best])) {
            best = i;
        }
    }
    return (int) row[k + best];
}

static bool g_early = false;

// stream rows (last token) at the end of each non-last stage of the last chain_decode, for early-exit guesses
static std::vector<std::vector<float>> g_stage_hc;

// CASCADE_HC_DEV=0: hand the stream between local stages through the host, with a wait per stage (the old path, whose
// per-stage times are compute times)
static bool g_hc_dev_used = false;

// link each local stage to the next one on the device (on) or go back to the host path; true if any pair is linked
static bool stage_links(std::vector<stage> & st, bool on) {
    static const bool allowed = getenv("CASCADE_HC_DEV") == nullptr || atoi(getenv("CASCADE_HC_DEV")) != 0;
    on = on && allowed && !g_early;
    bool any = false;
    for (size_t s = 0; s + 1 < st.size(); ++s) {
        if (st[s].rem || !st[s].ctx) {
            continue;
        }
        const bool link = on && !st[s + 1].rem && st[s + 1].ctx;
        if (st[s].linked != link) {
            st[s].linked = llama_cascade_hc_link(st[s].ctx, link ? st[s + 1].ctx : nullptr) && link;
        }
        any |= st[s].linked;
    }
    return any;
}

// decode tokens [pos0, pos0 + n) through all stages, the last stage outputs logits of the last token
static bool chain_decode(std::vector<stage> & st, const std::vector<llama_token> & toks, llama_pos pos0, int n_ubatch, int32_t n_hc, bool all_out = false,
        llama_seq_id seq = 0) {
    g_stage_hc.assign(st.size(), {});
    std::vector<float> hc;
    // a decode step: local stages hand the stream on the device and the host waits once, at the last stage
    g_hc_dev_used = stage_links(st, toks.size() <= 64 && (int) toks.size() <= n_ubatch);
    for (size_t off = 0; off < toks.size(); off += n_ubatch) {
        const int n = (int) std::min<size_t>(n_ubatch, toks.size() - off);
        const bool last_chunk = off + n == toks.size();
        for (size_t s = 0; s < st.size(); ++s) {
            const bool last_stage = s + 1 == st.size();
            if (st[s].rem) {
                const auto t0 = clk::now();
                const float * out = nullptr;
                if (last_stage || s == 0 || !stage_remote_decode(st[s], toks.data() + off, pos0 + (llama_pos) off, n, hc.data(), &out, seq)) {
                    return false;
                }
                hc.assign(out, out + (size_t) n*n_hc);
                g_stage_hc[s].assign(out + (size_t) (n - 1)*n_hc, out + (size_t) n*n_hc);
                st[s].ms += ms_since(t0);
                continue;
            }
            common_batch batch(st[s].ctx);
            for (int i = 0; i < n; ++i) {
                batch.add(toks[off + i], pos0 + (llama_pos) (off + i), seq, (last_stage || g_early) && last_chunk && (i == n - 1 || (all_out && last_stage)));
            }
            if (s > 0 && !st[s - 1].linked) {
                llama_cascade_set_hc(st[s].ctx, hc.data(), n);
            }
            const auto t0 = clk::now();
            if (llama_process(st[s].ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_ERR("cascade: stage %zu decode failed at pos %d (n = %d)\n", s, pos0 + (int) off, n);
                return false;
            }
            if (st[s].linked) {
                // compute is queued, the next stage's device waits for it
            } else if (!last_stage) {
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
// on_chunk(s, end): stage s has just decoded toks[0, end), called in its own thread before it goes on (checkpoints)
// want_state(s, end): on_chunk will take the partial state of stage s at end. A remote stage streams its chunks
// (CASCADE_NET_WINDOW in flight, default 2) and saves those states with the chunk; without want_state it streams
// only when there is no on_chunk.
static bool pipe_decode(std::vector<stage> & st, const std::vector<llama_token> & toks, llama_pos pos0, int n_ubatch, int32_t n_hc,
        const std::function<bool(size_t off, int n)> & on_last = nullptr,
        const std::function<void(int s, size_t end)> & on_chunk = nullptr,
        const std::function<bool(int s, size_t end)> & want_state = nullptr,
        llama_seq_id seq = 0) {
    stage_links(st, false);
    const int n_st = (int) st.size();
    const int n_chunks = (int) ((toks.size() + n_ubatch - 1)/n_ubatch);
    std::vector<std::vector<std::vector<float>>> out(n_st, std::vector<std::vector<float>>(n_chunks));
    std::vector<int> done(n_st, 0);
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<bool> failed{false};
    // a stage runs at most `lead` chunks ahead of the next: a fast front card would otherwise queue the stream rows of
    // the whole prompt on the host (n_hc floats a token, 8 GiB at 250K)
    static const int lead = [] { const char * e = getenv("CASCADE_PIPE_LEAD"); return e ? std::max(1, atoi(e)) : 4; }();

    static const int net_window = [] { const char * e = getenv("CASCADE_NET_WINDOW"); return e ? std::max(1, atoi(e)) : 2; }();

    // a remote middle stage: a sender thread puts chunk c on the wire as soon as the previous stage has it, this
    // thread takes the replies in order, so transfer both ways overlaps the remote compute
    auto remote_stream = [&](int s) {
        cnet::remote_stage & R = *st[s].rem;
        const int window = (want_state || !on_chunk) ? net_window : 1;
        int recvd = 0, sent = 0;
        double ms_send = 0;
        std::thread sender([&] {
            for (int c = 0; c < n_chunks; ++c) {
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&] { return (done[s - 1] > c && c - recvd < window) || failed; });
                    if (failed) {
                        return;
                    }
                }
                const size_t off = (size_t) c*n_ubatch;
                const int n = (int) std::min<size_t>(n_ubatch, toks.size() - off);
                const bool snap = on_chunk && want_state && want_state(s, off + n);
                const auto t0 = clk::now();
                const bool ok = R.send_decode(toks.data() + off, pos0 + (llama_pos) off, n, out[s - 1][c].data(), snap, seq);
                ms_send += ms_since(t0);
                std::vector<float>().swap(out[s - 1][c]);
                if (!ok) {
                    LOG_ERR("cascade: remote stage [%d, %d) send failed at chunk %d\n", st[s].il_begin, st[s].il_end, c);
                    cascade_stage_lost();
                    failed = true;
                    ::shutdown(R.fd, SHUT_RDWR);
                    cv.notify_all();
                    return;
                }
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    sent++;
                }
                cv.notify_all();
            }
        });
        double ms_recv = 0;
        for (int c = 0; c < n_chunks && !failed; ++c) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&] { return (c < sent && done[s + 1] >= c - lead) || failed; });
                if (failed) {
                    break;
                }
            }
            const size_t off = (size_t) c*n_ubatch;
            const int n = (int) std::min<size_t>(n_ubatch, toks.size() - off);
            const auto t0 = clk::now();
            if (!R.recv_decode(n)) {
                LOG_ERR("cascade: remote stage [%d, %d) failed at chunk %d (pos %d)\n", st[s].il_begin, st[s].il_end, c, pos0 + (int) off);
                cascade_stage_lost();
                failed = true;
                cv.notify_all();
                break;
            }
            ms_recv += ms_since(t0);
            out[s][c].assign(R.rows.data(), R.rows.data() + (size_t) n*n_hc);
            if (on_chunk) {
                on_chunk(s, off + n);
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                done[s]++;
                recvd++;
            }
            cv.notify_all();
        }
        sender.join();
        R.ms_net += ms_send + ms_recv;
        st[s].ms += ms_send + ms_recv;
    };

    std::vector<std::thread> th;
    for (int s = 0; s < n_st; ++s) {
        th.emplace_back([&, s]() {
            const bool last_stage = s + 1 == n_st;
            if (st[s].rem && !last_stage && s > 0) {
                remote_stream(s);
                return;
            }
            for (int c = 0; c < n_chunks && !failed; ++c) {
                if (s > 0 || !last_stage) {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&] { return ((s == 0 || done[s - 1] > c) && (last_stage || done[s + 1] >= c - lead)) || failed; });
                    if (failed) {
                        break;
                    }
                }
                const size_t off = (size_t) c*n_ubatch;
                const int n = (int) std::min<size_t>(n_ubatch, toks.size() - off);
                if (st[s].rem) {
                    const auto t0 = clk::now();
                    const float * o = nullptr;
                    if (last_stage || s == 0 || !stage_remote_decode(st[s], toks.data() + off, pos0 + (llama_pos) off, n, out[s - 1][c].data(), &o, seq)) {
                        failed = true;
                        cv.notify_all();
                        break;
                    }
                    std::vector<float>().swap(out[s - 1][c]);
                    out[s][c].assign(o, o + (size_t) n*n_hc);
                    if (on_chunk) {
                        on_chunk(s, off + n);
                    }
                    st[s].ms += ms_since(t0);
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        done[s]++;
                    }
                    cv.notify_all();
                    continue;
                }
                common_batch batch(st[s].ctx);
                for (int i = 0; i < n; ++i) {
                    batch.add(toks[off + i], pos0 + (llama_pos) (off + i), seq, last_stage && c == n_chunks - 1 && i == n - 1);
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
                    if (on_last && !on_last(off, n)) {
                        failed = true;
                        cv.notify_all();
                        break;
                    }
                }
                if (on_chunk) {
                    on_chunk(s, off + n);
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

// one decode step of several sequences through the stages; the last stage outputs logits for every row (batch index
// i = row i). The rows must be grouped by sequence, in increasing sequence order, the same count for each sequence:
// such a batch is one ubatch in batch order, and the stream rows follow the ubatch order.
static bool chain_step(std::vector<stage> & st, const std::vector<llama_token> & toks, const std::vector<llama_pos> & pos,
        const std::vector<llama_seq_id> & seqs, int32_t n_hc) {
    const int n = (int) toks.size();
    g_hc_dev_used = stage_links(st, n <= 64);
    std::vector<float> hc;
    for (size_t s = 0; s < st.size(); ++s) {
        const bool last_stage = s + 1 == st.size();
        if (st[s].rem) {
            const auto t0 = clk::now();
            if (last_stage || s == 0 || !st[s].rem->decode_multi(toks.data(), pos.data(), seqs.data(), n, hc.data())) {
                LOG_ERR("cascade: remote stage [%d, %d) decode of %d rows failed\n", st[s].il_begin, st[s].il_end, n);
                cascade_stage_lost();
                return false;
            }
            st[s].rem->ms_net += ms_since(t0);
            hc.assign(st[s].rem->rows.begin(), st[s].rem->rows.end());
            st[s].ms += ms_since(t0);
            continue;
        }
        common_batch batch(st[s].ctx);
        for (int i = 0; i < n; ++i) {
            batch.add(toks[i], pos[i], seqs[i], last_stage);
        }
        if (s > 0 && !st[s - 1].linked) {
            llama_cascade_set_hc(st[s].ctx, hc.data(), n);
        }
        const auto t0 = clk::now();
        if (llama_process(st[s].ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("cascade: stage %zu decode of %d sequences failed\n", s, n);
            return false;
        }
        if (last_stage) {
            llama_synchronize(st[s].ctx);
        } else if (!st[s].linked) {
            int32_t n_out = 0;
            const float * out = llama_cascade_get_hc(st[s].ctx, &n_out);
            if (!out || n_out != n) {
                LOG_ERR("cascade: stage %zu returned %d stream rows, expected %d\n", s, n_out, n);
                return false;
            }
            hc.assign(out, out + (size_t) n*n_hc);
        }
        st[s].ms += ms_since(t0);
    }
    return true;
}

// media entries (an image or audio chunk) through the stages, slot 0, no outputs: stage 0 takes the encoder's embeddings
// (n_embd_in floats a row), every later stage the stream rows. pos4 holds 4 positions an entry, section-major
// (pos4[j*n + i]); a model with 1-D positions reads the first section.
static bool media_decode(std::vector<stage> & st, const float * embd, int32_t n_embd_in, const std::vector<llama_pos> & pos4, int n,
        int n_ubatch, int32_t n_hc) {
    std::vector<float> zero((size_t) n_embd_in, 0.0f);
    std::vector<float> hc;
    std::vector<llama_pos> p, p1(4);
    std::vector<llama_token> toks;
    // the device handoff between local stages holds at most 64 rows (and one ubatch): an image is usually more, so
    // hand it through the host like a long prompt does (chain_decode), instead of keeping the last step's link
    g_hc_dev_used = stage_links(st, n <= 64 && n <= n_ubatch);
    for (int off = 0; off < n; off += n_ubatch) {
        const int k = std::min(n_ubatch, n - off);
        p.resize((size_t) 4*k);
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < k; ++i) {
                p[(size_t) j*k + i] = pos4[(size_t) j*n + off + i];
            }
        }
        toks.assign(k, 0);
        for (size_t s = 0; s < st.size(); ++s) {
            const bool last_stage = s + 1 == st.size();
            const auto t0 = clk::now();
            if (st[s].rem) {
                if (last_stage || s == 0 || !st[s].rem->decode(toks.data(), p[0], k, hc.data(), 0, p.data())) {
                    LOG_ERR("cascade: remote stage [%d, %d) media decode failed at pos %d (n = %d)\n", st[s].il_begin, st[s].il_end, p[0], k);
                    cascade_stage_lost();
                    return false;
                }
                st[s].rem->ms_net += ms_since(t0);
                hc.assign(st[s].rem->rows.begin(), st[s].rem->rows.end());
                st[s].ms += ms_since(t0);
                continue;
            }
            common_batch batch(st[s].ctx);
            for (int i = 0; i < k; ++i) {
                for (int j = 0; j < 4; ++j) {
                    p1[j] = p[(size_t) j*k + i];
                }
                const float * row = s == 0 ? embd + (size_t) (off + i)*n_embd_in : zero.data();
                batch.add_embd({row, 1, (size_t) n_embd_in}, p1.data(), 0, false);
            }
            if (s > 0 && !st[s - 1].linked) {
                llama_cascade_set_hc(st[s].ctx, hc.data(), k);
            }
            if (llama_process(st[s].ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_ERR("cascade: stage %zu media decode failed at pos %d (n = %d)\n", s, p[0], k);
                return false;
            }
            if (last_stage) {
                llama_synchronize(st[s].ctx);
            } else if (!st[s].linked) {
                int32_t n_out = 0;
                const float * out = llama_cascade_get_hc(st[s].ctx, &n_out);
                if (!out || n_out != k) {
                    LOG_ERR("cascade: stage %zu returned %d stream rows, expected %d\n", s, n_out, k);
                    return false;
                }
                hc.assign(out, out + (size_t) k*n_hc);
            }
            st[s].ms += ms_since(t0);
        }
    }
    return true;
}

// MTP speculative generation on the stage chain (greedy). Each step: the MTP head drafts n_draft tokens,
// the stages verify [x, d1..dn] in one pass, the accepted drafts and the bonus token are kept, the stages roll back
// past them, and the MTP head catches up on the accepted tokens with the target's hidden rows.
struct mtp_state {
    llama_context * ctx = nullptr;
    int32_t n_embd = 0;
    std::vector<float> zero;
};

// add entries (tok[i] at pos0 + i, state row h[i]) to the MTP context, output on the last one; returns false on error
static bool mtp_feed(mtp_state & m, const std::vector<llama_token> & toks, llama_pos pos0, const std::vector<const float *> & h, bool out_last,
        llama_seq_id seq = 0) {
    common_batch batch(m.ctx);
    for (size_t i = 0; i < toks.size(); ++i) {
        const int32_t idx = batch.add(toks[i], pos0 + (llama_pos) i, seq, out_last && i + 1 == toks.size());
        batch.set_embd_state(idx, { h[i], 1, (size_t) m.n_embd });
    }
    if (llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("cascade: MTP decode failed at pos %d (%zu tokens)\n", pos0, toks.size());
        return false;
    }
    return true;
}

// suffix drafter: find the latest earlier place where the last k tokens of hist (k from k_max down to k_min) appear,
// and return up to n tokens that followed them there
static std::vector<llama_token> suffix_draft(const std::vector<llama_token> & hist, int n, int k_min = 3, int k_max = 12) {
    const int h = (int) hist.size();
    for (int k = std::min(k_max, h - 1); k >= k_min; --k) {
        const llama_token * key = hist.data() + h - k;
        for (int i = h - k - 1; i >= 0; --i) {
            if (hist[i] != key[0] || std::memcmp(hist.data() + i, key, k*sizeof(llama_token)) != 0) {
                continue;
            }
            const int from = i + k;
            const int m = std::min(n, h - from);
            if (m > 0) {
                return std::vector<llama_token>(hist.begin() + from, hist.begin() + from + m);
            }
        }
    }
    return {};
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
