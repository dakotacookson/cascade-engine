// llama-cascade-stage: hosts one stage (a layer range) of the cascade engine for an engine on another machine.
// Takes the llama-server model and context flags; the layer range and the listen address come from the
// environment:
//   CASCADE_STAGE_LAYERS=15,28      layers [15, 28) (the engine's CASCADE_SPLIT must put a stage boundary on both)
//   CASCADE_STAGE_LISTEN=host:port  default 0.0.0.0:47500
//   CASCADE_STAGE_RS=2              recurrent-state snapshots for rollback, the engine's max(MTP drafts, 2)
// One engine connection at a time; a new connection starts from an empty cache, and the engine's hello may resize
// the window or ask for more sequences (the engine's --parallel slots; the context is rebuilt, the model stays loaded).

#include "cascade-args.h"
#include "cascade-core.h"
#include "cascade-net.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <thread>

#ifdef _WIN32
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")

// run netsh with these arguments, no window; its exit code, -1 if it did not start
static long run_netsh(const std::string & args) {
    std::string cmd = "netsh " + args;
    STARTUPINFOA si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (long) code;
}

// Windows Firewall blocks the engine's connection to a new listener: allow this program on this TCP port.
// Elevated: netsh adds the rule. Not elevated: the Windows admin prompt asks; with no desktop to show it, the log
// gives the command. CASCADE_STAGE_FIREWALL=0 leaves the firewall alone.
static void stage_firewall(int port) {
    const char * e = getenv("CASCADE_STAGE_FIREWALL");
    if (e && atoi(e) == 0) {
        return;
    }
    char exe[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, exe, sizeof(exe));
    if (n == 0 || n >= sizeof(exe)) {
        return;
    }
    const std::string name = "Cascade stage TCP " + std::to_string(port);
    if (run_netsh("advfirewall firewall show rule name=\"" + name + "\"") == 0) {
        return; // the rule is there
    }
    const std::string add = "advfirewall firewall add rule name=\"" + name + "\" dir=in action=allow protocol=TCP localport=" +
                            std::to_string(port) + " program=\"" + exe + "\" profile=any enable=yes";
    if (run_netsh(add) == 0) {
        LOG_INF("cascade-stage: added the Windows Firewall rule \"%s\"\n", name.c_str());
        return;
    }
    SHELLEXECUTEINFOA sei = {};
    sei.cbSize       = sizeof(sei);
    sei.fMask        = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_FLAG_NO_UI;
    sei.lpVerb       = "runas";
    sei.lpFile       = "netsh";
    sei.lpParameters = add.c_str();
    sei.nShow        = SW_HIDE;
    if (ShellExecuteExA(&sei) && sei.hProcess) {
        WaitForSingleObject(sei.hProcess, INFINITE);
        DWORD code = 1;
        GetExitCodeProcess(sei.hProcess, &code);
        CloseHandle(sei.hProcess);
        if (code == 0) {
            LOG_INF("cascade-stage: added the Windows Firewall rule \"%s\"\n", name.c_str());
            return;
        }
    }
    LOG_WRN("cascade-stage: could not add a Windows Firewall rule; the engine may not reach this machine. "
            "As an administrator run:\n  netsh %s\n", add.c_str());
}
#endif

static int env_i(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

// a small blocking queue with a capacity; close() wakes both sides. While requests keep coming (a decode step every
// few ms) pop spins up to CASCADE_STAGE_SPIN_US (default 20000, 0 = off) before it sleeps: waking a sleeping thread
// costs tens of microseconds on Linux and more on Windows, twice per step. An idle queue sleeps at once.
template <typename T> struct bqueue {
    std::deque<T> q;
    size_t cap = 2;
    bool closed = false;
    std::mutex m;
    std::condition_variable cv;
    std::atomic<size_t> n{0};
    std::atomic<bool> closed_a{false};
    std::chrono::steady_clock::time_point last_pop{};

    static int spin_us() {
        static const int us = [] { const char * e = getenv("CASCADE_STAGE_SPIN_US"); return e ? std::max(0, atoi(e)) : 20000; }();
        return us;
    }

    bool push(T v) {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return q.size() < cap || closed; });
        if (closed) {
            return false;
        }
        q.push_back(std::move(v));
        n.store(q.size(), std::memory_order_release);
        cv.notify_all();
        return true;
    }
    bool pop(T & v) {
        const auto now = std::chrono::steady_clock::now();
        if (spin_us() > 0 && n.load(std::memory_order_acquire) == 0 && now - last_pop < std::chrono::milliseconds(100)) {
            const auto until = now + std::chrono::microseconds(spin_us());
            while (n.load(std::memory_order_acquire) == 0 && !closed_a.load(std::memory_order_acquire) &&
                    std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
            }
        }
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return !q.empty() || closed; });
        if (q.empty()) {
            return false;
        }
        v = std::move(q.front());
        q.pop_front();
        n.store(q.size(), std::memory_order_release);
        last_pop = std::chrono::steady_clock::now();
        cv.notify_all();
        return true;
    }
    void close() {
        std::lock_guard<std::mutex> lk(m);
        closed = true;
        closed_a.store(true, std::memory_order_release);
        cv.notify_all();
    }
};

struct request {
    cnet::req_hdr h{};
    std::vector<uint8_t> in;
};

struct reply_msg {
    cnet::rep_hdr r{};
    std::vector<uint8_t> body;
};

struct stage_host {
    llama_model * model = nullptr;
    llama_context_params cp{};
    llama_context * ctx = nullptr;
    int32_t n_hc = 0, il_begin = 0, il_end = -1;
    std::map<uint64_t, std::vector<uint8_t>> states;
    uint64_t next_id = 1;
    size_t max_states = 64;
    std::vector<float> rows;
    int32_t sticky = 0; // the failure of a request that had no reply
    bool kv_unified_1 = false; // the flags' kv_unified, used with one sequence

    uint64_t save_state(llama_seq_id seq) {
        std::vector<uint8_t> b(llama_state_seq_get_size_ext(ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        b.resize(llama_state_seq_get_data_ext(ctx, b.data(), b.size(), seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        const uint64_t id = next_id++;
        states[id] = std::move(b);
        while (states.size() > max_states) {
            states.erase(states.begin());
        }
        return id;
    }

    // a new window or sequence count: the old context goes first so both never hold memory at once
    bool resize(uint32_t n_ctx, uint32_t n_seq) {
        if (n_ctx == 0) {
            n_ctx = ctx ? llama_n_ctx(ctx) : cp.n_ctx;
        }
        if (ctx && llama_n_ctx(ctx) == n_ctx && cp.n_seq_max == n_seq) {
            return true;
        }
        const uint32_t old = ctx ? llama_n_ctx(ctx) : cp.n_ctx;
        const uint32_t old_seq = cp.n_seq_max;
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
        states.clear();
        const auto t0 = clk::now();
        cp.n_ctx      = n_ctx;
        cp.n_seq_max  = n_seq;
        cp.kv_unified = n_seq > 1 ? true : kv_unified_1;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            LOG_ERR("cascade-stage: no context with n_ctx %u and %u sequences, back to %u and %u\n", n_ctx, n_seq, old, old_seq);
            cp.n_ctx      = old;
            cp.n_seq_max  = old_seq;
            cp.kv_unified = old_seq > 1 ? true : kv_unified_1;
            ctx = llama_init_from_model(model, cp);
            return false;
        }
        LOG_INF("cascade-stage: context rebuilt for n_ctx %u, %u sequences in %.1f s\n", llama_n_ctx(ctx), n_seq, ms_since(t0)/1000.0);
        return true;
    }

    int32_t decode(const request & q, std::vector<uint8_t> & body, uint32_t & n_out) {
        const cnet::req_hdr & h = q.h;
        const uint32_t n = h.n;
        const bool f16 = h.flags & cnet::F_ROWS_F16;
        const bool multi = h.flags & cnet::F_MULTI;
        const size_t tok_bytes = (size_t) n*sizeof(llama_token)*(multi ? 3 : 1);
        if (h.bytes < tok_bytes) {
            return 1;
        }
        if (n == 0 || n > llama_n_batch(ctx) || h.a < 0) {
            return 6;
        }
        const llama_token * toks = (const llama_token *) q.in.data();
        const int32_t * pos  = multi ? (const int32_t *) q.in.data() + n : nullptr;
        const int32_t * seqs = multi ? (const int32_t *) q.in.data() + 2*n : nullptr;
        const llama_seq_id seq = cnet::flags_seq(h.flags);
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        for (uint32_t i = 0; i < n; ++i) {
            const llama_seq_id si = multi ? seqs[i] : seq;
            if (toks[i] < 0 || toks[i] >= n_vocab || si < 0 || si >= (llama_seq_id) cp.n_seq_max || (multi && pos[i] < 0)) {
                return 7;
            }
        }
        rows.resize((size_t) n*n_hc);
        if (il_begin > 0 && !cnet::unpack_rows(q.in.data() + tok_bytes, h.bytes - tok_bytes, rows.size(), f16, rows.data())) {
            return 2;
        }
        common_batch batch(ctx);
        for (uint32_t i = 0; i < n; ++i) {
            batch.add(toks[i], multi ? pos[i] : h.a + (llama_pos) i, multi ? seqs[i] : seq, false);
        }
        if (il_begin > 0) {
            llama_cascade_set_hc(ctx, rows.data(), (int32_t) n);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("cascade-stage: decode failed at pos %d (n = %u)\n", h.a, n);
            return 3;
        }
        int32_t k = 0;
        const float * o = llama_cascade_get_hc(ctx, &k);
        if (!o || k != (int32_t) n) {
            return 4;
        }
        cnet::pack_rows(o, (size_t) n*n_hc, f16, body);
        if ((h.flags & cnet::F_SNAP) && !multi) {
            const uint64_t id = save_state(seq);
            const size_t at = body.size();
            body.resize(at + 8);
            memcpy(body.data() + at, &id, 8);
        }
        n_out = n;
        return 0;
    }

    // one request, in order; false = the engine said goodbye
    bool handle(request & q, bqueue<reply_msg> & replies) {
        const auto t0 = clk::now();
        reply_msg m;
        int32_t status = 0;
        const llama_seq_id seq = cnet::flags_seq(q.h.flags);
        if (q.h.op != cnet::OP_HELLO && q.h.op != cnet::OP_DECODE && seq >= (llama_seq_id) cp.n_seq_max) {
            status = 8;
        } else switch (q.h.op) {
            case cnet::OP_HELLO: {
                uint32_t hello[2] = { 0, 1 };
                if (q.h.bytes == sizeof(hello)) {
                    memcpy(hello, q.in.data(), sizeof(hello));
                }
                if (hello[0] != cnet::PROTO_VERSION) {
                    LOG_ERR("cascade-stage: the engine speaks protocol %u, this build %u: run the same build on both sides\n",
                            hello[0], cnet::PROTO_VERSION);
                    status = 10;
                } else if (hello[1] < 1 || hello[1] > 256 || (q.h.a > 0 && (uint32_t) q.h.a > llama_model_n_ctx_train(model)) ||
                           !resize(q.h.a > 0 ? (uint32_t) q.h.a : 0, hello[1])) {
                    status = 5;
                }
                int32_t v[5] = { n_hc, il_begin, il_end, (int32_t) llama_n_ctx(ctx), (int32_t) cnet::PROTO_VERSION };
                m.body.assign((uint8_t *) v, (uint8_t *) v + sizeof(v));
            } break;
            case cnet::OP_DECODE:
                status = decode(q, m.body, m.r.n);
                break;
            case cnet::OP_SEQ_RM:
                status = llama_memory_seq_rm(llama_get_memory(ctx), seq, q.h.a, -1) ? 0 : 1;
                break;
            case cnet::OP_KV_RM:
                status = llama_cascade_kv_rm(ctx, seq, q.h.a) ? 0 : 1;
                break;
            case cnet::OP_SEQ_CLEAR:
                status = llama_memory_seq_rm(llama_get_memory(ctx), seq, -1, -1) ? 0 : 1;
                break;
            case cnet::OP_CLEAR:
                llama_memory_clear(llama_get_memory(ctx), true);
                states.clear();
                break;
            case cnet::OP_STATE_GET: {
                const uint64_t id = save_state(seq);
                m.body.assign((uint8_t *) &id, (uint8_t *) &id + 8);
            } break;
            case cnet::OP_STATE_SET: {
                uint64_t id = 0;
                if (q.h.bytes == 8) {
                    memcpy(&id, q.in.data(), 8);
                }
                auto it = states.find(id);
                const bool set = it != states.end() &&
                    llama_state_seq_set_data_ext(ctx, it->second.data(), it->second.size(), seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == it->second.size();
                status = set ? 0 : 1;
            } break;
            case cnet::OP_BYE:
                return false;
            default:
                status = 9;
        }
        if (q.h.flags & cnet::F_NOREPLY) {
            if (status != 0 && sticky == 0) {
                LOG_ERR("cascade-stage: op %u (a = %d) failed with %d, reported with the next reply\n", q.h.op, q.h.a, status);
                sticky = status;
            }
            return true;
        }
        if (status == 0 && sticky != 0) {
            status = sticky;
            m.body.clear();
            m.r.n = 0;
        }
        sticky = 0;
        if (status != 0) {
            m.body.clear();
            m.r.n = 0;
        }
        m.r.status = status;
        m.r.bytes  = m.body.size();
        m.r.ms     = (float) ms_since(t0);
        replies.push(std::move(m));
        return true;
    }

    // the next request is read while this one computes, the last reply is sent meanwhile too
    void serve(int fd) {
        const uint64_t max_req_bytes = (uint64_t) llama_n_batch(ctx)*(3*sizeof(llama_token) + (uint64_t) n_hc*sizeof(float)) + 64;
        bqueue<request> requests;
        bqueue<reply_msg> replies;
        std::thread reader([&] {
            for (;;) {
                request q;
                if (!cnet::recv_all(fd, &q.h, sizeof(q.h))) {
                    break;
                }
                // a request carries at most a full batch of token ids and f32 rows
                if (q.h.bytes > max_req_bytes) {
                    LOG_ERR("cascade-stage: request of %llu bytes refused\n", (unsigned long long) q.h.bytes);
                    break;
                }
                q.in.resize(q.h.bytes);
                if (q.h.bytes && !cnet::recv_all(fd, q.in.data(), q.h.bytes)) {
                    break;
                }
                const bool bye = q.h.op == cnet::OP_BYE;
                if (!requests.push(std::move(q)) || bye) {
                    break;
                }
            }
            requests.close();
        });
        std::thread writer([&] {
            reply_msg m;
            while (replies.pop(m)) {
                if (!cnet::send_v(fd, &m.r, sizeof(m.r), m.body.data(), m.body.size())) {
                    break;
                }
            }
            replies.close();
        });
        request q;
        while (requests.pop(q)) {
            if (!handle(q, replies)) {
                break;
            }
        }
        replies.close();
        requests.close();
        ::shutdown(fd, SHUT_RDWR);
        reader.join();
        writer.join();
    }
};

int cascade_stage_main(int argc, char ** argv) {
    common_params params;
    common_init();
    cascade_args cargs(argc, argv);
    if (!cargs.ok || !common_params_parse(cargs.argc(), cargs.argv(), params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    llama_backend_init();
    llama_numa_init(params.numa);
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
    params.load_mtp = env_i("CASCADE_LOAD_MTP", 1) != 0;
    if (!getenv("CASCADE_PLE_HOST")) {
        cascade_setenv("CASCADE_PLE_HOST", "1");
    }

    stage_host sh;
    {
        const char * l = getenv("CASCADE_STAGE_LAYERS");
        if (!l || sscanf(l, "%d,%d", &sh.il_begin, &sh.il_end) != 2 || sh.il_begin <= 0) {
            LOG_ERR("cascade-stage: set CASCADE_STAGE_LAYERS=begin,end (begin > 0, end -1 for the last layer)\n");
            return 1;
        }
    }
    const std::string listen_on = getenv("CASCADE_STAGE_LISTEN") ? getenv("CASCADE_STAGE_LISTEN") : "0.0.0.0:47500";
    sh.max_states = (size_t) std::max(1, env_i("CASCADE_STAGE_MAX_STATES", 64));

    const auto t0 = clk::now();
    auto ir = common_init_from_params(params, /*model_only*/ true);
    llama_model * model = ir->model();
    if (!model) {
        LOG_ERR("cascade-stage: failed to load the model\n");
        return 1;
    }
    sh.n_hc = llama_cascade_n_hc(model);
    sh.model = model;
    sh.cp = common_context_params_to_llama(params);
    sh.cp.n_seq_max        = 1;
    sh.kv_unified_1        = sh.cp.kv_unified;
    sh.cp.cascade_il_begin = sh.il_begin;
    sh.cp.cascade_il_end   = sh.il_end;
    sh.cp.cascade_out_topk = 0;
    sh.cp.n_rs_seq         = (uint32_t) std::max(2, env_i("CASCADE_STAGE_RS", 2));
    sh.ctx = llama_init_from_model(model, sh.cp);
    if (!sh.ctx) {
        LOG_ERR("cascade-stage: failed to create the stage context\n");
        return 1;
    }
    LOG_INF("cascade-stage: layers [%d, %d), n_hc %d, n_ctx %u, loaded in %.0f s\n", sh.il_begin, sh.il_end, sh.n_hc,
            llama_n_ctx(sh.ctx), ms_since(t0)/1000.0);

    const size_t c = listen_on.rfind(':');
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t) atoi(listen_on.substr(c + 1).c_str()));
    if (inet_pton(AF_INET, listen_on.substr(0, c).c_str(), &addr.sin_addr) != 1) {
        LOG_ERR("cascade-stage: bad listen address %s\n", listen_on.c_str());
        return 1;
    }
    cnet::net_init();
#ifdef _WIN32
    stage_firewall(ntohs(addr.sin_port));
#endif
    const int ls = (int) ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char *) &one, sizeof(one));
    if (ls < 0 || ::bind(ls, (sockaddr *) &addr, sizeof(addr)) != 0 || ::listen(ls, 1) != 0) {
        LOG_ERR("cascade-stage: cannot listen on %s\n", listen_on.c_str());
        return 1;
    }
    LOG_INF("cascade-stage: READY, listening on %s\n", listen_on.c_str());
    for (;;) {
        const int fd = (int) ::accept(ls, nullptr, nullptr);
        if (fd < 0) {
            continue;
        }
        cnet::tune(fd);
        llama_memory_clear(llama_get_memory(sh.ctx), true);
        sh.states.clear();
        LOG_INF("cascade-stage: engine connected\n");
        sh.sticky = 0;
        sh.serve(fd);
        cnet::close_socket(fd);
        LOG_INF("cascade-stage: engine disconnected\n");
    }
}

#ifndef CASCADE_NO_MAIN
int main(int argc, char ** argv) {
    return cascade_stage_main(argc, argv);
}
#endif
