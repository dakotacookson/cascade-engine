// llama-cascade-server --cascade-probe: times one layer of each kind on each card of this machine and writes what
// the layout planner needs as JSON: per card free memory, per layer weight bytes, per (card, layer kind) the decode
// time of a 1 and a 3 token step at several cache fills, and the cache and compute bytes of one layer at n_ctx.
// Run it on every machine with the flags that machine will serve with (model, -ngl, devices, --ctx-size, cache types).

#include "cascade-args.h"

#include "arg.h"
#include "common.h"
#include "fit.h"
#include "gguf.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
#include <csignal>
#include <set>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#endif

using pclock = std::chrono::steady_clock;

// sample of what a model is asked to write: chat, prose, code, markup, numbers. --cascade-probe-text FILE uses your own.
static const char * k_sample_text = R"SAMPLE(Sure! Here's a quick overview of how the pieces fit together, and then I'll walk through the code.

The server keeps one conversation in memory. When a new message arrives, it compares the prompt with what it already
has, keeps the shared beginning, and only reads the new part. That is why the second reply in a long chat starts so
much faster than the first one: most of the work was already done.

## Steps

1. Install the dependencies with `pip install -r requirements.txt`.
2. Copy `config.example.yaml` to `config.yaml` and set the model path.
3. Run `python main.py --port 8080` and open http://localhost:8080 in your browser.

```python
import json
from pathlib import Path


def load_settings(path: str) -> dict:
    """Read the settings file, falling back to defaults for missing keys."""
    defaults = {"host": "127.0.0.1", "port": 8080, "threads": 4, "timeout": 30.0}
    p = Path(path)
    if not p.exists():
        return defaults
    with p.open() as f:
        data = json.load(f)
    return {**defaults, **data}


class Cache:
    def __init__(self, capacity=128):
        self.capacity = capacity
        self.items = {}

    def get(self, key, default=None):
        return self.items.get(key, default)

    def put(self, key, value):
        if len(self.items) >= self.capacity:
            self.items.pop(next(iter(self.items)))
        self.items[key] = value
```

```cpp
#include <vector>
#include <algorithm>

int count_above(const std::vector<int> & v, int limit) {
    return (int) std::count_if(v.begin(), v.end(), [limit](int x) { return x > limit; });
}
```

| Option    | Default | Meaning                            |
|-----------|---------|------------------------------------|
| threads   | 4       | worker threads for request parsing |
| timeout   | 30.0    | seconds before a request is closed |

In 2023 the team measured an average latency of 41.7 ms, down from 96.3 ms the year before, a drop of about 57%.
The budget for the next quarter is $12,500, split 60/40 between hardware and hosting.

Honestly, I think the best approach depends on what you care about most. If you want something simple that works
today, go with the first option. If you expect the project to grow, the second one will save you time later, even
though it takes a bit longer to set up. Let me know which way you're leaning and I can help with the details!

The old lighthouse stood at the edge of the cliff, its white paint peeling in long strips. Every evening the keeper
climbed the spiral stairs, counted the steps out of habit, and lit the lamp as the fishing boats turned for home.
)SAMPLE";

static std::string jstr(const std::string & s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
        }
        o += (unsigned char) c < 0x20 ? ' ' : c;
    }
    return o + "\"";
}

// weight bytes of every blk.N tensor, plus everything else under -1
static std::map<int, size_t> layer_weight_bytes(const std::string & path) {
    std::map<int, size_t> out;
    gguf_context * g = gguf_init_from_file(path.c_str(), { /*no_alloc*/ true, /*ctx*/ nullptr });
    if (!g) {
        return out;
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const char * name = gguf_get_tensor_name(g, i);
        int il = -1;
        if (sscanf(name, "blk.%d.", &il) != 1) {
            il = strncmp(name, "output", 6) == 0 ? -2 : -1; // -2: output norm and head, -1: embeddings and the rest
        }
        out[il] += gguf_get_tensor_size(g, i);
    }
    gguf_free(g);
    return out;
}

struct probe_point {
    int    pos;
    double ms1, ms3;
};

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

#ifdef _WIN32
#define cascade_environ _environ
#else
extern char ** environ;
#define cascade_environ environ
#endif

static char        g_step[256];
static std::string g_skip_path;
static std::set<std::string> g_skip;

static void probe_note_crash() {
    static bool noted = false; // an abort reaches both the ggml callback and the signal handler
    if (noted || !g_step[0] || g_skip_path.empty()) {
        return;
    }
    noted = true;
    const size_t n = strlen(g_step);
    g_step[n] = '\n';
#ifdef _WIN32
    HANDLE h = CreateFileA(g_skip_path.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        DWORD w = 0;
        WriteFile(h, g_step, (DWORD) (n + 1), &w, nullptr);
        CloseHandle(h);
    }
#else
    const int fd = open(g_skip_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
        (void) !write(fd, g_step, n + 1);
        close(fd);
    }
#endif
    g_step[n] = 0;
}

static void probe_on_abort(const char * msg) {
    fprintf(stderr, "%s\n", msg);
    probe_note_crash();
}

static void probe_on_signal(int sig) {
    probe_note_crash();
    signal(sig, SIG_DFL);
    raise(sig);
}

#ifdef _WIN32
static LONG WINAPI probe_on_exception(EXCEPTION_POINTERS *) {
    probe_note_crash();
    return EXCEPTION_CONTINUE_SEARCH;
}
#endif

// enter a step; false if an earlier run crashed in it
static bool probe_step(const std::string & name) {
    snprintf(g_step, sizeof(g_step), "%s", name.c_str());
    if (g_skip.count(name)) {
        LOG_WRN("cascade-probe: skipping %s: an earlier run stopped there\n", name.c_str());
        return false;
    }
    return true;
}

static void probe_load_skips() {
    if (FILE * f = fopen(g_skip_path.c_str(), "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            line[strcspn(line, "\n")] = 0;
            if (line[0]) {
                g_skip.insert(line);
            }
        }
        fclose(f);
    }
}

// run the probe in a child; when the child dies in a step, run it again with that step skipped
#ifdef _WIN32
static int probe_supervise(int, char **) {
    std::remove(g_skip_path.c_str());
    // the child is in a job that ends with this process: stopping the probe stops its child too
    HANDLE job = CreateJobObjectA(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li = {};
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (job) {
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li));
    }
    SetEnvironmentVariableA("CASCADE_PROBE_CHILD", "1");
    for (int attempt = 0; attempt < 64; ++attempt) {
        probe_load_skips();
        const size_t n_skip = g_skip.size();
        STARTUPINFOW si = {};
        si.cb         = sizeof(si);
        si.dwFlags    = STARTF_USESTDHANDLES;
        si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
        si.hStdError  = GetStdHandle(STD_ERROR_HANDLE);
        PROCESS_INFORMATION pi = {};
        std::wstring cmd = GetCommandLineW();
        if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED, nullptr, nullptr, &si, &pi)) {
            fprintf(stderr, "cascade-probe: cannot start the probe (error %lu)\n", GetLastError());
            return 1;
        }
        if (job) {
            AssignProcessToJobObject(job, pi.hProcess);
        }
        ResumeThread(pi.hThread);
        WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD code = 1;
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        g_skip.clear();
        probe_load_skips();
        if (g_skip.size() == n_skip) {
            if (code >= 0xC0000000u || code == 3) { // an exception or abort() outside any step
                fprintf(stderr, "cascade-probe: stopped (code 0x%lx) outside any step\n", code);
                return 1;
            }
            return (int) code;
        }
        fprintf(stderr, "cascade-probe: stopped in a step (code 0x%lx); running again without it\n", code);
    }
    return 1;
}
#else
static int probe_supervise(int argc, char ** argv) {
    std::vector<char *> cargv;
    std::string self = "/proc/self/exe", mode = "--cascade-probe";
    cargv.push_back(argv[0]);
    cargv.push_back(mode.data());
    for (int i = 1; i < argc; ++i) {
        cargv.push_back(argv[i]);
    }
    cargv.push_back(nullptr);
    std::remove(g_skip_path.c_str());
    for (int attempt = 0; attempt < 64; ++attempt) {
        probe_load_skips();
        const size_t n_skip = g_skip.size();
        const pid_t pid = fork();
        if (pid == 0) {
#ifdef __linux__
            prctl(PR_SET_PDEATHSIG, SIGTERM); // stopping the probe stops its child too
#endif
            setenv("CASCADE_PROBE_CHILD", "1", 1);
            execv(self.c_str(), cargv.data());
            _exit(127);
        }
        int st = 0;
        if (pid < 0 || waitpid(pid, &st, 0) < 0) {
            return 1;
        }
        if (WIFEXITED(st)) {
            return WEXITSTATUS(st);
        }
        g_skip.clear();
        probe_load_skips();
        if (g_skip.size() == n_skip) {
            fprintf(stderr, "cascade-probe: stopped by signal %d outside any step\n", WTERMSIG(st));
            return 1;
        }
        fprintf(stderr, "cascade-probe: stopped in a step (signal %d); running again without it\n", WTERMSIG(st));
    }
    return 1;
}
#endif

int cascade_probe_main(int argc, char ** argv) {
    {
        // the report path, from the flag or the environment: the skip list sits next to it
        const char * op = getenv("CASCADE_PROBE_OUT");
        for (int i = 1; i + 1 < argc; ++i) {
            if (strcmp(argv[i], "--cascade-probe-out") == 0) {
                op = argv[i + 1];
            }
        }
        g_skip_path = std::string(op ? op : "cascade-probe") + ".skip";
    }
    if (!getenv("CASCADE_PROBE_CHILD")) {
        return probe_supervise(argc, argv);
    }
    probe_load_skips();
    ggml_set_abort_callback(probe_on_abort);
#ifdef _WIN32
    SetUnhandledExceptionFilter(probe_on_exception);
    for (int sig : { SIGABRT, SIGFPE, SIGILL }) {
        signal(sig, probe_on_signal);
    }
#else
    for (int sig : { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT }) {
        signal(sig, probe_on_signal);
    }
#endif
    // the flags and environment this machine runs with: the planner writes its launch scripts from them
    std::vector<std::string> run_args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cascade-probe-out" || a == "--cascade-probe-text") {
            ++i;
            continue;
        }
        run_args.push_back(a);
    }
    std::vector<std::string> run_env;
    for (char ** e = cascade_environ; e && *e; ++e) {
        const std::string kv = *e;
        if ((kv.rfind("CASCADE_", 0) == 0 && kv.rfind("CASCADE_PROBE_", 0) != 0) || kv.rfind("GGML_", 0) == 0 || kv.rfind("CUDA_", 0) == 0) {
            run_env.push_back(kv);
        }
    }

    common_params params;
    common_init();
    cascade_args cargs(argc, argv);
    if (!cargs.ok || !common_params_parse(cargs.argc(), cargs.argv(), params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    const char * out_path = getenv("CASCADE_PROBE_OUT");
    cascade_setenv("CASCADE_INPUT_NET", "1"); // the probe runs stages any model may leave inputs unused in
    llama_backend_init();
    llama_numa_init(params.numa);
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };

    auto ir = common_init_from_params(params, /*model_only*/ true);
    llama_model * model = ir ? ir->model() : nullptr;
    if (!model) {
        LOG_ERR("cascade-probe: failed to load the model\n");
        return 1;
    }
    const int n_layer = llama_model_n_layer(model);
    const int n_hc    = llama_cascade_n_hc(model);
    char arch[64] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));

    llama_context_params cp = common_context_params_to_llama(params);
    cp.n_seq_max = 1;
    cp.n_rs_seq  = 2;
    const int n_ctx    = (int) cp.n_ctx;
    const int n_ubatch = (int) cp.n_ubatch;
    if (n_hc <= 0) {
        LOG_ERR("cascade-probe: this model has no stage support (architecture %s), nothing to plan\n", arch);
        return 1;
    }

    const auto wbytes = layer_weight_bytes(params.model.path);

    // which layer boundaries can be machine boundaries: run a short prompt through the whole model and through the
    // model split at each boundary; where the two agree, a stage can end there. Models without stage code of their
    // own are cut from their whole graph, and a model whose layers need more than the stream between them refuses.
    std::string splits;
    std::vector<int> split_ok;
    {
        const llama_vocab * pv = llama_model_get_vocab(model);
        const int pn_vocab = llama_vocab_n_tokens(pv);
        auto ptoks = common_tokenize(pv, "The quick brown fox jumps over the lazy dog. In 2024 the team shipped version 3.1 "
                                         "of the compiler, which fixed 42 bugs and made builds about 18% faster.", true, false);
        if (ptoks.size() > 32) {
            ptoks.resize(32);
        }
        const int n = (int) ptoks.size();
        auto run = [&](int b, int e, const float * h_in, std::vector<float> * h_out, std::vector<float> * logits) -> bool {
            llama_context_params c = cp;
            c.n_ctx            = 512;
            c.cascade_il_begin = b;
            c.cascade_il_end   = e;
            c.cascade_out_topk = 0;
            llama_context * ctx = llama_init_from_model(model, c);
            if (!ctx) {
                return false;
            }
            common_batch batch(ctx);
            for (int i = 0; i < n; ++i) {
                batch.add(ptoks[i], i, 0, logits && i == n - 1);
            }
            if (h_in) {
                llama_cascade_set_hc(ctx, h_in, n);
            }
            bool ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            if (ok && h_out) {
                int32_t m = 0;
                const float * h = llama_cascade_get_hc(ctx, &m);
                ok = h && m == n;
                if (ok) {
                    h_out->assign(h, h + (size_t) n*n_hc);
                }
            }
            if (ok && logits) {
                const float * l = llama_get_logits_ith(ctx, -1);
                ok = l != nullptr;
                if (ok) {
                    logits->assign(l, l + pn_vocab);
                }
            }
            llama_free(ctx);
            return ok;
        };
        auto argmax = [](const std::vector<float> & v) { return (int) (std::max_element(v.begin(), v.end()) - v.begin()); };
        std::vector<float> full;
        if (!probe_step("whole") || !run(0, -1, nullptr, nullptr, &full)) {
            LOG_ERR("cascade-probe: the model does not run whole with these settings\n");
            return 1;
        }
        double scale = 0.0;
        for (float x : full) {
            scale = std::max(scale, (double) std::fabs(x));
        }
        for (int k = 1; k < n_layer; ++k) {
            std::vector<float> h, l;
            const bool ran = probe_step("split " + std::to_string(k)) && run(0, k, nullptr, &h, nullptr) && run(k, -1, h.data(), nullptr, &l);
            double diff = -1.0;
            bool ok = false;
            if (ran) {
                diff = 0.0;
                for (int i = 0; i < pn_vocab; ++i) {
                    diff = std::max(diff, (double) std::fabs(full[i] - l[i]));
                }
                ok = argmax(full) == argmax(l) && diff <= 0.01*scale;
            }
            if (ok) {
                split_ok.push_back(k);
            }
            splits += (splits.empty() ? "" : ", ") + std::string("{\"at\": ") + std::to_string(k) + ", \"ok\": " +
                      (ok ? "true" : "false") + ", \"max_diff\": " + std::to_string(diff) + "}";
            LOG_INF("cascade-probe: split before layer %d: %s (largest logit difference %.4f of %.2f)\n", k,
                    ok ? "ok" : (ran ? "outputs differ" : "cannot split here"), diff, scale);
        }
        LOG_INF("cascade-probe: %zu of %d layer boundaries can be machine boundaries\n", split_ok.size(), n_layer - 1);
        g_step[0] = 0;
    }

    // one probe per (card, layer kind): the layers of that kind on that card, past layer 0 first; when one cannot run
    // alone the next is tried, and a kind none of whose layers runs alone is estimated from the others below
    std::map<std::pair<int, int>, std::vector<int>> pick;
    for (int il = 1; il <= n_layer; ++il) {
        const int l = il % n_layer;
        auto & v = pick[{ llama_cascade_layer_dev(model, l), llama_cascade_layer_kind(model, l) }];
        if (v.size() < 3) {
            v.push_back(l);
        }
    }
    struct unmeasured { int dev, kind; };
    std::vector<unmeasured> missing;
    struct measured { int dev, kind, layer; size_t kv_bytes, compute_bytes; std::vector<int> pos; std::vector<double> ms1, ms3; };
    std::vector<measured> got;

    std::vector<int> fills;
    for (int p : { 1024, 8192, 32768, 131072, 262144, 524288, 1048576 }) {
        if (p + 256 < n_ctx) {
            fills.push_back(p);
        }
    }
    fills.push_back(std::max(256, n_ctx - 256));

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> hc((size_t) n_hc * n_ubatch);
    for (auto & v : hc) {
        v = nd(rng);
    }
    const llama_token tok = 100;

    for (const auto & kv : pick) {
      const int dev = kv.first.first, kind = kv.first.second;
      bool done = false;
      for (const int il : kv.second) {
        if (done || !probe_step("time " + std::to_string(il))) {
            continue;
        }
        llama_context_params c = cp;
        c.cascade_il_begin = il;
        c.cascade_il_end   = il + 1;
        c.cascade_out_topk = 0;
        llama_context * ctx = llama_init_from_model(model, c);
        if (!ctx) {
            LOG_WRN("cascade-probe: layer %d cannot run alone\n", il);
            continue;
        }
        size_t kv_bytes = 0, compute_bytes = 0;
        for (const auto & r : common_memory_breakdown_rows(ctx)) {
            if (r.kind == common_memory_breakdown_row::DEVICE) {
                kv_bytes      += r.context;
                compute_bytes += r.compute;
            }
        }

        int pos = 0;
        auto step = [&](int n) -> bool {
            common_batch batch(ctx);
            for (int i = 0; i < n; ++i) {
                batch.add(tok, pos + i, 0, false); // layers only: the output head is timed on its own below
            }
            if (il > 0) {
                llama_cascade_set_hc(ctx, hc.data(), n);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return false;
            }
            llama_synchronize(ctx);
            pos += n;
            return true;
        };
        // recurrent layers cost the same at any fill: one point is enough
        const std::vector<int> at = (kind & 1) ? std::vector<int>{ fills.front() } : fills;
        std::vector<probe_point> pts;
        const auto t0 = pclock::now();
        bool ok = true;
        for (int target : at) {
            while (ok && pos < target) {
                ok = step(std::min(n_ubatch, target - pos));
            }
            if (!ok) {
                break;
            }
            std::vector<double> t1, t3;
            for (int r = 0; r < 23 && ok; ++r) {
                for (int n : { 3, 1 }) {
                    const auto a = pclock::now();
                    ok = ok && step(n);
                    const double ms = std::chrono::duration<double, std::milli>(pclock::now() - a).count();
                    if (r >= 3) {
                        (n == 3 ? t3 : t1).push_back(ms);
                    }
                }
            }
            pts.push_back({ target, median(t1), median(t3) });
            LOG_INF("cascade-probe: card %d, layer %d (kind %d), fill %d: %.3f ms (1 token), %.3f ms (3 tokens)\n",
                    dev, il, kind, target, pts.back().ms1, pts.back().ms3);
        }
        llama_free(ctx);
        if (!ok) {
            LOG_WRN("cascade-probe: layer %d failed at position %d\n", il, pos);
            continue;
        }
        LOG_INF("cascade-probe: card %d, layer %d done in %.1f s, cache %.1f MiB, compute %.1f MiB\n", dev, il,
                std::chrono::duration<double>(pclock::now() - t0).count(), kv_bytes / 1048576.0, compute_bytes / 1048576.0);

        measured m = { dev, kind, il, kv_bytes, compute_bytes, {}, {}, {} };
        for (const auto & q : pts) {
            m.pos.push_back(q.pos);
            m.ms1.push_back(q.ms1);
            m.ms3.push_back(q.ms3);
        }
        got.push_back(m);
        done = true;
      }
      if (!done) {
          missing.push_back({ dev, kind });
      }
    }
    g_step[0] = 0;

    // a kind no layer of which ran alone: scale a measured layer by weight size, from the same card when there is one
    auto wsize = [&](int il) { const auto it = wbytes.find(il); return it == wbytes.end() ? (size_t) 0 : it->second; };
    const size_t n_measured = got.size();
    for (const auto & u : missing) {
        // closest measured layer: same card first, then same recurrent / attention nature
        const measured * ref = nullptr;
        int best = -1;
        for (size_t i = 0; i < n_measured; ++i) {
            const int score = 2*(got[i].dev == u.dev) + ((got[i].kind & 1) == (u.kind & 1));
            if (score > best) {
                best = score;
                ref = &got[i];
            }
        }
        if (!ref) {
            continue;
        }
        int il = -1;
        for (int l = 0; l < n_layer; ++l) {
            if (llama_cascade_layer_dev(model, l) == u.dev && llama_cascade_layer_kind(model, l) == u.kind) {
                il = l;
                break;
            }
        }
        const double r = wsize(ref->layer) ? (double) wsize(il) / wsize(ref->layer) : 1.0;
        measured m = *ref;
        m.dev = u.dev;
        m.kind = u.kind;
        m.layer = -1 - il; // negative: estimated from layer ref->layer
        for (auto & v : m.ms1) { v *= r; }
        for (auto & v : m.ms3) { v *= r; }
        got.push_back(m);
        LOG_WRN("cascade-probe: card %d, layer kind %d: no layer ran alone, estimated from layer %d (weights x%.2f)\n",
                u.dev, u.kind, ref->layer, r);
    }
    if (got.empty()) {
        LOG_WRN("cascade-probe: no layer could be timed alone: the planner will keep this model whole on one machine\n");
    }
    std::string costs;
    for (const auto & m : got) {
        std::string p;
        for (size_t i = 0; i < m.pos.size(); ++i) {
            p += (p.empty() ? "" : ", ") + std::string("{\"pos\": ") + std::to_string(m.pos[i]) + ", \"ms1\": " + std::to_string(m.ms1[i]) +
                 ", \"ms3\": " + std::to_string(m.ms3[i]) + "}";
        }
        costs += (costs.empty() ? "" : ",\n") + std::string("    {\"dev\": ") + std::to_string(m.dev) + ", \"kind\": " + std::to_string(m.kind) +
                 ", \"layer\": " + std::to_string(m.layer < 0 ? -1 - m.layer : m.layer) + ", \"estimated\": " + (m.layer < 0 ? "true" : "false") +
                 ", \"kv_bytes\": " + std::to_string(m.kv_bytes) + ", \"compute_bytes\": " + std::to_string(m.compute_bytes) +
                 ", \"points\": [" + p + "]}";
    }

    // draft vocabulary: how much of real text the first K token ids cover in this model's tokenizer, and what one
    // pass of the output head costs; the planner weighs a cheaper draft head against drafts it can no longer make
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::string text = k_sample_text;
    if (const char * tp = getenv("CASCADE_PROBE_TEXT")) {
        FILE * f = fopen(tp, "rb");
        if (!f) {
            LOG_ERR("cascade-probe: cannot read %s\n", tp);
            return 1;
        }
        text.clear();
        char buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
            text.append(buf, n);
        }
        fclose(f);
    }
    const auto sample = common_tokenize(vocab, text, false, false);
    std::string cover;
    for (int k : { 8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608 }) {
        if (k >= n_vocab || sample.empty()) {
            continue;
        }
        const size_t in = std::count_if(sample.begin(), sample.end(), [k](llama_token t) { return t < k; });
        cover += (cover.empty() ? "" : ", ") + std::string("{\"k\": ") + std::to_string(k) + ", \"frac\": " +
                 std::to_string((double) in / sample.size()) + "}";
    }
    double head_ms = -1.0;
    {
        llama_context_params c = cp;
        c.n_ctx            = 512;
        // the last layer as a stage, once with logits and once without: the difference is the output head
        c.cascade_il_begin = n_layer - 1;
        c.cascade_il_end   = -1;
        c.cascade_out_topk = 0;
        llama_context * ctx = probe_step("head") ? llama_init_from_model(model, c) : nullptr;
        if (ctx) {
            std::vector<double> with, without;
            int pos = 0;
            bool ok = true;
            for (int r = 0; r < 23 && ok; ++r) {
                for (bool logits : { true, false }) {
                    common_batch batch(ctx);
                    batch.add(tok, pos++, 0, logits);
                    if (n_layer > 1) {
                        llama_cascade_set_hc(ctx, hc.data(), 1);
                    }
                    const auto a = pclock::now();
                    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                        ok = false;
                        break;
                    }
                    llama_synchronize(ctx);
                    if (r >= 3) {
                        (logits ? with : without).push_back(std::chrono::duration<double, std::milli>(pclock::now() - a).count());
                    }
                }
            }
            if (ok && !with.empty() && !without.empty()) {
                head_ms = std::max(0.0, median(with) - median(without));
            }
            llama_free(ctx);
        }
        g_step[0] = 0;
        LOG_INF("cascade-probe: output head %.3f ms per token (%d tokens), %zu sample tokens\n", head_ms, n_vocab, sample.size());
    }

    std::string devs;
    for (int i = 0;; ++i) {
        char name[128], desc[256];
        size_t fr = 0, tot = 0;
        if (!llama_cascade_dev_info(model, i, name, sizeof(name), desc, sizeof(desc), &fr, &tot)) {
            break;
        }
        devs += (devs.empty() ? "" : ",\n") + std::string("    {\"dev\": ") + std::to_string(i) + ", \"name\": " + jstr(name) +
                ", \"desc\": " + jstr(desc) + ", \"free_with_model\": " + std::to_string(fr) + ", \"total\": " + std::to_string(tot) + "}";
    }
    std::string layers;
    for (int il = 0; il < n_layer; ++il) {
        const auto it = wbytes.find(il);
        layers += (layers.empty() ? "" : ",\n") + std::string("    {\"il\": ") + std::to_string(il) + ", \"dev\": " +
                  std::to_string(llama_cascade_layer_dev(model, il)) + ", \"kind\": " + std::to_string(llama_cascade_layer_kind(model, il)) +
                  ", \"weight_bytes\": " + std::to_string(it == wbytes.end() ? 0 : it->second) + "}";
    }
    size_t other = 0, head = 0;
    int n_mtp = 0;
    for (const auto & w : wbytes) {
        if (w.first == -1) {
            other += w.second; // embeddings: placed by -ot like any other run, usually on the host
        } else if (w.first == -2 || w.first >= n_layer) {
            head += w.second; // output head and MTP blocks: on the card that runs the last layers
            n_mtp += w.first >= n_layer;
        }
    }

    std::string jargs, jenv;
    for (const auto & a : run_args) {
        jargs += (jargs.empty() ? "" : ", ") + jstr(a);
    }
    for (const auto & kv : run_env) {
        const size_t eq = kv.find('=');
        jenv += (jenv.empty() ? "" : ", ") + jstr(kv.substr(0, eq)) + ": " + jstr(kv.substr(eq + 1));
    }
    std::string bin = argv[0];
#ifdef _WIN32
    {
        char exe[MAX_PATH];
        const DWORD n = GetModuleFileNameA(nullptr, exe, sizeof(exe));
        if (n > 0 && n < sizeof(exe)) {
            bin.assign(exe, n);
        }
    }
#else
    {
        char exe[4096];
        const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (n > 0) {
            bin.assign(exe, n);
        }
    }
#endif
#if defined(_WIN32)
    const char * os = "windows";
#elif defined(__APPLE__)
    const char * os = "macos";
#else
    const char * os = "linux";
#endif
    const std::string json = std::string("{\n  \"bin\": ") + jstr(bin) + ",\n  \"os\": " + jstr(os) + ",\n  \"args\": [" + jargs + "],\n  \"env\": {" + jenv + "},\n  \"arch\": " + jstr(arch) + ",\n  \"model\": " + jstr(params.model.path) +
        ",\n  \"n_layer\": " + std::to_string(n_layer) + ",\n  \"n_hc\": " + std::to_string(n_hc) + ",\n  \"n_ctx\": " + std::to_string(n_ctx) +
        ",\n  \"n_ubatch\": " + std::to_string(n_ubatch) + ",\n  \"cache_type_k\": " + jstr(ggml_type_name(params.cache_type_k)) +
        ",\n  \"cache_type_v\": " + jstr(ggml_type_name(params.cache_type_v)) + ",\n  \"other_weight_bytes\": " + std::to_string(other) +
        ",\n  \"head_weight_bytes\": " + std::to_string(head) + ",\n  \"n_mtp_layers\": " + std::to_string(n_mtp) +
        ",\n  \"vocab\": {\"n_vocab\": " + std::to_string(n_vocab) + ", \"head_ms\": " + std::to_string(head_ms) +
        ", \"sample_tokens\": " + std::to_string(sample.size()) + ", \"coverage\": [" + cover + "]}" +
        ",\n  \"splits\": [" + splits + "]" +
        ",\n  \"skipped\": [" + [&] { std::string o; for (const auto & k : g_skip) { o += (o.empty() ? "" : ", ") + jstr(k); } return o; }() + "]" +
        ",\n  \"split_ok\": [" + [&] { std::string o; for (int k : split_ok) { o += (o.empty() ? "" : ", ") + std::to_string(k); } return o; }() + "]" +
        ",\n  \"devices\": [\n" + devs + "\n  ],\n  \"layers\": [\n" + layers + "\n  ],\n  \"costs\": [\n" + costs + "\n  ]\n}\n";
    if (out_path) {
        FILE * f = fopen(out_path, "w");
        if (!f) {
            LOG_ERR("cascade-probe: cannot write %s\n", out_path);
            return 1;
        }
        fputs(json.c_str(), f);
        fclose(f);
        LOG_INF("cascade-probe: wrote %s\n", out_path);
    } else {
        fputs(json.c_str(), stdout);
    }
    return 0;
}
