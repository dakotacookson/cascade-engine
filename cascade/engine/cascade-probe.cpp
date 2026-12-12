// llama-cascade-server --cascade-probe: times one layer of each kind on each card of this machine and writes what
// the layout planner needs as JSON: per card free memory, per layer weight bytes, per (card, layer kind) the decode
// time of a 1 and a 3 token step at several cache fills, and the cache and compute bytes of one layer at n_ctx.
// Run it on every machine with the flags that machine will serve with (model, -ngl, devices, --ctx-size, cache types).

#include "cascade-args.h"
#include "cascade-load.h"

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
#include <list>
#include <map>
#include <regex>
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

// more of what models write: code, shell, JSON, a support chat, SQL, other languages (UTF-8 as escapes)
static const char * k_sample_more =
    "Here is the fix. The loop read one element past the end:\n"
    "\n"
    "```cpp\n"
    "#include <vector>\n"
    "#include <cstdio>\n"
    "\n"
    "int sum_positive(const std::vector<int> & v) {\n"
    "    int total = 0;\n"
    "    for (size_t i = 0; i < v.size(); ++i) {\n"
    "        if (v[i] > 0) {\n"
    "            total += v[i];\n"
    "        }\n"
    "    }\n"
    "    return total;\n"
    "}\n"
    "\n"
    "int main() {\n"
    "    std::vector<int> xs = {3, -1, 4, -1, 5, 9};\n"
    "    printf(\"%d\n"
    "\", sum_positive(xs));\n"
    "    return 0;\n"
    "}\n"
    "```\n"
    "\n"
    "And the build script:\n"
    "\n"
    "```bash\n"
    "#!/bin/bash\n"
    "set -euo pipefail\n"
    "cmake -B build -DCMAKE_BUILD_TYPE=Release\n"
    "cmake --build build -j \"$(nproc)\"\n"
    "./build/bin/app --config config.json --verbose 2>&1 | tee run.log\n"
    "```\n"
    "\n"
    "The config it reads:\n"
    "\n"
    "```json\n"
    "{\"server\": {\"host\": \"0.0.0.0\", \"port\": 8080, \"workers\": 4},\n"
    " \"cache\": {\"enabled\": true, \"max_entries\": 10000, \"ttl_seconds\": 3600},\n"
    " \"models\": [{\"name\": \"small\", \"path\": \"/data/models/small.gguf\", \"ctx\": 32768}]}\n"
    "```\n"
    "\n"
    "User: my order #48213 never arrived and the tracking page says \"label created\" since Tuesday.\n"
    "Assistant: I'm sorry about that. I checked order #48213: the carrier never scanned it. I've sent a replacement with\n"
    "express shipping at no cost, and you'll get the new tracking number by email within the hour.\n"
    "User: thanks! can you also change the address to 221B Baker Street, London NW1 6XE?\n"
    "Assistant: Done. The replacement goes to 221B Baker Street, London NW1 6XE.\n"
    "\n"
    "SELECT u.id, u.email, COUNT(o.id) AS orders FROM users u LEFT JOIN orders o ON o.user_id = u.id\n"
    "WHERE u.created_at >= '2024-01-01' GROUP BY u.id, u.email HAVING COUNT(o.id) > 3 ORDER BY orders DESC LIMIT 20;\n"
    "\n"
    "Bonjour, je voudrais r\xc3\xa9server une table pour quatre personnes demain soir \xc3\xa0 vingt heures.\n"
    "Hola, \xc2\xbfpodr\xc3\xad" "as explicarme c\xc3\xb3mo funciona la memoria cach\xc3\xa9 de este servidor?\n"
    "Guten Tag! Die Lieferung kommt voraussichtlich am Donnerstag zwischen 10 und 14 Uhr.\n"
    "\xe4\xbb\x8a\xe5\xa4\xa9\xe7\x9a\x84\xe4\xbc\x9a\xe8\xae\xae\xe6\x94\xb9\xe5\x88\xb0\xe4\xb8\x8b\xe5\x8d\x88\xe4\xb8\x89\xe7\x82\xb9\xef\xbc\x8c\xe8\xaf\xb7\xe5\xa4\xa7\xe5\xae\xb6\xe5\x87\x86\xe6\x97\xb6\xe5\x8f\x82\xe5\x8a\xa0\xe3\x80\x82\n"
    "\xe6\x98\x8e\xe6\x97\xa5\xe3\x81\xae\xe5\xa4\xa9\xe6\xb0\x97\xe3\x81\xaf\xe6\x99\xb4\xe3\x82\x8c\xe3\x81\xae\xe4\xba\x88\xe5\xa0\xb1\xe3\x81\xa7\xe3\x81\x99\xe3\x80\x82\n"
    "\xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82! \xd0\x9a\xd0\xb0\xd0\xba \xd0\xb4\xd0\xb5\xd0\xbb\xd0\xb0? \xd0\x92\xd1\x81\xd1\x82\xd1\x80\xd0\xb5\xd1\x82\xd0\xb8\xd0\xbc\xd1\x81\xd1\x8f \xd0\xb7\xd0\xb0\xd0\xb2\xd1\x82\xd1\x80\xd0\xb0 \xd0\xb2 \xd1\x86\xd0\xb5\xd0\xbd\xd1\x82\xd1\x80\xd0\xb5.\n"
    "\n"
    "The integral of x^2 from 0 to 3 is 9. With n = 1000 samples the mean was 0.4987 (std 0.0158), p < 0.01.\n";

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

// name and bytes of every tensor of the model, its split files included; *ple gets the layers that read the per-layer
// token table, when the file names them
static std::vector<std::pair<std::string, size_t>> model_tensor_sizes(const std::string & path, std::vector<int> * ple = nullptr) {
    std::vector<std::pair<std::string, size_t>> out;
    std::vector<std::string> files = { path };
    for (size_t i = 0; i < files.size(); ++i) {
        gguf_context * g = gguf_init_from_file(files[i].c_str(), { /*no_alloc*/ true, /*ctx*/ nullptr });
        if (!g) {
            break;
        }
        if (i == 0) {
            const int64_t k = gguf_find_key(g, "split.count");
            const int n = k >= 0 ? (int) gguf_get_val_u16(g, k) : 1;
            char prefix[4096];
            if (n > 1 && llama_split_prefix(prefix, sizeof(prefix), path.c_str(), 0, n) > 0) {
                for (int sp = 1; sp < n; ++sp) {
                    char sp_path[4096];
                    llama_split_path(sp_path, sizeof(sp_path), prefix, sp, n);
                    files.push_back(sp_path);
                }
            }
            const int64_t ka = gguf_find_key(g, "general.architecture");
            const int64_t kp = ka >= 0 ? gguf_find_key(g, (std::string(gguf_get_val_str(g, ka)) + ".ple.layers").c_str()) : -1;
            if (ple && kp >= 0 && gguf_get_kv_type(g, kp) == GGUF_TYPE_ARRAY) {
                const auto t = gguf_get_arr_type(g, kp);
                for (size_t j = 0; j < gguf_get_arr_n(g, kp); ++j) {
                    if (t == GGUF_TYPE_UINT32 || t == GGUF_TYPE_INT32) {
                        ple->push_back(((const int32_t *) gguf_get_arr_data(g, kp))[j]);
                    }
                }
            }
        }
        for (int64_t t = 0; t < gguf_get_n_tensors(g); ++t) {
            out.emplace_back(gguf_get_tensor_name(g, t), gguf_get_tensor_size(g, t));
        }
        gguf_free(g);
    }
    return out;
}

// weight bytes of every blk.N tensor, plus everything else under -1 (output head under -2)
static std::map<int, size_t> layer_weight_bytes(const std::vector<std::pair<std::string, size_t>> & ts) {
    std::map<int, size_t> out;
    for (const auto & t : ts) {
        int il = -1;
        if (sscanf(t.first.c_str(), "blk.%d.", &il) != 1) {
            il = strncmp(t.first.c_str(), "output", 6) == 0 ? -2 : -1; // -2: output norm and head, -1: embeddings and the rest
        }
        out[il] += t.second;
    }
    return out;
}

// bytes of each layer's expert tensors: what a MoE layer can keep in RAM while the rest of it stays on a card
static std::map<int, size_t> layer_expert_bytes(const std::vector<std::pair<std::string, size_t>> & ts) {
    static const std::regex re(LLM_FFN_EXPS_REGEX);
    std::map<int, size_t> out;
    for (const auto & t : ts) {
        int il = -1;
        if (sscanf(t.first.c_str(), "blk.%d.", &il) == 1 && std::regex_search(t.first, re)) {
            out[il] += t.second;
        }
    }
    return out;
}

struct probe_point {
    int    pos;
    double ms1, ms3;
    double ms_pp = 0; // a prompt chunk of pp_n tokens at this fill (attention over the whole cache before it)
    int    pp_n  = 0;
    double ms_pp_gemm = -1; // the same chunk with GEMM attention (pre-Volta cards only; -1 not measured)
};

// compute capability of model device `dev` when it is a CUDA card (600 = P100), else -1
static int probe_cuda_cc(const llama_model * model, int dev) {
    char name[128] = {0}, desc[256] = {0};
    size_t fr = 0, tot = 0;
    int idx = -1;
    if (!llama_cascade_dev_info(model, dev, name, sizeof(name), desc, sizeof(desc), &fr, &tot) || sscanf(name, "CUDA%d", &idx) != 1) {
        return -1;
    }
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    auto fn = reg ? (int (*)(int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_get_device_cc") : nullptr;
    return fn ? fn(idx) : -1;
}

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
        // no window for the child: with no console of our own, Windows would open one for it (a stray Ctrl+C there
        // stops the probe, and its output would not reach our handles)
        const DWORD flags = CREATE_SUSPENDED | (GetConsoleWindow() == nullptr ? CREATE_NO_WINDOW : 0);
        if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, flags, nullptr, nullptr, &si, &pi)) {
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
    cascade_network_load(params);
    const char * out_path = getenv("CASCADE_PROBE_OUT");
    cascade_setenv("CASCADE_INPUT_NET", "1"); // the probe runs stages any model may leave inputs unused in
    llama_backend_init();
    llama_numa_init(params.numa);
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
    // the server loads the MTP head whenever the model has one: so does the probe, for the memory it reads and to
    // measure the draft head
    params.load_mtp = getenv("CASCADE_LOAD_MTP") == nullptr || atoi(getenv("CASCADE_LOAD_MTP")) != 0;

    // what each card already holds before the model loads (a desktop, other programs): the planner keeps more free
    // on such a card, since that use grows and shrinks while a server runs
    std::map<std::string, size_t> idle_used;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(d, &f, &t);
            idle_used[ggml_backend_dev_name(d)] = t > f ? t - f : 0;
        }
    }
    // What the probe loads. The planner, not the probe, decides where each layer runs: it reads every machine's report
    // and pools their cards and RAM. So the probe loads only what it times: as many of the last layers as fit the
    // cards, with one layer of each MoE kind keeping its experts in RAM (how the planner fits a MoE model on short
    // cards), and right below them the fewest layers that hold every kind, in RAM, for the CPU's timings. Layers below
    // those are left unread, and so are the embedding tables when layer 0 is not loaded.
    const size_t ram_free = cascade_ram_available(); // before the probe takes any
    std::vector<int> ple_layers;
    const auto tsizes = model_tensor_sizes(params.model.path, &ple_layers);
    std::vector<int> kind_of; // from a load that reads no weights
    {
        llama_model_params mp = common_model_params_to_llama(params);
        mp.no_alloc  = true;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        llama_model * m = common_model_load(params.model.get_paths(), mp);
        if (!m) {
            LOG_ERR("cascade-probe: cannot read the model\n");
            return 1;
        }
        for (int il = 0; il < llama_model_n_layer(m); ++il) {
            kind_of.push_back(llama_cascade_layer_kind(m, il));
        }
        llama_model_free(m);
    }
    const int nl = (int) kind_of.size();
    const std::set<int> all_kinds(kind_of.begin(), kind_of.end());
    std::vector<llama_model_tensor_buft_override> user_ot;
    for (const auto & o : params.tensor_buft_overrides) {
        if (o.pattern) {
            user_ot.push_back(o);
        }
    }
    static std::list<std::string> ot_pats; // override patterns live as long as the model
    struct placement {
        int g0 = 0; // first layer on the cards
        int b0 = 0; // first layer loaded: b0..g0-1 in RAM
        std::vector<int> hyb; // layers with their experts in RAM
    };
    int c0 = 0; // the fewest first layers that hold every kind: the RAM layers when everything else fits the cards
    for (std::set<int> seen; c0 < nl && seen.size() < all_kinds.size(); ++c0) {
        seen.insert(kind_of[c0]);
    }
    if (c0 >= nl) {
        c0 = 0; // every kind only once: no layer to spare for the CPU
    }
    auto place = [&](int G) {
        placement pl;
        pl.g0 = nl - G;
        std::set<int> seen;
        for (pl.b0 = pl.g0; pl.b0 > 0 && seen.size() < all_kinds.size(); --pl.b0) {
            seen.insert(kind_of[pl.b0 - 1]);
        }
        if (pl.g0 <= c0) {
            pl.b0 = 0; // the rest fits the cards: load the whole model, the first layers in RAM
        }
        std::set<int> done;
        // not the last layer: it hands nothing on to a next stage, so it times faster than the layers it stands for
        for (int il = nl - 2; il >= pl.g0; --il) {
            if ((kind_of[il] & 2) && done.insert(kind_of[il]).second) {
                pl.hyb.push_back(il);
            }
        }
        return pl;
    };
    auto apply = [&](common_params & p, const placement & pl) {
        p.tensor_buft_overrides.clear();
        for (int il : pl.hyb) {
            ot_pats.push_back("^blk\\." + std::to_string(il) + LLM_FFN_EXPS_REGEX);
            p.tensor_buft_overrides.push_back({ ot_pats.back().c_str(), ggml_backend_cpu_buffer_type() });
        }
        p.tensor_buft_overrides.insert(p.tensor_buft_overrides.end(), user_ot.begin(), user_ot.end());
        while (p.tensor_buft_overrides.size() < llama_max_tensor_buft_overrides()) {
            p.tensor_buft_overrides.push_back({ nullptr, nullptr });
        }
        p.fit_params   = false;
        p.n_gpu_layers = nl - pl.g0 + 1; // the layers from g0 and the output head
        if (pl.b0 > 0) {
            std::string re = "^blk\\.(";
            for (int il = 0; il < pl.b0; ++il) {
                re += (il ? "|" : "") + std::to_string(il);
            }
            cascade_setenv("CASCADE_SKIP_TENSORS", (re + ")\\.|^[a-z_]*embd").c_str());
        } else {
            cascade_unsetenv("CASCADE_SKIP_TENSORS");
        }
    };
    // the most layers on the cards, without reading any weights: a failed real load of a big model on a network share
    // reads all of it before it fails. Each card keeps room for the one-layer contexts the timings make.
    auto fits = [&](int G) {
        common_params p = params;
        apply(p, place(G));
        llama_model_params   mp = common_model_params_to_llama(p);
        llama_context_params xp = common_context_params_to_llama(p);
        xp.n_ctx     = 512;
        xp.n_seq_max = 1;
        xp.n_rs_seq  = 2;
        std::vector<ggml_backend_dev_t> devs;
        uint32_t a = 0, b = 0, c = 0, d = 0;
        try {
            auto dm = common_get_device_memory_data(p.model.get_paths(), &mp, &xp, devs, a, b, c, d, GGML_LOG_LEVEL_ERROR);
            for (size_t i = 0; i + 1 < dm.size(); ++i) {
                if (dm[i].model + dm[i].context + dm[i].compute + ((size_t) 3 << 29) > (size_t) dm[i].free) {
                    return 0;
                }
            }
            return 1;
        } catch (...) {
            return -1;
        }
    };
    int G = nl - c0;
    if (fits(G) == 0) {
        int lo = 0, hi = G;
        while (hi - lo > 1) {
            const int mid = (lo + hi)/2;
            const int r = fits(mid);
            if (r < 0) {
                break;
            }
            (r ? lo : hi) = mid;
        }
        G = std::max(lo, 1);
    }
    auto runs = [&](llama_model * m, int b0) {
        llama_context_params c = common_context_params_to_llama(params);
        c.n_ctx = 512;
        c.n_seq_max = 1;
        c.n_rs_seq = 2;
        c.cascade_il_begin = b0;
        c.cascade_out_topk = 0;
        llama_context * x = llama_init_from_model(m, c);
        if (!x) {
            return false;
        }
        const llama_vocab * v = llama_model_get_vocab(m);
        const llama_token t = llama_vocab_bos(v) >= 0 ? llama_vocab_bos(v) : 0;
        common_batch b1(x);
        b1.add(t, 0, 0, true);
        std::vector<float> h(llama_cascade_n_hc(m), 0.01f);
        if (b0 > 0) {
            llama_cascade_set_hc(x, h.data(), 1);
        }
        const bool ok = llama_process(x, LLAMA_PROCESS_TYPE_DECODE, b1.get()) == 0;
        llama_free(x);
        return ok;
    };
    common_init_result_ptr ir;
    llama_model * model = nullptr;
    placement pl;
    for (;;) {
        pl = place(G);
        apply(params, pl);
        cascade_network_load(params); // the weights kept in RAM decide between reading and mapping
        LOG_INF("cascade-probe: loading layers %d-%d on the cards (%zu of them with their experts in RAM), %d-%d in RAM%s\n",
                pl.g0, nl - 1, pl.hyb.size(), pl.b0, pl.g0 - 1, pl.b0 > 0 ? ", the layers before them left unread" : "");
        ir = common_init_from_params(params, /*model_only*/ true);
        model = ir ? ir->model() : nullptr;
        if (model && runs(model, pl.b0)) {
            break;
        }
        ir.reset();
        model = nullptr;
        if (G <= 1) {
            LOG_ERR("cascade-probe: the model does not run on this machine\n");
            return 1;
        }
        G = std::max(1, G - std::max(1, nl/8));
        LOG_WRN("cascade-probe: that did not run: trying again with %d layers on the cards\n", G);
    }
    const std::set<int> hyb_set(pl.hyb.begin(), pl.hyb.end());
    const int b0 = pl.b0;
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

    const auto wbytes = layer_weight_bytes(tsizes);
    const auto ebytes = layer_expert_bytes(tsizes);

    // which layer boundaries can be machine boundaries: run a short prompt through the whole model and through the
    // model split at each boundary; where the two agree, a stage can end there. Models without stage code of their
    // own are cut from their whole graph, and a model whose layers need more than the stream between them refuses.
    // When only the last layers are loaded, the loaded part stands in for the whole model, from a made-up hidden state,
    // and a boundary below it counts as one checked there between the same layer kinds.
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> hc((size_t) n_hc * std::max(n_ubatch, 32));
    for (auto & v : hc) {
        v = nd(rng);
    }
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
            // twice in one context, like a server that keeps its context: the second pass runs on reused buffers
            // and a reused graph, and its result is the one compared
            bool ok = true;
            for (int pass = 0; pass < 2 && ok; ++pass) {
                llama_memory_clear(llama_get_memory(ctx), true);
                if (h_in) {
                    llama_cascade_set_hc(ctx, h_in, n);
                }
                ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            }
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
        // every graph input starts as junk in these runs: a stage that reads an input nobody fills fails here, not
        // on a live server (contexts read the setting when they are made)
        cascade_setenv("CASCADE_INPUT_POISON", "1");
        std::vector<float> full;
        const float * h0 = b0 > 0 ? hc.data() : nullptr;
        if (!probe_step("whole") || !run(b0, -1, h0, nullptr, &full)) {
            LOG_ERR("cascade-probe: the model does not run whole with these settings\n");
            return 1;
        }
        double scale = 0.0;
        for (float x : full) {
            scale = std::max(scale, (double) std::fabs(x));
        }
        auto close = [&](const std::vector<float> & l, double & diff) {
            diff = 0.0;
            for (int i = 0; i < pn_vocab; ++i) {
                const double d = std::fabs(full[i] - l[i]);
                diff = std::isfinite(d) ? std::max(diff, d) : INFINITY; // NaN: a junk input reached the output
            }
            return argmax(full) == argmax(l) && diff <= 0.01*scale;
        };
        std::map<int, bool> checked;
        for (int k = b0 + 1; k < n_layer; ++k) {
            // a stage from layer k to the end, and a one-layer middle stage at k (both ends inside the model)
            std::vector<float> h, l, h2, l2;
            const bool ran = probe_step("split " + std::to_string(k)) && run(b0, k, h0, &h, nullptr) && run(k, -1, h.data(), nullptr, &l);
            double diff = -1.0;
            bool ok = ran && close(l, diff);
            if (ok && k + 1 < n_layer) {
                double diff2 = -1.0;
                const bool ran2 = probe_step("middle " + std::to_string(k)) && run(k, k + 1, h.data(), &h2, nullptr) &&
                                  run(k + 1, -1, h2.data(), nullptr, &l2);
                ok = ran2 && close(l2, diff2);
                if (!ok) {
                    LOG_WRN("cascade-probe: a middle stage starting at layer %d %s\n", k, ran2 ? "gives other outputs" : "does not run");
                }
                diff = std::max(diff, diff2);
            }
            checked[k] = ok;
            splits += (splits.empty() ? "" : ", ") + std::string("{\"at\": ") + std::to_string(k) + ", \"ok\": " +
                      (ok ? "true" : "false") + ", \"max_diff\": " + std::to_string(diff) + "}";
            LOG_INF("cascade-probe: split before layer %d: %s (largest logit difference %.4f of %.2f)\n", k,
                    ok ? "ok" : (ran ? "outputs differ" : "cannot split here"), diff, scale);
        }
        // below the loaded layers: as a checked boundary between the same kinds (the layer before, the one at it and
        // the one after, for the middle stage)
        auto kind_at = [&](int il) { return il >= 0 && il < n_layer ? kind_of[il] : -1; };
        for (int k = 1; k <= b0 && k < n_layer; ++k) {
            bool ok = false, found = false;
            for (const auto & c : checked) {
                if (kind_at(c.first - 1) == kind_at(k - 1) && kind_at(c.first) == kind_at(k) && kind_at(c.first + 1) == kind_at(k + 1)) {
                    found = true;
                    ok = c.second;
                    break;
                }
            }
            checked[k] = ok;
            splits += (splits.empty() ? "" : ", ") + std::string("{\"at\": ") + std::to_string(k) + ", \"ok\": " +
                      (ok ? "true" : "false") + ", \"inferred\": true}";
            if (!found) {
                LOG_WRN("cascade-probe: split before layer %d: no loaded boundary between the same layer kinds, so not used\n", k);
            }
        }
        for (const auto & c : checked) {
            if (c.second) {
                split_ok.push_back(c.first);
            }
        }
        LOG_INF("cascade-probe: %zu of %d layer boundaries can be machine boundaries\n", split_ok.size(), n_layer - 1);
        g_step[0] = 0;
        cascade_unsetenv("CASCADE_INPUT_POISON");
    }

    // one probe per (card, layer kind): the layers of that kind on that card, past layer 0 first; when one cannot run
    // alone the next is tried, and a kind none of whose layers runs alone is estimated from the others below. The CPU
    // is card -1; a layer with its experts in RAM is its own entry (kind + HYB).
    const int HYB = 0x100;
    std::map<std::pair<int, int>, std::vector<int>> pick;
    for (int il = 1; il <= n_layer; ++il) {
        const int l = il % n_layer;
        if (l < b0) {
            continue; // not loaded
        }
        auto & v = pick[{ llama_cascade_layer_dev(model, l), llama_cascade_layer_kind(model, l) | (hyb_set.count(l) ? HYB : 0) }];
        if (v.size() < 3) {
            v.push_back(l);
        }
    }
    struct unmeasured { int dev, kind; };
    std::vector<unmeasured> missing;
    struct measured { int dev, kind, layer; size_t kv_bytes, compute_bytes; std::vector<int> pos; std::vector<double> ms1, ms3; bool mem_est = false; std::vector<double> ms_pp; std::vector<int> pp_n; std::vector<double> ms_pp_gemm; bool hybrid = false; };
    std::vector<measured> got;

    std::vector<int> fills;
    for (int p : { 1024, 8192, 32768, 131072, 262144, 524288, 1048576 }) {
        if (p + 256 < n_ctx) {
            fills.push_back(p);
        }
    }
    fills.push_back(std::max(256, n_ctx - 256));

    const llama_token tok = 100;

    for (const auto & kv : pick) {
      const int dev = kv.first.first, kind = kv.first.second & ~HYB;
      const bool hybrid = kv.first.second & HYB;
      bool done = false;
      for (const int il : kv.second) {
        if (done || !probe_step("time " + std::to_string(il))) {
            continue;
        }
        llama_context_params c = cp;
        c.cascade_il_begin = il;
        c.cascade_il_end   = il + 1;
        c.cascade_out_topk = 0;
        // a pre-Volta card is timed with and without GEMM attention; the context is sized for the standard kernels,
        // which need the larger scratch
        const int cc = probe_cuda_cc(model, dev);
        bool ab_gemm = cc > 0 && cc < 700 && !(kind & 1);
        int  gemm_missed = 0; // fills in a row where this layer's attention did not take the GEMM path
        cascade_setenv("GGML_CUDA_FA_GEMM_DEVICES", "none");
        llama_context * ctx = llama_init_from_model(model, c);
        if (!ctx) {
            LOG_WRN("cascade-probe: layer %d cannot run alone\n", il);
            continue;
        }
        size_t kv_bytes = 0, compute_bytes = 0;
        for (const auto & r : common_memory_breakdown_rows(ctx)) {
            if (r.kind == (dev < 0 ? common_memory_breakdown_row::HOST : common_memory_breakdown_row::DEVICE)) {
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
        // recurrent layers cost the same at any fill: one point is enough. The CPU is timed up to 32K tokens of cache
        // (its attention is slow to fill further); the planner extends the line past it
        std::vector<int> at = (kind & 1) ? std::vector<int>{ fills.front() } : fills;
        if (dev < 0) {
            at.erase(std::remove_if(at.begin() + 1, at.end(), [](int p) { return p > 32768; }), at.end());
        }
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
            // prompt reading: one chunk of a full ubatch at this fill, timed twice (the first warms its graph). Its
            // attention looks back over the whole cache, which is what makes long prompts slow on some cards.
            if (ok && pos + (ab_gemm ? 4 : 2)*n_ubatch < n_ctx) {
                auto time_chunk = [&]() {
                    std::vector<double> tp;
                    for (int r = 0; r < 2 && ok; ++r) {
                        const auto a = pclock::now();
                        ok = step(n_ubatch);
                        tp.push_back(std::chrono::duration<double, std::milli>(pclock::now() - a).count());
                    }
                    return ok ? tp.back() : -1.0;
                };
                const double t_std = time_chunk();
                if (ok) {
                    pts.back().ms_pp = t_std;
                    pts.back().pp_n  = n_ubatch;
                }
                if (ok && ab_gemm) {
                    char name[128] = {0}, desc[256] = {0};
                    size_t fr = 0, tot = 0;
                    int idx = -1;
                    llama_cascade_dev_info(model, dev, name, sizeof(name), desc, sizeof(desc), &fr, &tot);
                    sscanf(name, "CUDA%d", &idx);
                    cascade_setenv("GGML_CUDA_FA_GEMM_DEVICES", std::to_string(idx).c_str());
                    // one chunk first: if the attention did not take the GEMM path (too little cache yet, or an op it
                    // declines, like sparse attention) there is nothing to compare; two such fills in a row and the
                    // layer is not tried again
                    static auto gemm_calls = [] {
                        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
                        return reg ? (int64_t (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fa_gemm_calls") : nullptr;
                    }();
                    const int64_t n0 = gemm_calls ? gemm_calls() : -1;
                    ok = step(n_ubatch);
                    if (ok && (!gemm_calls || gemm_calls() > n0)) {
                        const auto a = pclock::now();
                        ok = step(n_ubatch);
                        if (ok) {
                            pts.back().ms_pp_gemm = std::chrono::duration<double, std::milli>(pclock::now() - a).count();
                        }
                        gemm_missed = 0;
                    } else if (ok && ++gemm_missed >= 2) {
                        ab_gemm = false;
                    }
                    cascade_setenv("GGML_CUDA_FA_GEMM_DEVICES", "none");
                }
            }
            LOG_INF("cascade-probe: %s %d, layer %d (kind %d%s), fill %d: %.3f ms (1 token), %.3f ms (3 tokens), %.2f ms (%d-token prompt chunk)%s\n",
                    dev < 0 ? "CPU" : "card", dev, il, kind, hybrid ? ", experts in RAM" : "", target, pts.back().ms1, pts.back().ms3, pts.back().ms_pp, pts.back().pp_n,
                    pts.back().ms_pp_gemm >= 0 ? (", " + std::to_string(pts.back().ms_pp_gemm).substr(0, 7) + " ms with GEMM attention").c_str() : "");
        }
        llama_free(ctx);
        if (!ok) {
            LOG_WRN("cascade-probe: layer %d failed at position %d\n", il, pos);
            continue;
        }
        LOG_INF("cascade-probe: card %d, layer %d done in %.1f s, cache %.1f MiB, compute %.1f MiB\n", dev, il,
                std::chrono::duration<double>(pclock::now() - t0).count(), kv_bytes / 1048576.0, compute_bytes / 1048576.0);

        measured m = { dev, kind, il, kv_bytes, compute_bytes, {}, {}, {} };
        m.hybrid = hybrid;
        for (const auto & q : pts) {
            m.pos.push_back(q.pos);
            m.ms1.push_back(q.ms1);
            m.ms3.push_back(q.ms3);
            m.ms_pp.push_back(q.ms_pp);
            m.pp_n.push_back(q.pp_n);
            m.ms_pp_gemm.push_back(q.ms_pp_gemm);
        }
        got.push_back(m);
        done = true;
      }
      if (!done && !hybrid) {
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
            if (got[i].hybrid || (got[i].dev < 0) != (u.dev < 0)) {
                continue; // a card's estimate from a card, the CPU's from the CPU
            }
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
        for (auto & v : m.ms_pp) { v *= r; }
        for (auto & v : m.ms_pp_gemm) { if (v >= 0) v *= r; }
        // memory belongs to the kind, not to the layer the time came from: take it from this kind on another card
        m.mem_est = true;
        for (size_t i = 0; i < n_measured; ++i) {
            if (got[i].kind == u.kind && !got[i].hybrid) {
                m.kv_bytes      = got[i].kv_bytes;
                m.compute_bytes = got[i].compute_bytes;
                m.mem_est       = false;
                break;
            }
        }
        got.push_back(m);
        LOG_WRN("cascade-probe: card %d, layer kind %d: no layer ran alone, estimated from layer %d (weights x%.2f)\n",
                u.dev, u.kind, ref->layer, r);
    }
    if (got.empty()) {
        LOG_WRN("cascade-probe: no layer could be timed alone: the planner will keep this model whole on one machine\n");
    }

    // fixed cost of one stage step on each card (inputs, graph, launches, sync): a layer timed alone carries all of
    // it. The slope over a run of layers of one kind is the cost per layer; the rest is paid once per stage.
    std::string overhead;
    {
        auto time_range = [&](int b, int e, double & o1, double & o3) -> bool {
            llama_context_params c = cp;
            c.cascade_il_begin = b;
            c.cascade_il_end   = e;
            c.cascade_out_topk = 0;
            llama_context * ctx = llama_init_from_model(model, c);
            if (!ctx) {
                return false;
            }
            int pos = 0;
            auto step = [&](int n) -> bool {
                common_batch batch(ctx);
                for (int i = 0; i < n; ++i) {
                    batch.add(tok, pos + i, 0, false);
                }
                if (b > 0) {
                    llama_cascade_set_hc(ctx, hc.data(), n);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    return false;
                }
                llama_synchronize(ctx);
                pos += n;
                return true;
            };
            bool ok = true;
            while (ok && pos < fills.front()) {
                ok = step(std::min(n_ubatch, fills.front() - pos));
            }
            std::vector<double> t1, t3;
            for (int r = 0; r < 23 && ok; ++r) {
                for (int n : { 3, 1 }) {
                    const auto a = pclock::now();
                    ok = ok && step(n);
                    if (r >= 3) {
                        (n == 3 ? t3 : t1).push_back(std::chrono::duration<double, std::milli>(pclock::now() - a).count());
                    }
                }
            }
            llama_free(ctx);
            if (ok) {
                o1 = median(t1);
                o3 = median(t3);
            }
            return ok;
        };
        std::set<int> devs;
        for (const auto & m : got) {
            devs.insert(m.dev);
        }
        for (const int dev : devs) {
            // the longest run (up to 4) of one layer kind on this card, past layer 0
            int s = -1, k = 0;
            for (int il = std::max(1, b0); il < n_layer; ++il) {
                int n = 0;
                while (il + n < n_layer && n < 4 && llama_cascade_layer_dev(model, il + n) == dev && !hyb_set.count(il + n) &&
                       llama_cascade_layer_kind(model, il + n) == llama_cascade_layer_kind(model, il)) {
                    ++n;
                }
                if (n > k) {
                    s = il;
                    k = n;
                }
            }
            if (k < 2 || !probe_step("overhead " + std::to_string(dev))) {
                continue;
            }
            double a1 = 0, a3 = 0, b1 = 0, b3 = 0;
            if (!time_range(s, s + 1, a1, a3) || !time_range(s, s + k, b1, b3)) {
                LOG_WRN("cascade-probe: card %d: the stage cost could not be measured\n", dev);
                continue;
            }
            const double o1 = std::clamp(a1 - (b1 - a1)/(k - 1), 0.0, 0.9*a1);
            const double o3 = std::clamp(a3 - (b3 - a3)/(k - 1), 0.0, 0.9*a3);
            for (auto & m : got) {
                if (m.dev == dev) {
                    for (auto & v : m.ms1) { v = std::max(v - o1, 0.1*v); }
                    for (auto & v : m.ms3) { v = std::max(v - o3, 0.1*v); }
                }
            }
            LOG_INF("cascade-probe: card %d: %.3f ms per stage step (1 token), %.3f ms (3 tokens), from layers %d-%d\n",
                    dev, o1, o3, s, s + k - 1);
            overhead += (overhead.empty() ? "" : ",\n") + std::string("    {\"dev\": ") + std::to_string(dev) +
                        ", \"ms1\": " + std::to_string(o1) + ", \"ms3\": " + std::to_string(o3) + "}";
        }
        g_step[0] = 0;
    }
    std::string costs;
    for (const auto & m : got) {
        std::string p;
        for (size_t i = 0; i < m.pos.size(); ++i) {
            p += (p.empty() ? "" : ", ") + std::string("{\"pos\": ") + std::to_string(m.pos[i]) + ", \"ms1\": " + std::to_string(m.ms1[i]) +
                 ", \"ms3\": " + std::to_string(m.ms3[i]) +
                 (i < m.pp_n.size() && m.pp_n[i] > 0 ? ", \"ms_pp\": " + std::to_string(m.ms_pp[i]) + ", \"pp_n\": " + std::to_string(m.pp_n[i]) : std::string()) +
                 (i < m.ms_pp_gemm.size() && m.ms_pp_gemm[i] >= 0 ? ", \"ms_pp_gemm\": " + std::to_string(m.ms_pp_gemm[i]) : std::string()) + "}";
        }
        costs += (costs.empty() ? "" : ",\n") + std::string("    {\"dev\": ") + std::to_string(m.dev) + ", \"kind\": " + std::to_string(m.kind) +
                 ", \"layer\": " + std::to_string(m.layer < 0 ? -1 - m.layer : m.layer) + ", \"estimated\": " + (m.layer < 0 ? "true" : "false") +
                 ", \"kv_bytes\": " + std::to_string(m.kv_bytes) + ", \"compute_bytes\": " + std::to_string(m.compute_bytes) +
                 (m.mem_est ? ", \"memory_estimated\": true" : "") + (m.hybrid ? ", \"hybrid\": true" : "") +
                 ", \"points\": [" + p + "]}";
    }

    // draft vocabulary: how much of real text the first K token ids cover in this model's tokenizer, and what one
    // pass of the output head costs; the planner weighs a cheaper draft head against drafts it can no longer make
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::string text = std::string(k_sample_text) + k_sample_more;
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

    // draft vocabulary, measured: the sample text runs through the whole model and its MTP head once. At every
    // position the target's distribution and the draft's give the chance the first draft is kept (speculative
    // sampling: the sum of min(p, q); greedy: the argmaxes match), and the draft's restricted to the first K ids gives
    // it for every cutoff K from the same rows. The planner takes these instead of a coverage guess.
    std::string dacc;
    int n_dpos = 0;
    if (b0 == 0 && llama_model_n_layer_nextn(model) > 0 && sample.size() > 16 && probe_step("draft")) {
        const auto & sp = params.sampling;
        const float temp  = sp.temp;
        const int   top_k = sp.top_k > 0 ? sp.top_k : 64;
        const float top_p = sp.top_p;
        const float min_p = sp.min_p;
        std::vector<int> ks = { 0 };
        for (int k : { 196608, 131072, 98304, 65536, 49152, 32768, 16384, 8192 }) {
            if (k < n_vocab) {
                ks.push_back(k);
            }
        }
        // the top_k best ids of a row among the first lim, from a longer sorted list when it holds enough of them
        auto top_of = [&](const float * v, const std::vector<std::pair<float, int>> & wide, int lim) {
            std::vector<std::pair<float, int>> top;
            for (const auto & e : wide) {
                if (e.second < lim) {
                    top.push_back(e);
                    if ((int) top.size() == top_k) {
                        return top;
                    }
                }
            }
            top.clear();
            for (int i = 0; i < lim; ++i) {
                if ((int) top.size() == top_k && v[i] <= top.back().first) {
                    continue;
                }
                auto it = std::upper_bound(top.begin(), top.end(), std::make_pair(v[i], i),
                        [](const std::pair<float, int> & a, const std::pair<float, int> & b) { return a.first > b.first; });
                top.insert(it, { v[i], i });
                if ((int) top.size() > top_k) {
                    top.pop_back();
                }
            }
            return top;
        };
        auto wide_of = [&](const float * v) {
            const int w = std::min(n_vocab, 512);
            std::vector<std::pair<float, int>> top;
            top.reserve(w + 1);
            for (int i = 0; i < n_vocab; ++i) {
                if ((int) top.size() == w && v[i] <= top.back().first) {
                    continue;
                }
                auto it = std::upper_bound(top.begin(), top.end(), std::make_pair(v[i], i),
                        [](const std::pair<float, int> & a, const std::pair<float, int> & b) { return a.first > b.first; });
                top.insert(it, { v[i], i });
                if ((int) top.size() > w) {
                    top.pop_back();
                }
            }
            return top;
        };
        // (id, probability) after temperature, top-p and min-p: the cuts the server's sampler makes
        auto probs = [&](const std::vector<std::pair<float, int>> & top) {
            std::map<int, double> out;
            if (top.empty()) {
                return out;
            }
            const double t = temp > 0.0f ? temp : 1.0;
            std::vector<double> p(top.size());
            double sum = 0;
            for (size_t i = 0; i < top.size(); ++i) {
                p[i] = std::exp((double) (top[i].first - top[0].first)/t);
                sum += p[i];
            }
            size_t keep = top.size();
            double cum = 0;
            for (size_t i = 0; i < top.size(); ++i) {
                cum += p[i]/sum;
                if (cum >= top_p) {
                    keep = i + 1;
                    break;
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
            double tot = 0;
            for (size_t i = 0; i < keep; ++i) {
                tot += p[i];
            }
            for (size_t i = 0; i < keep; ++i) {
                out[top[i].second] = p[i]/tot;
            }
            return out;
        };

        const int chunk = 128;
        const int n_pos = (int) std::min<size_t>(sample.size(), 4096);
        const uint32_t dctx = (uint32_t) ((n_pos + 255)/256*256);
        llama_context_params tcp = cp;
        tcp.n_ctx            = dctx;
        tcp.n_batch          = std::max<uint32_t>(tcp.n_batch, chunk);
        tcp.n_ubatch         = std::max<uint32_t>(std::min<uint32_t>(tcp.n_ubatch, chunk), 1);
        tcp.cascade_il_begin = 0;
        tcp.cascade_il_end   = -1;
        tcp.cascade_out_topk = 0;
        cascade_unsetenv("CASCADE_DRAFT_VOCAB"); // the draft rows come out whole; the cutoffs are applied here
        llama_context * tc = llama_init_from_model(model, tcp);
        llama_context * mc = nullptr;
        if (tc) {
            llama_set_embeddings_nextn(tc, true, /*masked*/ false);
            llama_context_params mcp = tcp;
            mcp.ctx_type   = LLAMA_CONTEXT_TYPE_MTP;
            mcp.n_seq_max  = 1;
            mcp.kv_unified = false;
            mcp.n_rs_seq   = 0;
            mc = llama_init_from_model(model, mcp);
            if (mc) {
                llama_set_embeddings_nextn(mc, true, /*masked*/ true);
            }
        }
        std::vector<double> acc(ks.size(), 0.0), match(ks.size(), 0.0);
        bool ok = tc && mc;
        std::vector<float> h_prev(n_hc, 0.0f);
        for (int a = 0; ok && a < n_pos; a += chunk) {
            const int n = std::min(chunk, n_pos - a);
            common_batch tb(tc);
            for (int i = 0; i < n; ++i) {
                tb.add(sample[a + i], a + i, 0, true);
            }
            if (llama_process(tc, LLAMA_PROCESS_TYPE_DECODE, tb.get()) != 0) {
                ok = false;
                break;
            }
            const float * h = llama_get_embeddings_nextn(tc);
            if (!h) {
                ok = false;
                break;
            }
            // the target's distribution at each position: what the token after it is drawn from
            std::vector<std::map<int, double>> P(n);
            std::vector<int> best(n);
            for (int i = 0; i < n; ++i) {
                const float * row = llama_get_logits_ith(tc, i);
                const auto wide = wide_of(row);
                best[i] = wide[0].second;
                P[i] = probs(top_of(row, wide, n_vocab));
            }
            // the MTP head at position a + i: that token with the target's row of the position before it
            std::vector<std::vector<float>> hrows(n);
            common_batch mb(mc);
            for (int i = 0; i < n; ++i) {
                hrows[i] = i == 0 ? h_prev : std::vector<float>(h + (size_t) (i - 1)*n_hc, h + (size_t) i*n_hc);
                const int32_t idx = mb.add(sample[a + i], a + i, 0, true);
                mb.set_embd_state(idx, { hrows[i].data(), 1, (size_t) n_hc });
            }
            h_prev.assign(h + (size_t) (n - 1)*n_hc, h + (size_t) n*n_hc);
            if (llama_process(mc, LLAMA_PROCESS_TYPE_DECODE, mb.get()) != 0) {
                ok = false;
                break;
            }
            for (int i = 0; i < n; ++i) {
                if (a + i == 0) {
                    continue; // the first entry has no target row before it
                }
                const float * row = llama_get_logits_ith(mc, i);
                const auto wide = wide_of(row);
                for (size_t j = 0; j < ks.size(); ++j) {
                    const int lim = ks[j] > 0 ? ks[j] : n_vocab;
                    const auto top = top_of(row, wide, lim);
                    if (top.empty()) {
                        continue;
                    }
                    match[j] += top[0].second == best[i] ? 1.0 : 0.0;
                    if (temp > 0.0f) {
                        double s = 0;
                        for (const auto & e : probs(top)) {
                            const auto it = P[i].find(e.first);
                            s += it == P[i].end() ? 0.0 : std::min(e.second, it->second);
                        }
                        acc[j] += s;
                    }
                }
                n_dpos++;
            }
        }
        if (mc) {
            llama_free(mc);
        }
        if (tc) {
            llama_free(tc);
        }
        if (ok && n_dpos > 0) {
            for (size_t j = 0; j < ks.size(); ++j) {
                const double a = (temp > 0.0f ? acc[j] : match[j])/n_dpos;
                dacc += (dacc.empty() ? "" : ", ") + std::string("{\"k\": ") + std::to_string(ks[j]) + ", \"accept\": " +
                        std::to_string(a) + ", \"greedy\": " + std::to_string(match[j]/n_dpos) + "}";
                LOG_INF("cascade-probe: draft vocabulary %7s: first draft kept %.1f%% (greedy match %.1f%%)\n",
                        ks[j] ? std::to_string(ks[j]).c_str() : "full", 100.0*a, 100.0*match[j]/n_dpos);
            }
        } else {
            n_dpos = 0;
            LOG_WRN("cascade-probe: the draft head could not be measured: the planner falls back to token coverage\n");
        }
        g_step[0] = 0;
    }

    std::string devs;
    for (int i = 0;; ++i) {
        char name[128], desc[256];
        size_t fr = 0, tot = 0;
        if (!llama_cascade_dev_info(model, i, name, sizeof(name), desc, sizeof(desc), &fr, &tot)) {
            break;
        }
        devs += (devs.empty() ? "" : ",\n") + std::string("    {\"dev\": ") + std::to_string(i) + ", \"name\": " + jstr(name) +
                ", \"desc\": " + jstr(desc) + ", \"free_with_model\": " + std::to_string(fr) + ", \"total\": " + std::to_string(tot) +
                ", \"idle_used\": " + std::to_string(idle_used.count(name) ? idle_used[name] : 0) + "}";
    }
    std::string layers;
    for (int il = 0; il < n_layer; ++il) {
        const auto it = wbytes.find(il);
        const auto ie = ebytes.find(il);
        layers += (layers.empty() ? "" : ",\n") + std::string("    {\"il\": ") + std::to_string(il) + ", \"dev\": " +
                  std::to_string(il < b0 ? -1 : llama_cascade_layer_dev(model, il)) + ", \"kind\": " + std::to_string(llama_cascade_layer_kind(model, il)) +
                  ", \"weight_bytes\": " + std::to_string(it == wbytes.end() ? 0 : it->second) +
                  ", \"expert_bytes\": " + std::to_string(ie == ebytes.end() ? 0 : ie->second) +
                  (il < b0 ? ", \"loaded\": false" : "") + (hyb_set.count(il) ? ", \"hybrid\": true" : "") + "}";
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

    // tensors outside the layers and the output head (embedding tables and the like): where they are kept, and which
    // layers read them (none listed: unknown, every machine keeps them)
    std::string inputs;
    {
        std::vector<std::regex> cpu_re;
        for (const auto & o : user_ot) {
            if (o.buft && std::string(ggml_backend_buft_name(o.buft)) == "CPU") {
                cpu_re.emplace_back(o.pattern);
            }
        }
        for (const auto & t : tsizes) {
            if (t.first.rfind("blk.", 0) == 0 || t.first.rfind("output", 0) == 0) {
                continue;
            }
            bool host = t.first.rfind("token_embd.", 0) == 0;
            for (const auto & r : cpu_re) {
                host = host || std::regex_search(t.first, r);
            }
            std::string used;
            if (t.first.rfind("token_embd.", 0) == 0) {
                used = "0";
            } else if (t.first.rfind("per_layer_token_embd.", 0) == 0) {
                for (int il : ple_layers) {
                    used += (used.empty() ? "" : ", ") + std::to_string(il);
                }
            }
            inputs += (inputs.empty() ? "" : ",\n") + std::string("    {\"name\": ") + jstr(t.first) + ", \"bytes\": " +
                      std::to_string(t.second) + ", \"host\": " + (host ? "true" : "false") + ", \"used_by\": [" + used + "]}";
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
            // the binary was replaced (rebuilt) while this ran: the link names the old file with this suffix
            const std::string del = " (deleted)";
            if (bin.size() > del.size() && bin.compare(bin.size() - del.size(), del.size(), del) == 0) {
                bin.resize(bin.size() - del.size());
            }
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
        ",\n  \"refit_gpu_layers\": " + std::to_string(pl.g0 > 0 ? n_layer - pl.g0 : 0) +
        ",\n  \"loaded\": {\"first\": " + std::to_string(b0) + ", \"cards_from\": " + std::to_string(pl.g0) + "}" +
        ",\n  \"host\": {\"ram_free\": " + std::to_string(ram_free) + ", \"threads\": " + std::to_string(params.cpuparams.n_threads) + "}" +
        ",\n  \"inputs\": [\n" + inputs + "\n  ]" +
        ",\n  \"n_layer\": " + std::to_string(n_layer) + ",\n  \"n_hc\": " + std::to_string(n_hc) + ",\n  \"n_ctx\": " + std::to_string(n_ctx) +
        ",\n  \"n_ubatch\": " + std::to_string(n_ubatch) + ",\n  \"cache_type_k\": " + jstr(ggml_type_name(params.cache_type_k)) +
        ",\n  \"cache_type_v\": " + jstr(ggml_type_name(params.cache_type_v)) + ",\n  \"other_weight_bytes\": " + std::to_string(other) +
        ",\n  \"head_weight_bytes\": " + std::to_string(head) + ",\n  \"n_mtp_layers\": " + std::to_string(n_mtp) +
        ",\n  \"vocab\": {\"n_vocab\": " + std::to_string(n_vocab) + ", \"head_ms\": " + std::to_string(head_ms) +
        ", \"sample_tokens\": " + std::to_string(sample.size()) + ", \"coverage\": [" + cover + "]" +
        (n_dpos > 0 ? ", \"draft_positions\": " + std::to_string(n_dpos) + ", \"draft\": [" + dacc + "]" : std::string()) + "}" +
        ",\n  \"splits\": [" + splits + "]" +
        ",\n  \"skipped\": [" + [&] { std::string o; for (const auto & k : g_skip) { o += (o.empty() ? "" : ", ") + jstr(k); } return o; }() + "]" +
        ",\n  \"split_ok\": [" + [&] { std::string o; for (int k : split_ok) { o += (o.empty() ? "" : ", ") + std::to_string(k); } return o; }() + "]" +
        ",\n  \"devices\": [\n" + devs + "\n  ],\n  \"layers\": [\n" + layers + "\n  ],\n  \"costs\": [\n" + costs + "\n  ],\n  \"stage_overhead\": [\n" + overhead + "\n  ]\n}\n";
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
