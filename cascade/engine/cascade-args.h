#pragma once
// command-line flags for every cascade setting. Each flag sets the environment variable the code already reads, so
// the old variables keep working and a flag wins over one. Taken out of argv before common_params_parse.
// --cascade-gpu-layers CUDA0=18-22,CUDA1=23-26,... places each card's weights (-ot) and its KV / recurrent state
// (--tensor-split) from the same list, so the two can not disagree.

#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
static inline void cascade_setenv(const char * k, const char * v) { _putenv_s(k, v); }
static inline void cascade_unsetenv(const char * k) { _putenv_s(k, ""); }
#else
static inline void cascade_setenv(const char * k, const char * v) { setenv(k, v, 1); }
static inline void cascade_unsetenv(const char * k) { unsetenv(k); }
#endif

struct cascade_flag {
    const char * flag;
    const char * env;
    char kind;          // 'v' value, 'b' on/off written as 1/0, 'p' on/off as set/unset, 'n' on/off as unset/set
    const char * help;
};

static const cascade_flag cascade_flags[] = {
    // cascade layout and network
    { "--cascade-split",           "CASCADE_SPLIT",            'v', "B1,B2,...  stage boundaries in layers (stage i runs [B(i-1), B(i)))" },
    { "--cascade-remote",          "CASCADE_REMOTE",           'v', "I=HOST:PORT,...  stages run by llama-cascade-stage on other machines" },
    { "--cascade-remote-wait",     "CASCADE_REMOTE_WAIT",      'v', "SEC  how long to wait for remote stages to come up (default 900)" },
    { "--cascade-ts",              "CASCADE_TS",               'v', "A,B,C  tensor split when --tensor-split is not given (no default: without a layout flag llama.cpp splits)" },
    { "--cascade-gpu-layers",      nullptr,                    'v', "DEV=A-B,...  layers per card, a first CPU=A-B in RAM: writes the matching -ot, -ngl and --tensor-split (cascade-plan.py picks it from measured cards)" },
    { "--cascade-skip-tensors",    "CASCADE_SKIP_TENSORS",     'v', "REGEX  host tensors left unread (layers another machine runs)" },
    { "--cascade-net-f16",         "CASCADE_NET_F16",          'b', "on|off  send stream rows as f16: half the bytes, not bit-exact (default on)" },
    { "--cascade-spec-stream",     "CASCADE_SPEC_STREAM",      'v', "auto|on|off  pipelined drafts stream to a lone remote stage without waiting for each reply; auto: when its measured round trip is at least CASCADE_SPEC_STREAM_MS (0.25 ms); chains always stream (default auto)" },
    { "--cascade-mtp-cache",       "CASCADE_MTP_CACHE",        'v', "same|f16  cache type of the MTP draft layer: f16 takes less memory at long context than a quantized cache plus the f16 copy its batches need, but its drafts read more (default same; the planner picks f16 when a layout needs it)" },
    { "--cascade-chain",           "CASCADE_CHAIN",            'v', "auto|on|off  remote stages next to each other pass each step on to the next and the last replies (one trip per stage, not two); auto: only when measured faster (default auto)" },
    { "--cascade-net-window",      "CASCADE_NET_WINDOW",       'v', "N  network requests in flight per stage (default 2)" },
    { "--cascade-pipe-lead",       "CASCADE_PIPE_LEAD",        'v', "N  prompt chunks a stage may run ahead of the next (default 4)" },
    { "--cascade-pp",              "CASCADE_PP",               'b', "on|off  allow pipeline parallelism with tensor overrides" },
    { "--cascade-ple-host",        "CASCADE_PLE_HOST",         'b', "on|off  keep the per-layer token table in host memory (default on)" },
    // stage server
    { "--cascade-stage-layers",    "CASCADE_STAGE_LAYERS",     'v', "BEGIN,END  layers this stage runs (END -1 for the last)" },
    { "--cascade-stage-listen",    "CASCADE_STAGE_LISTEN",     'v', "HOST:PORT  stage listen address (default 0.0.0.0:47500)" },
    { "--cascade-stage-max-states","CASCADE_STAGE_MAX_STATES", 'v', "N  saved states a stage keeps (default 64)" },
    { "--cascade-stage-rs",        "CASCADE_STAGE_RS",         'v', "N  recurrent state slots per stage (default 2)" },
    { "--cascade-stage-keep",      "CASCADE_STAGE_KEEP",       'b', "on|off  keep serving after the engine disconnects, for the next engine (default off: the stage exits with its engine, so a failure anywhere ends every machine's process)" },
    { "--cascade-stage-firewall",  "CASCADE_STAGE_FIREWALL",   'b', "on|off  Windows: add a firewall rule for the stage port (default on)" },
    { "--cascade-stage-spin-us",   "CASCADE_STAGE_SPIN_US",    'v', "US  while decode steps keep coming, stage threads hand each on without sleeping for up to this long (default 20000, 0 off)" },
    // speculative decoding
    { "--cascade-mtp",             "CASCADE_MTP",              'v', "N  MTP draft tokens per step (0 off; default from --spec-draft-n-max)" },
    { "--cascade-load-mtp",        "CASCADE_LOAD_MTP",         'b', "on|off  load the MTP head even when drafting is off (default on)" },
    { "--cascade-mtp-ubatch",      "CASCADE_MTP_UBATCH",       'v', "N  ubatch of the MTP draft context (default 64)" },
    { "--cascade-mtp-rank",        "CASCADE_MTP_RANK",         'b', "on|off  log the rank of each drafted token (default off)" },
    { "--cascade-draft-vocab",     "CASCADE_DRAFT_VOCAB",      'v', "N  vocabulary rows the draft head scores (default: 65536 for Qwen4, full for other models; the tuner measures it)" },
    { "--cascade-spec-min-p",      "CASCADE_SPEC_MIN_P",       'v', "P  stop drafting below this draft probability (default 0)" },
    { "--cascade-spec-cost",       "CASCADE_SPEC_COST",        'b', "on|off  size drafts by the measured step cost (default off)" },
    { "--cascade-spec-sample",     "CASCADE_SPEC_SAMPLE",      'b', "on|off  sampled (not greedy) verification (default on)" },
    { "--cascade-lookup",          "CASCADE_LOOKUP",           'v', "N  prompt lookup (llama.cpp ngram-simple) drafts per step without MTP, 0 off (default --spec-ngram-simple-size-m, 48)" },
    { "--cascade-lookup-short",    "CASCADE_LOOKUP_SHORT",     'v', "N  without a full-length lookup match, a second try with this shorter n-gram, 0 off (default 4)" },
    { "--cascade-spec-pipe",       "CASCADE_SPEC_PIPE",        'b', "on|off  lookup drafts: early stages start the next draft batch while the last checks this one (default on)" },
    { "--cascade-spec-pipe-depth", "CASCADE_SPEC_PIPE_DEPTH",  'v', "N  draft batches in flight with --cascade-spec-pipe (default: one per stage)" },
    // sampling, cache and start-up
    { "--cascade-gpu-topk",        "CASCADE_GPU_TOPK",         'v', "N  candidates picked on the GPU, 0 copies all logits (default 64)" },
    { "--cascade-ckpt-every",      "CASCADE_CKPT_EVERY",       'v', "N  prompt tokens between state checkpoints (default 16384)" },
    { "--cascade-ckpt-max",        "CASCADE_CKPT_MAX",         'v', "N  checkpoints kept per sequence (default 16)" },
    { "--cascade-kpool-gpu",       "CASCADE_KPOOL_GPU",        'b', "on|off  build the index pool tables on the GPU (default on)" },
    { "--cascade-kpool-view",      "CASCADE_KPOOL_VIEW",       'b', "on|off  linear index pool view (default on)" },
    { "--cascade-early",           "CASCADE_EARLY",            'b', "on|off  early-exit guess from each stage (default off)" },
    { "--cascade-warmup",          "CASCADE_WARMUP",           'b', "on|off  warm-up pass at start (default on)" },
    { "--cascade-nseq",            "CASCADE_NSEQ",             'v', "N  sequences (llama-cascade-run)" },
    { "--cascade-serve",           "CASCADE_SERVE",            'v', "MODE  llama-cascade-run serve mode" },
    { "--cascade-prof",            "CASCADE_PROF",             'v', "A:B  profile steps A to B" },
    { "--cascade-probe-out",       "CASCADE_PROBE_OUT",        'v', "FILE  where --cascade-probe writes its JSON (default stdout)" },
    { "--cascade-probe-text",      "CASCADE_PROBE_TEXT",       'v', "FILE  text the probe runs the draft head on (default: built-in sample)" },
    { "--cascade-host-prof",       "CASCADE_HOST_PROF",        'b', "on|off  host-side timing log (default off)" },
    { "--cascade-input-net",       "CASCADE_INPUT_NET",        'b', "on|off  host memory for graph inputs a stage leaves unused, so filling them cannot crash (default on; the probe always on)" },
    // CUDA kernels added by cascade
    { "--cuda-graphs-pascal",      "GGML_CUDA_GRAPH_PASCAL",   'b', "on|off  CUDA graphs on Pascal cards (P100, GTX 10) (default off)" },
    { "--p100-kernels",            "GGML_CUDA_GP100_MMVQ_DISABLE", 'n', "on|off  FP16 matvec kernels on the P100 (default on)" },
    { "--p100-norm-fusion",        "GGML_CUDA_GP100_NO_NORM_FUSION", 'n', "on|off  P100 norm+matvec fusion (default on)" },
    { "--p100-act-cache",          "GGML_CUDA_GP100_NO_ACT_CACHE",   'n', "on|off  P100 activation reuse between matvecs (default on)" },
    { "--cuda-cascade-fusion",     "GGML_CUDA_CASCADE_FUSION", 'p', "on|off  extra cascade op fusion (default off)" },
    { "--cuda-compact-chunked",    "GGML_CUDA_COMPACT_CHUNKED",'b', "on|off  chunked attention over the selected keys (default on)" },
    { "--cuda-li-dec",             "GGML_CUDA_LI_DEC",         'b', "on|off  indexer decode kernel (default on)" },
    { "--cuda-get-rows-full-block","GGML_CUDA_GET_ROWS_FULL_BLOCK", 'p', "on|off  256-thread get_rows blocks (default off)" },
    { "--cuda-p2p",                "GGML_CUDA_P2P",            'b', "on|off  peer copies between cards" },
};

static inline void cascade_print_flags() {
    printf("\n----- cascade -----\n\n");
    for (const auto & f : cascade_flags) {
        printf("%-28s %s%s%s\n", f.flag, f.help, f.env ? "\n                             (env: " : "", f.env ? f.env : "");
        if (f.env) {
            printf(")\n");
        }
    }
    printf("\n");
}

static inline bool cascade_parse_onoff(const char * flag, const std::string & v, bool & on) {
    if (v == "on" || v == "1" || v == "true" || v == "yes") { on = true;  return true; }
    if (v == "off" || v == "0" || v == "false" || v == "no") { on = false; return true; }
    fprintf(stderr, "error: %s takes on or off, got '%s'\n", flag, v.c_str());
    return false;
}

// DEV=A-B list -> one -ot per card and a --tensor-split whose counts give each card exactly its layers' cache
static inline bool cascade_gpu_layers(const std::string & spec, const std::string & model, const std::string & devices, std::vector<std::string> & out) {
    if (model.empty()) {
        fprintf(stderr, "error: --cascade-gpu-layers needs -m / --model\n");
        return false;
    }
    gguf_init_params gp = { /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(model.c_str(), gp);
    if (!g) {
        fprintf(stderr, "error: --cascade-gpu-layers: can not read %s\n", model.c_str());
        return false;
    }
    int n_block = -1;
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0) {
        const int64_t kb = gguf_find_key(g, (std::string(gguf_get_val_str(g, ka)) + ".block_count").c_str());
        if (kb >= 0) {
            n_block = (int) gguf_get_val_u32(g, kb);
        }
    }
    gguf_free(g);
    if (n_block <= 0) {
        fprintf(stderr, "error: --cascade-gpu-layers: no block_count in %s\n", model.c_str());
        return false;
    }
    struct range { std::string dev; int a, b; }; // dev: the backend's device name (CUDA0, ROCm1, Vulkan0, MTL0, ...)
    // -ot takes a buffer type name; it matches the device name on CUDA, ROCm and Vulkan, but ask the backend
    auto buft_of = [](const std::string & dev_name) -> std::string {
        ggml_backend_load_all();
        if (ggml_backend_dev_t d = ggml_backend_dev_by_name(dev_name.c_str())) {
            if (ggml_backend_buffer_type_t bt = ggml_backend_dev_buffer_type(d)) {
                return ggml_backend_buft_name(bt);
            }
        }
        return dev_name;
    };
    std::vector<range> rs;
    size_t pos = 0;
    while (pos < spec.size()) {
        size_t end = spec.find(',', pos);
        if (end == std::string::npos) end = spec.size();
        const std::string item = spec.substr(pos, end - pos);
        int dev, a, b;
        char name[32] = {0};
        if (rs.empty() && sscanf(item.c_str(), "CPU=%d-%d", &a, &b) == 2 && a <= b && a >= 0) {
            rs.push_back({ "CPU", a, b }); // layers in RAM: only the first range, as llama.cpp keeps the CPU layers first
            pos = end + 1;
            continue;
        }
        if (sscanf(item.c_str(), "%31[A-Za-z]%d=%d-%d", name, &dev, &a, &b) != 4 || a > b || a < 0) {
            fprintf(stderr, "error: --cascade-gpu-layers: '%s' is not DEVICE=A-B (a device name as --list-devices shows it)\n", item.c_str());
            return false;
        }
        rs.push_back({ std::string(name) + std::to_string(dev), a, b });
        pos = end + 1;
    }
    for (size_t i = 1; i < rs.size(); ++i) {
        if (rs[i].a <= rs[i - 1].b) {
            fprintf(stderr, "error: --cascade-gpu-layers: list the cards in layer order, each layer once\n");
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (rs[j].dev == rs[i].dev) {
                fprintf(stderr, "error: --cascade-gpu-layers: %s listed twice\n", rs[i].dev.c_str());
                return false;
            }
        }
    }
    if (rs.back().dev == "CPU" && rs.size() == 1) {
        fprintf(stderr, "error: --cascade-gpu-layers: CPU=A-B needs a card after it\n");
        return false;
    }
    if (rs.back().b >= n_block) {
        fprintf(stderr, "error: --cascade-gpu-layers: the model has layers 0-%d\n", n_block - 1);
        return false;
    }
    int cpu_last = -1; // layers 0..cpu_last on the CPU (those before the CPU range are another machine's)
    if (rs.front().dev == "CPU") {
        cpu_last = rs.front().b;
        out.push_back("-ot");
        std::string re = "blk\\.(";
        for (int il = rs.front().a; il <= rs.front().b; ++il) {
            re += (il > rs.front().a ? "|" : "") + std::to_string(il);
        }
        out.push_back(re + ")\\.=CPU");
        out.push_back("-ngl");
        out.push_back(std::to_string(n_block - cpu_last));
        rs.erase(rs.begin());
    }
    // llama.cpp hands out layers in --device order: the listed cards in layer order, then the other cards of the
    // given --device list with no layers
    std::vector<std::string> order;
    for (const auto & r : rs) {
        order.push_back(r.dev);
    }
    for (size_t p0 = 0; p0 < devices.size();) {
        size_t p1 = devices.find(',', p0);
        if (p1 == std::string::npos) p1 = devices.size();
        const std::string d = devices.substr(p0, p1 - p0);
        if (!d.empty() && std::find(order.begin(), order.end(), d) == order.end()) {
            order.push_back(d);
        }
        p0 = p1 + 1;
    }
    // llama.cpp gives card d the layers below its cumulative split share of n_block + 1 (the output head counts as
    // one), so card counts summing to n_block + 1 place every boundary exactly; a gap goes to the next card
    std::vector<int> ts(order.size(), 0);
    int prev = cpu_last;
    for (size_t i = 0; i < rs.size(); ++i) {
        const int last = i + 1 < rs.size() ? rs[i].b : n_block;
        ts[i] = last - prev;
        prev = last;
        std::string re = "blk\\.(";
        for (int il = rs[i].a; il <= rs[i].b; ++il) {
            re += (il > rs[i].a ? "|" : "") + std::to_string(il);
        }
        out.push_back("-ot");
        out.push_back(re + ")\\.=" + buft_of(rs[i].dev));
    }
    std::string s;
    for (size_t d = 0; d < ts.size(); ++d) {
        s += (d ? "," : "") + std::to_string(ts[d]);
    }
    std::string dl;
    for (const auto & d : order) {
        dl += (dl.empty() ? "" : ",") + d;
    }
    out.push_back("--device");
    out.push_back(dl);
    out.push_back("--tensor-split");
    out.push_back(s);
    fprintf(stderr, "cascade: --cascade-gpu-layers -> --device %s --tensor-split %s", dl.c_str(), s.c_str());
    for (size_t i = 0; i + 1 < out.size(); i += 2) {
        if (out[i] == "-ot" || out[i] == "-ngl") fprintf(stderr, " %s %s", out[i].c_str(), out[i + 1].c_str());
    }
    fprintf(stderr, "\n");
    return true;
}

// strips the cascade flags from argv (setting their variables) and returns the rest for common_params_parse
struct cascade_args {
    std::vector<std::string> keep;
    std::vector<char *> ptrs;
    bool ok = true;

    cascade_args(int argc, char ** argv) {
        std::string model, gpu_layers, devices;
        bool has_ts = false;
        for (int i = 0; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help" || a == "--usage") {
                cascade_print_flags();
            }
            if ((a == "-m" || a == "--model") && i + 1 < argc) model = argv[i + 1];
            if (a == "-ts" || a == "--tensor-split") has_ts = true;
            if ((a == "-dev" || a == "--device") && i + 1 < argc) {
                devices = argv[i + 1];
            }
            const cascade_flag * f = nullptr;
            std::string val;
            bool inline_val = false;
            for (const auto & c : cascade_flags) {
                const size_t n = strlen(c.flag);
                if (a == c.flag || (a.size() > n && a.compare(0, n, c.flag) == 0 && a[n] == '=')) {
                    f = &c;
                    if (a.size() > n) { val = a.substr(n + 1); inline_val = true; }
                    break;
                }
            }
            if (!f) {
                keep.push_back(a);
                continue;
            }
            if (!inline_val) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "error: %s needs a value\n", f->flag);
                    ok = false;
                    return;
                }
                val = argv[++i];
            }
            if (!f->env) {
                gpu_layers = val;
                continue;
            }
            bool on = false;
            switch (f->kind) {
                case 'v': cascade_setenv(f->env, val.c_str()); break;
                case 'b': if (!(ok = cascade_parse_onoff(f->flag, val, on))) return; cascade_setenv(f->env, on ? "1" : "0"); break;
                case 'p': if (!(ok = cascade_parse_onoff(f->flag, val, on))) return; if (on) cascade_setenv(f->env, "1"); else cascade_unsetenv(f->env); break;
                case 'n': if (!(ok = cascade_parse_onoff(f->flag, val, on))) return; if (on) cascade_unsetenv(f->env); else cascade_setenv(f->env, "1"); break;
            }
        }
        if (!gpu_layers.empty()) {
            if (has_ts) {
                fprintf(stderr, "error: --cascade-gpu-layers writes --tensor-split itself, drop one of them\n");
                ok = false;
                return;
            }
            // --cascade-gpu-layers writes --device itself, in layer order
            for (size_t k = 0; k + 1 < keep.size();) {
                if (keep[k] == "-dev" || keep[k] == "--device") {
                    keep.erase(keep.begin() + k, keep.begin() + k + 2);
                } else {
                    ++k;
                }
            }
            std::vector<std::string> extra;
            if (!(ok = cascade_gpu_layers(gpu_layers, model, devices, extra))) return;
            keep.insert(keep.end(), extra.begin(), extra.end());
        }
        for (auto & s : keep) ptrs.push_back(s.data());
        ptrs.push_back(nullptr);
    }
    int argc() const { return (int) ptrs.size() - 1; }
    char ** argv() { return ptrs.data(); }
};
