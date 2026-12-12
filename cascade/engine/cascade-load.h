#pragma once
// A model on a network share (SMB/CIFS, NFS, ...) is read, not memory-mapped: a mapped file's pages are fetched when
// first touched, and one failed network read there ends the process (Windows 0xC0000006, Linux SIGBUS), while a read
// is retried by the share's client. Only when --load-mode was left at auto.
// Weights on a card are read in chunks and copied over either way. Weights that stay in host RAM (-ot ...=CPU, the token
// embeddings) are copied into RAM when read, so when they would not fit in the free RAM the model is mapped after all:
// those weights are then read from storage when used, and the system can drop their pages again.

#include "common.h"
#include "log.h"

#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <regex>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h> // before windows.h, which would bring the old winsock.h that cascade-net.h's winsock2.h clashes with
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/mount.h>
#include <sys/param.h>
#include <cstring>
#else
#include <sys/vfs.h>
#endif

// free host RAM in bytes (what can be taken without swapping), 0 if unknown
static size_t cascade_ram_available() {
#ifdef _WIN32
    MEMORYSTATUSEX m;
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? (size_t) m.ullAvailPhys : 0;
#elif defined(__APPLE__)
    return 0;
#else
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) {
        return 0;
    }
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %zu kB", &kb) == 1) {
            break;
        }
    }
    fclose(f);
    return kb * 1024;
#endif
}

// bytes of the model's weights this process keeps in host RAM: tensors an -ot rule sends to the CPU, the token
// embeddings, and the first layers when -ngl leaves them off the cards, less those --cascade-skip-tensors leaves
// unread. *n_layer gets the model's layer count (0 if unknown).
static size_t cascade_host_weight_bytes(const common_params & params, int * n_layer = nullptr) {
    std::vector<std::regex> cpu;
    for (const auto & o : params.tensor_buft_overrides) {
        if (o.pattern && o.buft && std::string(ggml_backend_buft_name(o.buft)) == "CPU") {
            cpu.emplace_back(o.pattern);
        }
    }
    const char * skip_env = getenv("CASCADE_SKIP_TENSORS");
    std::regex skip;
    const bool has_skip = skip_env && *skip_env;
    if (has_skip) {
        skip = std::regex(skip_env);
    }
    std::vector<std::string> files = { params.model.path };
    size_t total = 0;
    int nl = 0;
    if (n_layer) {
        *n_layer = 0;
    }
    for (size_t i = 0; i < files.size(); ++i) {
        gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
        gguf_context * g = gguf_init_from_file(files[i].c_str(), gp);
        if (!g) {
            return 0;
        }
        if (i == 0) {
            const int64_t ka = gguf_find_key(g, "general.architecture");
            const int64_t kb = ka >= 0 ? gguf_find_key(g, (std::string(gguf_get_val_str(g, ka)) + ".block_count").c_str()) : -1;
            nl = kb >= 0 ? (int) gguf_get_val_u32(g, kb) : 0;
            if (n_layer) {
                *n_layer = nl;
            }
            const int64_t k = gguf_find_key(g, "split.count");
            const int n = k >= 0 ? (int) gguf_get_val_u16(g, k) : 1;
            char prefix[4096];
            if (n > 1 && llama_split_prefix(prefix, sizeof(prefix), files[0].c_str(), 0, n) > 0) { // split numbers count from 0
                for (int s = 1; s < n; ++s) {
                    char path[4096];
                    llama_split_path(path, sizeof(path), prefix, s, n);
                    files.push_back(path);
                }
            }
        }
        for (int64_t t = 0; t < gguf_get_n_tensors(g); ++t) {
            const std::string name = gguf_get_tensor_name(g, t);
            if (has_skip && std::regex_search(name, skip)) {
                continue;
            }
            bool host = name == "token_embd.weight";
            int il = -1;
            if (params.n_gpu_layers >= 0 && params.n_gpu_layers <= nl && sscanf(name.c_str(), "blk.%d.", &il) == 1) {
                host = host || il < nl + 1 - params.n_gpu_layers; // llama.cpp keeps the first layers on the CPU (-ngl counts the output head)
            }
            for (const auto & r : cpu) {
                host = host || std::regex_search(name, r);
            }
            if (host) {
                total += gguf_get_tensor_size(g, t);
            }
        }
        gguf_free(g);
    }
    return total;
}

static bool cascade_on_network_share(const std::string & path) {
#ifdef _WIN32
    if (path.size() >= 2 && (path[0] == '\\' || path[0] == '/') && (path[1] == '\\' || path[1] == '/')) {
        return true; // a UNC path
    }
    char full[MAX_PATH], root[MAX_PATH];
    if (!GetFullPathNameA(path.c_str(), MAX_PATH, full, nullptr) || !GetVolumePathNameA(full, root, MAX_PATH)) {
        return false;
    }
    return GetDriveTypeA(root) == DRIVE_REMOTE;
#elif defined(__APPLE__)
    struct statfs s;
    if (statfs(path.c_str(), &s) != 0) {
        return false;
    }
    for (const char * t : {"smbfs", "nfs", "afpfs", "webdav", "cifs"}) {
        if (strcmp(s.f_fstypename, t) == 0) {
            return true;
        }
    }
    return false;
#else
    struct statfs s;
    if (statfs(path.c_str(), &s) != 0) {
        return false;
    }
    switch ((unsigned long) s.f_type) {
        case 0xFF534D42UL: // cifs
        case 0xFE534D42UL: // smb2
        case 0x517BUL:     // smb
        case 0x6969UL:     // nfs
        case 0x65735546UL: // fuse (sshfs and the like)
        case 0x01021997UL: // 9p
        case 0x00C36400UL: // ceph
            return true;
        default:
            return false;
    }
#endif
}

// call again after changing the placement (the probe's retries with fewer layers on the cards): the choice is made
// again only when it was this function's own
static void cascade_network_load(common_params & params) {
    static bool ours = false;
    if (ours) {
        params.load_mode = LLAMA_LOAD_MODE_AUTO;
    }
    if (params.load_mode != LLAMA_LOAD_MODE_AUTO || params.model.path.empty() || !cascade_on_network_share(params.model.path)) {
        return;
    }
    ours = true;
    const size_t host  = cascade_host_weight_bytes(params);
    const size_t avail = cascade_ram_available();
    const size_t spare = (size_t) 2 << 30; // for the cache, compute buffers and the rest of the system
    if (avail > 0 && host + spare > avail) {
        params.load_mode = LLAMA_LOAD_MODE_MMAP;
        LOG_INF("cascade: the model is on a network share, and the %.1f GiB of weights kept in RAM would not fit in the %.1f GiB free: "
                "mapping it, so those weights are read from storage when used (--load-mode to override)\n", host / 1073741824.0, avail / 1073741824.0);
        return;
    }
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    LOG_INF("cascade: the model is on a network share: reading it instead of mapping it (%.1f GiB of weights kept in RAM, %.1f GiB free; --load-mode to override)\n",
            host / 1073741824.0, avail / 1073741824.0);
}
