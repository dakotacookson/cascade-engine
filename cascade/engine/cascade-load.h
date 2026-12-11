#pragma once
// A model on a network share (SMB/CIFS, NFS, ...) is read, not memory-mapped: a mapped file's pages are fetched when
// first touched, and one failed network read there ends the process (Windows 0xC0000006, Linux SIGBUS), while a read
// is retried by the share's client. Only when --load-mode was left at auto.

#include "common.h"
#include "log.h"

#include <string>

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

static void cascade_network_load(common_params & params) {
    if (params.load_mode == LLAMA_LOAD_MODE_AUTO && !params.model.path.empty() && cascade_on_network_share(params.model.path)) {
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        LOG_INF("cascade: the model is on a network share: reading it instead of mapping it (--load-mode to override)\n");
    }
}
