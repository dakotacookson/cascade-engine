// cascade-net.h: a stage on another machine. llama-cascade-stage hosts the stage context, the engine talks to it
// over one TCP connection: requests (header + payload) and replies, strictly in order. Only the stream rows and
// the token ids cross the wire; checkpoints stay on the remote side, the engine keeps an 8-byte handle.
// A prompt streams: the engine sends the next chunk while the remote computes the current one and the reply of the
// previous one travels back (send_decode / recv_decode, at most `window` chunks in flight).
#pragma once

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#include <BaseTsd.h>
typedef SSIZE_T ssize_t;
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef SHUT_RDWR
#define SHUT_RDWR SD_BOTH
#endif
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0 // macOS: SIGPIPE is ignored by the caller
#endif
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace cnet {

// sockets are ints here; on Windows a SOCKET handle fits one, and INVALID_SOCKET becomes -1
#ifdef _WIN32
static void net_init() {
    static const bool ok = [] {
        WSADATA w;
        return WSAStartup(MAKEWORD(2, 2), &w) == 0;
    }();
    (void) ok;
}
static void close_socket(int fd) { ::closesocket((SOCKET) fd); }
#else
static void net_init() {}
static void close_socket(int fd) { ::close(fd); }
#endif

// both sides must speak the same version: HELLO carries it, a mismatch is refused
static const uint32_t PROTO_VERSION = 4; // 4: F_POS4

enum op : uint32_t {
    OP_HELLO     = 1, // a = wanted n_ctx (0 = keep; the stage rebuilds its context to fit); payload: u32 version, u32 sequences;
                      // reply: i32 n_hc, i32 il_begin, i32 il_end, u32 n_ctx, u32 version
    OP_DECODE    = 2, // a = pos0, n = tokens; payload: n i32 ids, then n*n_hc stream rows; reply: n*n_hc rows.
                      // F_MULTI: payload n i32 ids, n i32 positions, n i32 sequences, then the rows (one ubatch: the
                      // sequences in increasing order, the same count each)
    OP_SEQ_RM    = 3, // a = p0: drop positions [p0, end)
    OP_KV_RM     = 4, // a = p0: llama_cascade_kv_rm
    OP_CLEAR     = 5,
    OP_STATE_GET = 6, // reply: u64 handle of the saved partial sequence state
    OP_STATE_SET = 7, // payload: u64 handle
    OP_BYE       = 8,
    OP_SEQ_CLEAR = 9, // drop the whole sequence
    // chains (two or more remote stages in a row): the engine sends to the first stage, each stage runs a request and
    // passes it on (a DECODE with its own output rows), the last one replies to the engine
    OP_CHAIN     = 10, // payload: "host:port" of the next stage, which this stage dials and joins; empty: leave the chain
    OP_JOIN      = 11, // the first message of a stage on its link to the next one; no reply
    OP_PING      = 12, // nothing to do; reply empty (passed on in a chain)
    OP_FAIL      = 13, // a stage before this one failed with status a: the last stage replies with it
};

// flags in the request header
enum : uint32_t {
    F_ROWS_F16 = 1, // stream rows travel as f16 both ways (not bit-exact, opt-in)
    F_NOREPLY  = 2, // no reply on success; a failure is reported by the next reply
    F_SNAP     = 4, // DECODE: save the partial state after the decode, the reply ends with its u64 handle
    F_MULTI    = 8, // DECODE: tokens of several sequences, each with its own position
    F_POS4     = 16, // DECODE: media entries (image, audio) with 4 positions each (M-RoPE): payload n i32 ids, then
                     // 4*n i32 positions section-major (pos[j*n + i]), then the rows; the stage adds them as embedding
                     // entries, its input being the stream rows
};

// bytes of a DECODE request before its rows
static inline size_t decode_meta_bytes(uint32_t n, uint32_t flags) {
    return (size_t) n*sizeof(int32_t)*((flags & F_MULTI) ? 3 : ((flags & F_POS4) ? 5 : 1));
}

// the sequence id of a request travels in the high 16 bits of its flags
static inline uint32_t seq_flags(int32_t seq) { return (uint32_t) seq << 16; }
static inline int32_t  flags_seq(uint32_t flags) { return (int32_t) (flags >> 16); }

#pragma pack(push, 1)
struct req_hdr {
    uint32_t op;
    int32_t  a;
    uint32_t n;
    uint32_t flags;
    uint64_t bytes;
};
struct rep_hdr {
    int32_t  status; // 0 ok
    uint32_t n;
    uint64_t bytes;
    float    ms;     // remote compute time of this request
};
#pragma pack(pop)

static bool send_all(int fd, const void * p, size_t n) {
    const char * c = (const char *) p;
    while (n > 0) {
        const ssize_t k = ::send(fd, c, (int) std::min(n, (size_t) 1 << 30), MSG_NOSIGNAL);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k <= 0) {
            return false;
        }
        c += k;
        n -= (size_t) k;
    }
    return true;
}

// header and payloads in one call, so a small message goes out as one packet
static bool send_v(int fd, const void * p0, size_t n0, const void * p1 = nullptr, size_t n1 = 0, const void * p2 = nullptr, size_t n2 = 0) {
#ifdef _WIN32
    // WSASend sends every buffer before it returns on a blocking socket
    WSABUF v[3];
    DWORD cnt = 0;
    for (const auto & [p, n] : { std::pair<const void *, size_t>{ p0, n0 }, { p1, n1 }, { p2, n2 } }) {
        if (n > 0) {
            v[cnt].buf = (CHAR *) p;
            v[cnt].len = (ULONG) n;
            cnt++;
        }
    }
    DWORD sent = 0;
    return cnt == 0 || (WSASend((SOCKET) fd, v, cnt, &sent, 0, nullptr, nullptr) == 0 && sent == (DWORD) (n0 + n1 + n2));
#else
    iovec v[3] = { { (void *) p0, n0 }, { (void *) p1, n1 }, { (void *) p2, n2 } };
    int i = 0;
    const int cnt = 3;
    while (i < cnt) {
        if (v[i].iov_len == 0) {
            i++;
            continue;
        }
        msghdr m{};
        m.msg_iov    = v + i;
        m.msg_iovlen = (size_t) (cnt - i);
        ssize_t k = ::sendmsg(fd, &m, MSG_NOSIGNAL);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k <= 0) {
            return false;
        }
        while (k > 0 && i < cnt) {
            const size_t t = std::min((size_t) k, v[i].iov_len);
            v[i].iov_base = (char *) v[i].iov_base + t;
            v[i].iov_len -= t;
            k -= (ssize_t) t;
            if (v[i].iov_len == 0) {
                i++;
            }
        }
    }
    return true;
#endif
}

static bool recv_all(int fd, void * p, size_t n) {
    char * c = (char *) p;
    while (n > 0) {
        const ssize_t k = ::recv(fd, c, (int) std::min(n, (size_t) 1 << 30), 0);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k <= 0) {
            return false;
        }
        c += k;
        n -= (size_t) k;
    }
    return true;
}

static void tune(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char *) &one, sizeof(one));
    int buf = 16 << 20;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, (const char *) &buf, sizeof(buf));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, (const char *) &buf, sizeof(buf));
}

// "host:port" -> connected socket, -1 on failure
static int dial(const std::string & addr) {
    const size_t c = addr.rfind(':');
    if (c == std::string::npos) {
        return -1;
    }
    const std::string host = addr.substr(0, c), port = addr.substr(c + 1);
    net_init();
    addrinfo hints{}, * res = nullptr;
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0) {
        return -1;
    }
    int fd = -1;
    for (addrinfo * r = res; r; r = r->ai_next) {
        fd = (int) ::socket(r->ai_family, r->ai_socktype, r->ai_protocol);
        if (fd < 0) {
            continue;
        }
        if (::connect(fd, r->ai_addr, (int) r->ai_addrlen) == 0) {
            break;
        }
        close_socket(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd >= 0) {
        tune(fd);
    }
    return fd;
}

// f32 <-> f16 for the opt-in compressed rows (round to nearest even, no NaN payloads expected)
static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    int32_t  e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff;
    if (((x >> 23) & 0xff) == 0xff) {
        return (uint16_t) (sign | 0x7c00 | (m ? 0x200 : 0));
    }
    if (e >= 31) {
        return (uint16_t) (sign | 0x7c00);
    }
    if (e <= 0) {
        if (e < -10) {
            return (uint16_t) sign;
        }
        m |= 0x800000;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) {
            h++;
        }
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) {
        h++;
    }
    return (uint16_t) (sign | h);
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff, x;
    if (e == 0) {
        if (m == 0) {
            x = sign;
        } else {
            e = 127 - 15 + 1;
            while (!(m & 0x400)) {
                m <<= 1;
                e--;
            }
            x = sign | (e << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) {
        x = sign | 0x7f800000 | (m << 13);
    } else {
        x = sign | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

// rows as they go on the wire: raw f32 or packed f16
static void pack_rows(const float * src, size_t n, bool f16, std::vector<uint8_t> & out) {
    if (!f16) {
        out.resize(n*sizeof(float));
        memcpy(out.data(), src, out.size());
        return;
    }
    out.resize(n*sizeof(uint16_t));
    uint16_t * d = (uint16_t *) out.data();
    for (size_t i = 0; i < n; ++i) {
        d[i] = f32_to_f16(src[i]);
    }
}

static bool unpack_rows(const uint8_t * src, size_t bytes, size_t n, bool f16, float * dst) {
    if (bytes != n*(f16 ? 2 : 4)) {
        return false;
    }
    if (!f16) {
        memcpy(dst, src, bytes);
        return true;
    }
    const uint16_t * s = (const uint16_t *) src;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = f16_to_f32(s[i]);
    }
    return true;
}

// the engine side of one remote stage
// watches the connections to stage servers for a close while nothing is in flight too: on_lost runs once when one of
// them closes or fails (a stage exited or its machine went away). It only asks the socket's state, never reads.
static void watch_closed(std::vector<int> fds, void (*on_lost)()) {
    std::thread([fds, on_lost] {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            for (int fd : fds) {
#ifdef _WIN32
                WSAPOLLFD p = { (SOCKET) fd, POLLRDNORM, 0 };
                const int r = WSAPoll(&p, 1, 0);
                const bool lost = r < 0 || (r > 0 && (p.revents & (POLLHUP | POLLERR | POLLNVAL)));
#else
                pollfd p = { fd, POLLIN
#ifdef POLLRDHUP
                    | POLLRDHUP
#endif
                    , 0 };
                const int r = ::poll(&p, 1, 0);
                const bool lost = r < 0 || (r > 0 && (p.revents & (POLLHUP | POLLERR | POLLNVAL
#ifdef POLLRDHUP
                    | POLLRDHUP
#endif
                    )));
#endif
                if (lost) {
                    on_lost();
                    return;
                }
            }
        }
    }).detach();
}

struct remote_stage {
    int fd = -1;
    int fd_rx = -1;              // a chain: replies come from its last stage's connection, requests go to fd
    std::vector<int> members;    // a chain: the connections of its stages after the first, closed with it
    int32_t n_hc = 0, il_begin = 0, il_end = 0;
    uint32_t n_ctx = 0;
    uint32_t n_seq = 1;
    bool f16 = false;
    double rtt_ms = -1;          // median empty round trip measured at startup (through the whole chain for a chain)
    std::vector<float> rows;     // the last DECODE reply
    std::vector<uint8_t> wire;   // scratch of the receiving side
    std::vector<uint8_t> out;    // scratch of the sending side
    double ms_net    = 0;        // wall time of DECODE calls (network + remote compute)
    double ms_remote = 0;        // the remote compute part of it
    std::deque<bool> snaps;      // in flight: did the request ask for a state handle
    std::mutex snaps_mtx;
    std::vector<uint8_t> snap;   // the handle of the last F_SNAP reply, taken by state_get
    std::vector<int32_t> meta4;  // F_POS4 request ids and positions

    ~remote_stage() {
        req_hdr h{OP_BYE, 0, 0, F_NOREPLY, 0};
        if (fd >= 0) {
            send_v(fd, &h, sizeof(h));
            close_socket(fd);
        }
        for (int m : members) {
            send_v(m, &h, sizeof(h));
            close_socket(m);
        }
    }

    int rx() const { return fd_rx >= 0 ? fd_rx : fd; }

    bool recv_reply(rep_hdr & r) {
        const int fd = rx();
        if (!recv_all(fd, &r, sizeof(r))) {
            return false;
        }
        // the largest reply is a full batch of f32 rows plus a state handle
        if (r.bytes > (uint64_t) 1 << 32) {
            return false;
        }
        wire.resize(r.bytes);
        return r.bytes == 0 || recv_all(fd, wire.data(), r.bytes);
    }

    // median round trip of an empty request, ms (through the whole chain for a chain)
    double ping_ms(int n = 9) {
        std::vector<double> t;
        for (int i = 0; i < n; ++i) {
            rep_hdr r{};
            const auto t0 = std::chrono::steady_clock::now();
            if (!call(OP_PING, 0, 0, nullptr, 0, nullptr, 0, r) || r.status != 0) {
                return -1;
            }
            t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(t.begin(), t.end());
        return t[t.size()/2];
    }

    bool chain_to(const std::string & next) {
        rep_hdr r{};
        return call(OP_CHAIN, 0, 0, next.data(), next.size(), nullptr, 0, r) && r.status == 0;
    }

    bool call(uint32_t op, int32_t a, uint32_t n, const void * p1, size_t b1, const void * p2, size_t b2, rep_hdr & r, int32_t seq = 0) {
        req_hdr h{op, a, n, (f16 ? F_ROWS_F16 : 0u) | seq_flags(seq), (uint64_t) (b1 + b2)};
        return send_v(fd, &h, sizeof(h), p1, b1, p2, b2) && recv_reply(r);
    }

    // the stage server may still be loading: retry for wait_s seconds. n_ctx_want > 0 asks the stage to resize its
    // context to that window; n_seq_want sequences (the engine's slots)
    bool connect(const std::string & addr, uint32_t n_ctx_want = 0, int wait_s = 0, uint32_t n_seq_want = 1) {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            fd = dial(addr);
            if (fd >= 0 || std::chrono::steady_clock::now() - t0 > std::chrono::seconds(wait_s)) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
        if (fd < 0) {
            return false;
        }
        rep_hdr r{};
        const uint32_t hello[2] = { PROTO_VERSION, n_seq_want };
        if (!call(OP_HELLO, (int32_t) n_ctx_want, 0, hello, sizeof(hello), nullptr, 0, r)) {
            return false;
        }
        uint32_t version = 0;
        if (wire.size() == 20) {
            memcpy(&version, wire.data() + 16, 4);
        }
        if (version != PROTO_VERSION) {
            fprintf(stderr, "cascade: the stage server at %s speaks protocol %u, this build %u: run the same build on both sides\n",
                    addr.c_str(), version, PROTO_VERSION);
            return false;
        }
        if (r.status != 0) {
            return false;
        }
        memcpy(&n_hc, wire.data(), 4);
        memcpy(&il_begin, wire.data() + 4, 4);
        memcpy(&il_end, wire.data() + 8, 4);
        memcpy(&n_ctx, wire.data() + 12, 4);
        n_seq = n_seq_want;
        return true;
    }

    // streaming: the request of a chunk goes out now, its reply is read later by recv_decode (in order); the two
    // may run on different threads, nothing else may use the connection meanwhile
    // pos4: media entries with their 4 positions each, section-major (F_POS4); null for text from pos0 on
    bool send_decode(const llama_token * toks, llama_pos pos0, int n, const float * hc, bool want_snap, int32_t seq = 0,
            const llama_pos * pos4 = nullptr) {
        pack_rows(hc, (size_t) n*n_hc, f16, out);
        {
            std::lock_guard<std::mutex> lk(snaps_mtx);
            snaps.push_back(want_snap);
        }
        const uint32_t fl = (f16 ? F_ROWS_F16 : 0u) | (want_snap ? F_SNAP : 0u) | (pos4 ? F_POS4 : 0u) | seq_flags(seq);
        if (pos4) {
            meta4.resize((size_t) 5*n);
            memcpy(meta4.data(), toks, (size_t) n*sizeof(int32_t));
            for (int i = 0; i < 4*n; ++i) {
                meta4[n + i] = pos4[i];
            }
            const size_t mb = meta4.size()*sizeof(int32_t);
            req_hdr h{OP_DECODE, pos0, (uint32_t) n, fl, (uint64_t) (mb + out.size())};
            return send_v(fd, &h, sizeof(h), meta4.data(), mb, out.data(), out.size());
        }
        const size_t tb = (size_t) n*sizeof(llama_token);
        req_hdr h{OP_DECODE, pos0, (uint32_t) n, fl, (uint64_t) (tb + out.size())};
        return send_v(fd, &h, sizeof(h), toks, tb, out.data(), out.size());
    }

    bool recv_decode(int n) {
        bool want_snap = false;
        {
            std::lock_guard<std::mutex> lk(snaps_mtx);
            if (snaps.empty()) {
                return false;
            }
            want_snap = snaps.front();
            snaps.pop_front();
        }
        rep_hdr r{};
        if (!recv_reply(r) || r.status != 0 || r.n != (uint32_t) n) {
            return false;
        }
        ms_remote += r.ms;
        size_t bytes = wire.size();
        if (want_snap) {
            if (bytes < 8) {
                return false;
            }
            bytes -= 8;
            snap.assign(wire.data() + bytes, wire.data() + bytes + 8);
        }
        rows.resize((size_t) n*n_hc);
        return unpack_rows(wire.data(), bytes, rows.size(), f16, rows.data());
    }

    // n tokens from pos0 with their input rows; the output rows land in `rows`
    bool decode(const llama_token * toks, llama_pos pos0, int n, const float * hc, int32_t seq = 0, const llama_pos * pos4 = nullptr) {
        return send_decode(toks, pos0, n, hc, false, seq, pos4) && recv_decode(n);
    }

    // tokens of several sequences in one batch, each with its own position
    bool decode_multi(const llama_token * toks, const llama_pos * pos, const int32_t * seqs, int n, const float * hc) {
        pack_rows(hc, (size_t) n*n_hc, f16, out);
        {
            std::lock_guard<std::mutex> lk(snaps_mtx);
            snaps.push_back(false);
        }
        std::vector<int32_t> meta((size_t) 3*n);
        for (int i = 0; i < n; ++i) {
            meta[i]       = toks[i];
            meta[n + i]   = pos[i];
            meta[2*n + i] = seqs[i];
        }
        const size_t mb = meta.size()*sizeof(int32_t);
        req_hdr h{OP_DECODE, 0, (uint32_t) n, (f16 ? F_ROWS_F16 : 0u) | F_MULTI, (uint64_t) (mb + out.size())};
        return send_v(fd, &h, sizeof(h), meta.data(), mb, out.data(), out.size()) && recv_decode(n);
    }

    bool simple(uint32_t op, int32_t a, int32_t seq = 0) {
        rep_hdr r{};
        return call(op, a, 0, nullptr, 0, nullptr, 0, r, seq) && r.status == 0;
    }

    // no wait for the reply: a failure shows up as the status of the next reply
    bool post(uint32_t op, int32_t a, int32_t seq = 0) {
        req_hdr h{op, a, 0, F_NOREPLY | seq_flags(seq), 0};
        return send_v(fd, &h, sizeof(h));
    }

    // the remote keeps the state, the engine keeps its handle in place of the bytes; right after a streamed chunk
    // that asked for it, the handle came with the reply
    std::vector<uint8_t> state_get(int32_t seq = 0) {
        if (!snap.empty()) {
            std::vector<uint8_t> h;
            h.swap(snap);
            return h;
        }
        rep_hdr r{};
        if (!call(OP_STATE_GET, 0, 0, nullptr, 0, nullptr, 0, r, seq) || r.status != 0 || wire.size() != 8) {
            return {};
        }
        return wire;
    }

    bool state_set(const std::vector<uint8_t> & handle, int32_t seq = 0) {
        rep_hdr r{};
        return handle.size() == 8 && call(OP_STATE_SET, 0, 0, handle.data(), 8, nullptr, 0, r, seq) && r.status == 0;
    }
};

// Two or more remote stages next to each other (connected, in layer order) as one stage: requests go to the first,
// each stage runs them and passes them on, the last replies. One network trip per stage instead of two (there and
// back for each). mode 1 always; mode 2 (auto) keeps the chain only when an empty request through it is faster than
// one to each stage in turn, as measured here. Returns null when the stages stay apart; why says what was found.
static std::shared_ptr<remote_stage> make_chain(std::vector<std::shared_ptr<remote_stage>> & mem,
        const std::vector<std::string> & addrs, int mode, std::string & why) {
    char b[256];
    for (size_t k = 0; k + 1 < mem.size(); ++k) {
        if (mem[k]->il_end != mem[k + 1]->il_begin) {
            why = "the stages are not next to each other";
            return nullptr;
        }
    }
    double star = 0;
    for (auto & m : mem) {
        const double t = m->ping_ms();
        if (t < 0) {
            why = "a stage did not answer";
            return nullptr;
        }
        star += t;
    }
    for (size_t k = 0; k + 1 < mem.size(); ++k) {
        if (!mem[k]->chain_to(addrs[k + 1])) {
            for (size_t u = 0; u < k; ++u) {
                mem[u]->chain_to("");
            }
            why = "stage " + addrs[k] + " cannot reach " + addrs[k + 1];
            return nullptr;
        }
    }
    auto c = std::make_shared<remote_stage>();
    c->fd       = mem.front()->fd;
    c->fd_rx    = mem.back()->fd;
    c->n_hc     = mem.front()->n_hc;
    c->il_begin = mem.front()->il_begin;
    c->il_end   = mem.back()->il_end;
    c->n_seq    = mem.front()->n_seq;
    c->f16      = mem.front()->f16;
    c->n_ctx    = mem.front()->n_ctx;
    for (auto & m : mem) {
        c->n_ctx = std::min(c->n_ctx, m->n_ctx);
    }
    const double chain = c->ping_ms();
    snprintf(b, sizeof(b), "empty request through the chain %.2f ms, to each stage in turn %.2f ms", chain, star);
    why = b;
    if (chain < 0 || (mode == 2 && chain >= star)) {
        c->fd = -1; // still owned by mem
        c->fd_rx = -1;
        for (size_t k = 0; k + 1 < mem.size(); ++k) {
            mem[k]->chain_to("");
        }
        return nullptr;
    }
    for (size_t k = 1; k < mem.size(); ++k) {
        c->members.push_back(mem[k]->fd);
    }
    for (auto & m : mem) {
        m->fd = -1; // the chain owns the connections now
    }
    return c;
}

} // namespace cnet
