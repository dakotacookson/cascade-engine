#!/usr/bin/env python3
"""cascade probe: TCP round trip between two boxes, the way a token crosses between stages.
server:  net_probe.py serve PORT          (exits after one client, or after 60 s idle)
client:  net_probe.py HOST PORT           (TCP_NODELAY, persistent connection)
Reports median / p90 / p99 round trip for 4 B (a token ID), 16 KB (one token's hidden state)
and 48 KB (a 3-token check window), plus bulk throughput."""
import socket, sys, time, statistics

def recv_exact(s, n):
    buf = bytearray()
    while len(buf) < n:
        c = s.recv(n - len(buf))
        if not c: raise ConnectionError("closed")
        buf += c
    return bytes(buf)

def serve(port):
    ls = socket.socket(); ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("0.0.0.0", port)); ls.listen(1); ls.settimeout(60)
    c, _ = ls.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        while True:
            n = int.from_bytes(recv_exact(c, 4), "little")
            if n == 0: break
            data = recv_exact(c, n)
            reply = data if n <= 65536 else b"k"          # bulk: just acknowledge
            c.sendall(len(reply).to_bytes(4, "little") + reply)
    except ConnectionError:
        pass

def client(host, port):
    s = socket.create_connection((host, port), timeout=10); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    def rt(n):
        payload = bytes(n); t = time.perf_counter()
        s.sendall(n.to_bytes(4, "little") + payload)
        m = int.from_bytes(recv_exact(s, 4), "little"); recv_exact(s, m)
        return (time.perf_counter() - t) * 1e6
    for n, label in ((4, "token id 4 B"), (16384, "hidden 16 KB"), (49152, "window 48 KB")):
        for _ in range(50): rt(n)
        v = sorted(rt(n) for _ in range(1000))
        print(f"{label:14s} round trip  median {statistics.median(v):7.1f} us  p90 {v[900]:7.1f}  p99 {v[990]:7.1f}")
    n = 64 << 20; t = time.perf_counter(); rt(n); dt = time.perf_counter() - t
    print(f"bulk 64 MiB    {n / dt / 1e6:7.1f} MB/s")
    s.sendall((0).to_bytes(4, "little"))

if __name__ == "__main__":
    if sys.argv[1] == "serve": serve(int(sys.argv[2]))
    else: client(sys.argv[1], int(sys.argv[2]))
