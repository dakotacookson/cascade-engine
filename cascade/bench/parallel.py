#!/usr/bin/env python3
"""cascade bench: several requests at once. Reports per-request and total generation speed.

usage: parallel.py LABEL SERVER_BIN PORT N_CLIENTS -- <server flags...>   (pass --parallel N in the flags)
"""
import json, os, pathlib, subprocess, sys, threading, time, urllib.request

label, server, port, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
flags = sys.argv[sys.argv.index("--") + 1:]
url = f"http://127.0.0.1:{port}"
n_gen = int(os.environ.get("BENCH_TOKENS", "400"))
PROMPTS = [
    "Write a Python class implementing an LRU cache with get, put and a capacity limit, plus five pytest tests.",
    "Write a short story (about 300 words) about a lighthouse keeper who finds a message in a bottle.",
    "Explain how a CPU branch predictor works, with an example in C.",
    "Write a bash script that backs up a directory to a dated tar.gz and keeps the last 7 backups.",
]

def post(body, timeout=900):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

logdir = pathlib.Path(os.environ.get("CASCADE_LOG_DIR", os.path.expanduser("~/cascade-logs")))
logdir.mkdir(parents=True, exist_ok=True)
log = open(logdir / f"server-{label}-{time.strftime('%Y%m%d-%H%M%S')}.log", "w")
p = subprocess.Popen([server, "--host", "127.0.0.1", "--port", str(port)] + flags, stdout=log, stderr=subprocess.STDOUT)
try:
    t0 = time.time()
    while True:
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        if p.poll() is not None:
            sys.exit(f"[{label}] server exited with code {p.returncode} while loading, see {log.name}")
        time.sleep(2)
    print(f"[{label}] loaded in {time.time() - t0:.0f} s", flush=True)
    post({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8})
    for rnd in range(2):
        out = [None] * n
        def worker(i):
            try:
                out[i] = post({"messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}], "max_tokens": n_gen,
                               "temperature": 0, "cache_prompt": False})
            except Exception as e:
                out[i] = {"error": str(e)}
        th = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        t1 = time.time()
        [t.start() for t in th]
        [t.join() for t in th]
        wall = time.time() - t1
        total = 0
        for i, r in enumerate(out):
            if "error" in r:
                print(f"[{label}] round {rnd+1} client {i}: ERROR {r['error'][:200]}", flush=True)
                continue
            t = r.get("timings", {})
            total += t.get("predicted_n", 0)
            print(f"[{label}] round {rnd+1} client {i}: gen {t.get('predicted_n')} tok @ {t.get('predicted_per_second', 0):.1f} t/s "
                  f"| draft {t.get('draft_n_accepted')}/{t.get('draft_n')}", flush=True)
        print(f"[{label}] round {rnd+1} TOTAL {total} tok in {wall:.1f} s = {total / wall:.1f} t/s across {n} clients", flush=True)
finally:
    p.terminate()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
    log.close()
    print(f"[{label}] server log: {log.name}")
