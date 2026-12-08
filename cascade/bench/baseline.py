#!/usr/bin/env python3
"""cascade bench: start llama-server with a given flag set, run fixed prompts, print speed and MTP acceptance.
usage: baseline.py LABEL SERVER_BIN PORT -- <server flags...>"""
import json, os, subprocess, sys, time, urllib.request, pathlib

label, server, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
flags = sys.argv[sys.argv.index("--") + 1:]
url = f"http://127.0.0.1:{port}"

src = pathlib.Path(os.path.expanduser("~/cascade-engine/src/llama-context.cpp")).read_text()
PROMPTS = {
    "code":  "Write a Python class implementing an LRU cache with get, put and a capacity limit, plus five pytest tests.",
    "prose": "Write a short story (about 300 words) about a lighthouse keeper who finds a message in a bottle.",
    "edit":  "Rename every variable called `pipeline_parallel` to `pp_enabled` in this code and return the full edited code:\n\n"
             + src[src.find("bool pipeline_parallel ="):][:2500],
    "long32k": "Summarize what this C++ file does in five bullet points.\n\n" + src[:110000],
}

def post(path, body, timeout=900):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r)

logdir = pathlib.Path(os.environ.get("CASCADE_LOG_DIR", os.path.expanduser("~/cascade-logs"))); logdir.mkdir(parents=True, exist_ok=True)
log = open(logdir / f"server-{label}-{time.strftime('%Y%m%d-%H%M%S')}.log", "w")
p = subprocess.Popen([server, "--host", "127.0.0.1", "--port", str(port)] + flags, stdout=log, stderr=subprocess.STDOUT)
try:
    t0 = time.time()
    while True:
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200: break
        except Exception: pass
        if p.poll() is not None: sys.exit(f"server exited, see {log.name}")
        if time.time() - t0 > 600: sys.exit("server did not come up")
        time.sleep(2)
    print(f"[{label}] loaded in {time.time() - t0:.0f} s")
    post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8})   # warm-up
    for name, prompt in PROMPTS.items():
        rows = []
        for run in range(2 if name != "long32k" else 1):
            r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}],
                                              "max_tokens": 400, "seed": 1000 + run, "cache_prompt": False})
            t = r.get("timings", {})
            rows.append(t)
            dn, da = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
            print(f"[{label}] {name:8s} prompt {t.get('prompt_n',0):6d} tok @ {t.get('prompt_per_second',0):8.1f} t/s | "
                  f"gen {t.get('predicted_n',0):4d} tok @ {t.get('predicted_per_second',0):6.1f} t/s | "
                  f"draft {da}/{dn} accepted ({100*da/dn if dn else 0:.0f}%)", flush=True)
finally:
    p.terminate(); p.wait(timeout=60)
    log.close()
    # the server logs MTP acceptance per draft position when a slot finishes
    for line in open(log.name, errors="replace"):
        if "draft acceptance" in line or "acc per pos" in line:
            print(f"[{label}] {line.strip()[-160:]}")
    print(f"[{label}] full server log: {log.name}")
