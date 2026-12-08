#!/usr/bin/env python3
"""cascade bench: start llama-server with a flag set, run fixed prompts, report speed and MTP acceptance.

usage: baseline.py LABEL SERVER_BIN PORT -- <server flags...>

env:
  BENCH_TEMP   sampling temperature sent with each request (default 0 = greedy: every config writes the same
               text, so only speed differs, and the text hash doubles as an output check)
  BENCH_RUNS   runs per prompt (default 3; the long prompt runs once)
  BENCH_TOKENS tokens to generate per run (default 400)
  CASCADE_LOG_DIR  where server logs and results go (default ~/cascade-logs)

Prints one line per run, then a summary per prompt (median, min, max), and writes
<log dir>/results-<label>-<time>.json with every number and the hash of each output.
"""
import hashlib, json, os, pathlib, statistics, subprocess, sys, time, urllib.request

label, server, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
flags = sys.argv[sys.argv.index("--") + 1:]
url = f"http://127.0.0.1:{port}"
temp = float(os.environ.get("BENCH_TEMP", "0"))
runs = int(os.environ.get("BENCH_RUNS", "3"))
n_gen = int(os.environ.get("BENCH_TOKENS", "400"))
stamp = time.strftime("%Y%m%d-%H%M%S")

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
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def host_state():
    load = os.getloadavg()[0]
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        mem[k] = int(v.split()[0]) // 1024
    return {"load1": round(load, 2), "mem_avail_mib": mem.get("MemAvailable"), "swap_free_mib": mem.get("SwapFree")}

logdir = pathlib.Path(os.environ.get("CASCADE_LOG_DIR", os.path.expanduser("~/cascade-logs")))
logdir.mkdir(parents=True, exist_ok=True)
log = open(logdir / f"server-{label}-{stamp}.log", "w")
results = {"label": label, "flags": flags, "temp": temp, "runs": runs, "n_gen": n_gen, "host_before": host_state(), "prompts": {}}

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
        if time.time() - t0 > 900:
            sys.exit(f"[{label}] server did not come up in 900 s, see {log.name}")
        time.sleep(2)
    results["load_s"] = round(time.time() - t0)
    hs = host_state()
    print(f"[{label}] loaded in {results['load_s']} s | temp {temp} | {runs} runs | load avg {hs['load1']} | "
          f"RAM free {hs['mem_avail_mib']} MiB | swap free {hs['swap_free_mib']} MiB", flush=True)
    post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8})   # warm-up

    for name, prompt in PROMPTS.items():
        rows = []
        for run in range(runs if name != "long32k" else 1):
            r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}], "max_tokens": n_gen,
                                              "temperature": temp, "seed": 1000 + run, "cache_prompt": False})
            t = r.get("timings", {})
            text = r["choices"][0]["message"].get("content") or ""
            text += r["choices"][0]["message"].get("reasoning_content") or ""
            row = {"gen_tps": t.get("predicted_per_second", 0), "prompt_tps": t.get("prompt_per_second", 0),
                   "prompt_n": t.get("prompt_n", 0), "gen_n": t.get("predicted_n", 0),
                   "draft_n": t.get("draft_n", 0), "draft_acc": t.get("draft_n_accepted", 0),
                   "hash": hashlib.sha256(text.encode()).hexdigest()[:12], "load1": round(os.getloadavg()[0], 2)}
            rows.append(row)
            acc = 100 * row["draft_acc"] / row["draft_n"] if row["draft_n"] else 0
            print(f"[{label}] {name:8s} run {run+1}: prompt {row['prompt_n']:6d} tok @ {row['prompt_tps']:7.1f} t/s | "
                  f"gen {row['gen_n']:4d} tok @ {row['gen_tps']:6.1f} t/s | draft {row['draft_acc']}/{row['draft_n']} "
                  f"({acc:.0f}%) | text {row['hash']} | load {row['load1']}", flush=True)
        results["prompts"][name] = rows
        g = [x["gen_tps"] for x in rows]
        hashes = {x["hash"] for x in rows}
        note = "" if temp > 0 or len(hashes) == 1 else f"  !! {len(hashes)} different texts at temperature 0"
        print(f"[{label}] {name:8s} SUMMARY gen median {statistics.median(g):6.1f} t/s (min {min(g):.1f}, max {max(g):.1f})"
              f" | prompt median {statistics.median(x['prompt_tps'] for x in rows):.1f} t/s{note}", flush=True)
finally:
    p.terminate()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
    log.close()
    results["host_after"] = host_state()
    out = logdir / f"results-{label}-{stamp}.json"
    out.write_text(json.dumps(results, indent=1))
    for line in open(log.name, errors="replace"):
        if "acc per pos" in line:
            print(f"[{label}] {line.strip()[-120:]}")
    print(f"[{label}] results: {out}\n[{label}] server log: {log.name}")
