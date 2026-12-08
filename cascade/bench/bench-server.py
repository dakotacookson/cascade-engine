#!/usr/bin/env python3
# Same benchmark for stock llama-server and llama-cascade-server: prefill and decode speed at several prompt sizes,
# and a second chat turn on the longest prompt (prompt cache). Sampling: temp 1, top-p 0.95, top-k 20.
# usage: bench-server.py PORT LABEL
import json
import os
import sys
import time
import urllib.request
from typing import Any

PORT, LABEL = int(sys.argv[1]), sys.argv[2]
URL = f"http://127.0.0.1:{PORT}"
S = "/tmp/claude-1000/s/493703539091/scratchpad"
TESTS = [
    ("code", "/tmp/p-code.txt", 512),
    ("prose", "/tmp/p-prose.txt", 512),
    ("30K", "/tmp/p-long.txt", 256),
    ("120K", f"{S}/p-120.txt", 256),
    ("240K", f"{S}/p-240.txt", 256),
]


def post(body) -> Any:
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.loads(r.read())


def wait_ready():
    t0 = time.time()
    while time.time() - t0 < 1800:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    sys.exit("server not ready")


def run(name, msgs, n):
    body = {"messages": msgs, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": n, "seed": 42}
    t0 = time.time()
    r = post(body)
    wall = time.time() - t0
    t = r["timings"]
    row = {
        "test": name,
        "prompt": t["prompt_n"] + t.get("cache_n", 0),
        "cached": t.get("cache_n", 0),
        "prefill_tps": round(t["prompt_per_second"], 1),
        "prefill_s": round(t["prompt_ms"] / 1000, 2),
        "gen": t["predicted_n"],
        "decode_tps": round(t["predicted_per_second"], 1),
        "draft": t.get("draft_n", 0),
        "draft_ok": t.get("draft_n_accepted", 0),
        "wall_s": round(wall, 1),
    }
    print(f"{LABEL:12s} {name:10s} prompt {row['prompt']:6d} (cached {row['cached']:6d}) prefill {row['prefill_tps']:7.1f} t/s {row['prefill_s']:6.1f} s | decode {row['gen']:4d} tok {row['decode_tps']:6.1f} t/s | drafts {row['draft_ok']}/{row['draft']} | wall {row['wall_s']} s", flush=True)
    return row, r["choices"][0]["message"]


wait_ready()
rows = []
last_msgs: Any = None
last_reply: Any = None
SKIP = set(os.environ.get("BENCH_SKIP", "").split(","))  # e.g. BENCH_SKIP=240K when the context is smaller
for name, path, n in TESTS:
    if name in SKIP:
        continue
    msgs = [{"role": "user", "content": open(path).read()}]
    row, reply = run(name, msgs, n)
    rows.append(row)
    last_msgs, last_reply = msgs, reply
turn2 = last_msgs + [{"role": "assistant", "content": last_reply.get("content") or "", "reasoning_content": last_reply.get("reasoning_content") or ""},
                     {"role": "user", "content": "Summarize that in three sentences."}]
row, _ = run(f"{rows[-1]['test']}-turn2", turn2, 256)
rows.append(row)
os.makedirs(os.path.expanduser("~/cascade-logs"), exist_ok=True)
with open(os.path.expanduser(f"~/cascade-logs/bench-{LABEL}.json"), "w") as f:
    json.dump(rows, f, indent=1)
print("BENCH-DONE", LABEL)
