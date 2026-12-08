#!/usr/bin/env python3
# Checks for llama-cascade-server: prompt cache exactness (temp 0), streaming, timings at temp 1.
# usage: serve-test.py [port]
import json
import sys
import time
import urllib.request
from typing import Any

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 47400
URL = f"http://127.0.0.1:{PORT}"


def post(body, stream=False) -> Any:
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        if not stream:
            return json.loads(r.read())
        chunks = []
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                chunks.append(json.loads(line[6:]))
        return chunks


def wait_ready():
    t0 = time.time()
    while time.time() - t0 < 1200:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    sys.exit("server not ready after 20 minutes")


def chat(msgs, temp=0.0, n=96, **kw):
    body = {"messages": msgs, "temperature": temp, "max_tokens": n, "seed": 7}
    body.update(kw)
    r = post(body)
    t = r["timings"]
    m = r["choices"][0]["message"]
    print(f"  prompt {t['prompt_n'] + t['cache_n']} ({t['cache_n']} cached) {t['prompt_per_second']:.0f} t/s, gen {t['predicted_n']} at {t['predicted_per_second']:.1f} t/s, drafts {t['draft_n_accepted']}/{t['draft_n']}, finish {r['choices'][0]['finish_reason']}")
    return m, r


fails = 0


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name)
    fails += 0 if ok else 1


wait_ready()
code = open("/tmp/p-code.txt").read()
a = [{"role": "user", "content": code}]

print("A: first request")
m1, _ = chat(a)
print("A again: regenerate, served from the checkpoint before the last prompt token")
m2, r2 = chat(a)
check("regenerate identical", m1 == m2)
check("regenerate used the cache", r2["timings"]["cache_n"] > 0)

b = a + [{"role": "assistant", "content": m1.get("content", ""), "reasoning_content": m1.get("reasoning_content", "")}, {"role": "user", "content": "Now explain it in two sentences."}]
print("B: next turn, from the cache")
mb1, rb1 = chat(b)
check("next turn used the cache", rb1["timings"]["cache_n"] > 0)
print("D: unrelated request (drops the cache)")
chat([{"role": "user", "content": "Say hi."}], n=16)
print("B again: from scratch")
mb2, rb2 = chat(b)
tb1 = (mb1.get("reasoning_content") or "") + "|" + (mb1.get("content") or "")
tb2 = (mb2.get("reasoning_content") or "") + "|" + (mb2.get("content") or "")
n_same = next((i for i, (x, y) in enumerate(zip(tb1, tb2)) if x != y), min(len(tb1), len(tb2)))
print(f"  cached and from-scratch replies agree on the first {n_same} of {max(len(tb1), len(tb2))} chars")
if mb1 != mb2:
    print(f"  cached:  {tb1[max(0, n_same - 40):n_same + 40]!r}")
    print(f"  scratch: {tb2[max(0, n_same - 40):n_same + 40]!r}")
check("next turn same with and without cache (a late difference can be float order from other prefill chunks)", mb1 == mb2)

print("stream")
ch = post({"messages": [{"role": "user", "content": "Count from 1 to 5."}], "temperature": 0, "max_tokens": 200, "stream": True, "stream_options": {"include_usage": True}}, stream=True)
text = "".join(c["choices"][0]["delta"].get("content") or "" for c in ch if c.get("choices"))
reas = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in ch if c.get("choices"))
check("stream has content", len(text) > 0)
check("stream ends with usage and timings", "usage" in ch[-1] and "timings" in ch[-1])
print(f"  content {text[:80]!r} | reasoning {len(reas)} chars")

print("speed at temp 1, top-p 0.95, top-k 20")
for name, p in [("code", "/tmp/p-code.txt"), ("prose", "/tmp/p-prose.txt")]:
    print(f" {name}")
    chat([{"role": "user", "content": open(p).read()}], temp=1.0, n=512, top_p=0.95, top_k=20)

print("DONE, fails:", fails)
sys.exit(1 if fails else 0)
