#!/usr/bin/env python3
# sanity check: a small reasoning question through the chat API; prints the answer and whether it is right
# usage: sanity-reason.py PORT LABEL [prompt file]   (expects Ana $36, Ben $18, Cara $30)
import json, os, re, sys, time, urllib.request

LOG_DIR = os.environ.get("CASCADE_LOG_DIR", "cascade-logs")
os.makedirs(LOG_DIR, exist_ok=True)
PORT, LABEL = int(sys.argv[1]), sys.argv[2]
PROMPT = open(sys.argv[3] if len(sys.argv) > 3 else "/tmp/p-reason.txt").read()
URL = f"http://127.0.0.1:{PORT}"
t0 = time.time()
while time.time() - t0 < 1800:
    try:
        if urllib.request.urlopen(URL + "/health", timeout=5).status == 200:
            break
    except Exception:
        pass
    time.sleep(3)
for name, temp in [("greedy", 0.0), ("temp1", 1.0)]:
    body = {"messages": [{"role": "user", "content": PROMPT}], "temperature": temp, "top_p": 0.95, "top_k": 20,
            "max_tokens": 1024, "seed": 7}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    m = r["choices"][0]["message"]
    content = (m.get("content") or "").strip()
    reasoning = (m.get("reasoning_content") or "").strip()
    nums = {k: re.search(k + r"[^0-9$]*\$?\s*(\d+)", content.split("\n")[-1] if content else "") for k in ("Ana", "Ben", "Cara")}
    got = {k: (int(v.group(1)) if v else None) for k, v in nums.items()}
    ok = got == {"Ana": 36, "Ben": 18, "Cara": 30}
    print(f"===== {LABEL} {name}: {'CORRECT' if ok else 'WRONG/UNPARSED'} {got} | {r['timings']['predicted_n']} tokens, {r['timings']['predicted_per_second']:.1f} t/s")
    print(f"--- reasoning ({len(reasoning)} chars): {reasoning[:600]}{' ...' if len(reasoning) > 600 else ''}")
    print(f"--- answer:\n{content}\n")
    with open(f"{LOG_DIR}/sanity-{LABEL}-{name}.txt", "w") as f:
        f.write(reasoning + "\n=====\n" + content + "\n")
