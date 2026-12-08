#!/bin/bash
# aibox3: nsys kernel time per GPU for llama-cascade-server, one window in decode (code prompt, requests back to back)
# and one in prefill (distinct 30K prompts). Stops at 80 C on the P100. usage: [TS=3,7,5] aibox3-prof.sh
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
L=~/cascade-logs
NSYS=~/nsight/target-linux-x64/nsys
TAG=$(date +%Y%m%d-%H%M%S)
SPEC=(--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99 --presence-penalty 0 --repeat-penalty 1.0)
TS=${TS:-3,8,4}
p100_temp() { nvidia-smi --query-gpu=name,temperature.gpu --format=csv,noheader,nounits | awk -F', ' '/P100/{print $2}'; }
( while true; do t=$(p100_temp); if [ "${t:-0}" -ge 80 ]; then echo "!!! P100 at $t C: stopping"; pkill -f -- "--port 4741[2]"; exit 0; fi; sleep 2; done ) &
DOG=$!
trap 'kill $DOG 2>/dev/null' EXIT
cool() { local t; t=$(p100_temp); while [ "${t:-0}" -ge 50 ]; do sleep 20; t=$(p100_temp); done; echo "P100 at $t C"; }
prof() { # name delay load-kind
  local name=$1 delay=$2 kind=$3
  cool
  echo "===== $name: window at ${delay}s for 10s, split $TS"
  nohup $NSYS profile -t cuda -s none --cpuctxsw=none --cuda-graph-trace=node --delay=$delay --duration=10 \
    -o $L/nsys-aibox3-$name-$TAG --force-overwrite=true \
    build/bin/llama-cascade-server "${COMMON[@]}" "${SPEC[@]}" --tensor-split $TS --ctx-size 262144 \
    --host 127.0.0.1 --port 47412 > $L/server-aibox3-prof-$name-$TAG.log 2>&1 &
  local pid=$!
  python3 - $kind <<'PY'
import json, sys, time, urllib.request
kind = sys.argv[1]
url = "http://127.0.0.1:47412"
t0 = time.time()
while True:
    try:
        if urllib.request.urlopen(url + "/health", timeout=5).status == 200:
            break
    except Exception:
        pass
    if time.time() - t0 > 1800:
        sys.exit("not ready")
    time.sleep(2)
print(f"ready after {time.time() - t0:.0f} s of polling", flush=True)
base = open("/tmp/p-code.txt" if kind == "decode" else "/tmp/p-long.txt").read()
end = time.time() + 150
i = 0
while time.time() < end:
    msg = base if kind == "decode" else f"Note {i}: " + base   # a new first token, so no cache reuse
    body = {"messages": [{"role": "user", "content": msg}], "temperature": 1.0, "top_p": 0.95, "top_k": 20,
            "max_tokens": 1024 if kind == "decode" else 16, "seed": i}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=600).read())
        t = r["timings"]
        print(f"  req {i}: prompt {t['prompt_n']} at {t['prompt_per_second']:.0f} t/s, gen {t['predicted_n']} at {t['predicted_per_second']:.1f} t/s", flush=True)
    except Exception as e:
        print(f"  req {i} failed: {e}")
        break
    i += 1
PY
  kill -TERM $pid 2>/dev/null; sleep 20; pkill -KILL -f -- "--port 47412" 2>/dev/null; sleep 5
  $NSYS stats --report cuda_gpu_trace --format csv -o $L/nsys-aibox3-$name-$TAG $L/nsys-aibox3-$name-$TAG.nsys-rep > /dev/null 2>&1
  python3 - $L/nsys-aibox3-$name-${TAG}_cuda_gpu_trace.csv <<'PY'
import csv, sys, collections
rows = list(csv.DictReader(open(sys.argv[1])))
by = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0]))
for r in rows:
    if not r.get("Grid X"):   # memcpy/memset rows have no grid
        continue
    dev = r.get("Device", "?")
    k = r["Name"][:100]
    by[dev][k][0] += float(r["Duration (ns)"])
    by[dev][k][1] += 1
for dev in sorted(by):
    tot = sum(v[0] for v in by[dev].values())
    print(f"  --- {dev}: {tot/1e6:.1f} ms of kernels in the window, {sum(v[1] for v in by[dev].values())} launches")
    for k, v in sorted(by[dev].items(), key=lambda x: -x[1][0])[:14]:
        print(f"    {100*v[0]/tot:5.1f}%  {v[0]/1e6:8.1f} ms  {v[1]:7d}x  {k}")
PY
}
prof decode 330 decode
prof prefill 310 prefill
echo AIBOX3-PROF-DONE
