#!/bin/bash
# Stock llama-server on the exact prompts the stage engine tests use: 262K ctx, parallel 1, greedy, MTP off/2/4.
# One server start per MTP setting; each prompt runs once after a short warmup request.
# usage: stock_compare.sh PROMPT_FILE...   (results in ~/cascade-logs/stock-compare.out)
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
PORT=47411
for N in 0 2 4; do
  SPEC=()
  [ "$N" -gt 0 ] && SPEC=(--spec-type draft-mtp --spec-draft-n-max $N --spec-draft-ngl 99)
  LOG=~/cascade-logs/stock-mtp$N-$(date +%H%M%S).log
  $BIN "${COMMON[@]}" "${SPEC[@]}" --port $PORT > $LOG 2>&1 &
  PID=$!
  until curl -sf localhost:$PORT/health > /dev/null; do sleep 5; kill -0 $PID 2>/dev/null || { echo "stock MTP $N: server died, see $LOG"; continue 2; }; done
  curl -s localhost:$PORT/completion -d '{"prompt":"Hello","n_predict":8,"temperature":0}' > /dev/null
  for P in "$@"; do
    python3 -I - "$P" $PORT $N <<'PY'
import json, sys, urllib.request
path, port, n = sys.argv[1], sys.argv[2], sys.argv[3]
body = json.dumps({"prompt": open(path).read(), "n_predict": 256, "temperature": 0, "top_k": 1, "cache_prompt": False}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/completion", body, {"Content-Type": "application/json"}), timeout=1800))
t = r["timings"]
acc = f", drafts accepted {t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)}" if int(n) else ""
print(f"STOCK mtp={n} {path.split('/')[-1]}: prompt {t['prompt_n']} tokens {t['prompt_per_second']:.1f} t/s, "
      f"generation {t['predicted_n']} tokens {t['predicted_per_second']:.1f} t/s{acc}", flush=True)
PY
  done
  kill $PID; wait $PID 2>/dev/null; sleep 5
done
echo STOCK-COMPARE-DONE
