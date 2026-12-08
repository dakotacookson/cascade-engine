#!/bin/bash
# aibox3: stock llama-server (the aibox1 baseline commit) vs llama-cascade-server, same box flags, MTP 2, temp 1.
# Logs every GPU's temperature, SM clock and throttle reasons each second; waits for the P100 to cool between runs.
# usage: cascade/bench/aibox3-h2h.sh [ctx]      (default 262144; 131072 skips the 240K prompt)
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
CTX=${1:-262144}
L=~/cascade-logs
STOCK=~/llama.cpp-33682/build/bin/llama-server
TAG=$(date +%Y%m%d-%H%M%S)
SPEC=(--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99 --presence-penalty 0 --repeat-penalty 1.0)
[ "$CTX" -lt 250000 ] && export BENCH_SKIP=240K

nvidia-smi --query-gpu=timestamp,index,name,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active \
  --format=csv,noheader -l 1 > $L/thermal-aibox3-$TAG.csv &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

p100_temp() { nvidia-smi --query-gpu=name,temperature.gpu --format=csv,noheader,nounits | awk -F', ' '/P100/{print $2}'; }
cool() {
  local t; t=$(p100_temp)
  while [ "${t:-0}" -ge 70 ]; do echo "P100 at ${t} C, cooling"; sleep 20; t=$(p100_temp); done
  echo "P100 at ${t} C"
}
serve() { # label binary port [extra args]
  local label=$1 bin=$2 port=$3; shift 3
  local log=$L/server-aibox3-$label-$TAG.log
  cool
  echo "===== $label: $bin ctx $CTX"
  nohup "$bin" "${COMMON[@]}" "${SPEC[@]}" --ctx-size $CTX --host 127.0.0.1 --port $port "$@" > $log 2>&1 &
  PID=$!
  timeout 7200 python3 cascade/bench/bench-server.py $port aibox3-$label-$TAG || echo "BENCH FAILED: $label (see $log)"
  grep -E "CUDA error|out of memory|failed to allocate" $log | head -3
}
stop() { kill -TERM $PID 2>/dev/null; sleep 15; kill -KILL $PID 2>/dev/null; sleep 5; }

serve stock "$STOCK" 47411; stop
serve cascade build/bin/llama-cascade-server 47410
cool
timeout 3000 python3 cascade/engine/serve-test.py 47410 || echo "SERVER CHECKS FAILED"
stop
echo "max temperature per GPU, and seconds with any throttle reason other than idle:"
awk -F', ' '{n=$3; t=$4+0; if (t>mx[n]) mx[n]=t; if ($9 != "0x0000000000000000" && $9 != "0x0000000000000001") th[n]++} END{for (k in mx) printf "  %-28s max %d C, throttled %d s\n", k, mx[k], th[k]}' $L/thermal-aibox3-$TAG.csv
echo AIBOX3-H2H-DONE
