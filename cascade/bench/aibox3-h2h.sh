#!/bin/bash
# aibox3: stock llama-server (the aibox1 baseline commit) vs llama-cascade-server, same box flags, MTP 2, temp 1.
# Logs every GPU's temperature, SM clock and throttle reasons each second; waits for the P100 to cool between runs.
# usage: [TS=3,8,4] cascade/bench/aibox3-h2h.sh [ctx]   (default 262144; 131072 skips the 240K prompt;
#        TS overrides the box tensor split for both servers; COOL is the P100 start temperature, default 70;
#        BENCH_SKIP=120K,240K skips prompts; SERVERS="stock cascade" and SFX=label suffix)
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
CTX=${1:-262144}
L=~/cascade-logs
STOCK=~/llama.cpp-33682/build/bin/llama-server
TAG=$(date +%Y%m%d-%H%M%S)
SPEC=(--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99 --presence-penalty 0 --repeat-penalty 1.0)
if [ -z "${BENCH_SKIP:-}" ]; then [ "$CTX" -lt 250000 ] && export BENCH_SKIP=240K; [ "$CTX" -lt 125000 ] && export BENCH_SKIP=120K,240K; fi

nvidia-smi --query-gpu=timestamp,index,name,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active \
  --format=csv,noheader -l 1 > $L/thermal-aibox3-$TAG.csv &
MON=$!

p100_temp() { nvidia-smi --query-gpu=name,temperature.gpu --format=csv,noheader,nounits | awk -F', ' '/P100/{print $2}'; }
# hard stop: the P100 at 80 C or more kills the running server and bench and ends the queue
ABORT=$L/aibox3-h2h-$TAG.abort
( while true; do
    t=$(p100_temp)
    if [ "${t:-0}" -ge 80 ]; then
      echo "!!! P100 at ${t} C: stopping the queue ($(date +%T))" | tee $ABORT
      pkill -f "cascade/bench/bench-server.py"; pkill -f "cascade/engine/serve-test.py"
      pkill -TERM -f -- "--port 4741[01]"; sleep 10   # only this queue's servers, never the farm's
      pkill -KILL -f -- "--port 4741[01]"
      exit 0
    fi
    sleep 2
  done ) &
DOG=$!
trap 'kill $MON $DOG 2>/dev/null' EXIT
aborted() { [ -f $ABORT ] && { echo "queue stopped: P100 reached 80 C"; exit 3; }; }
cool() {
  local t; t=$(p100_temp)
  while [ "${t:-0}" -ge "${COOL:-70}" ]; do echo "P100 at ${t} C, cooling"; sleep 20; t=$(p100_temp); done
  echo "P100 at ${t} C"
}
serve() { # label binary port [extra args]
  aborted
  local label=$1 bin=$2 port=$3; shift 3
  local log=$L/server-aibox3-$label-$TAG.log
  cool
  echo "===== $label: $bin ctx $CTX split ${TS:-box default}"
  local ts=(); [ -n "${TS:-}" ] && ts=(--tensor-split "$TS")
  nohup "$bin" "${COMMON[@]}" "${SPEC[@]}" "${ts[@]}" --ctx-size $CTX --host 127.0.0.1 --port $port "$@" > $log 2>&1 &
  PID=$!
  timeout 7200 python3 cascade/bench/bench-server.py $port aibox3-$label-$TAG || echo "BENCH FAILED: $label (see $log)"
  grep -E "CUDA error|out of memory|failed to allocate" $log | head -3
}
stop() { kill -TERM $PID 2>/dev/null; sleep 15; kill -KILL $PID 2>/dev/null; sleep 5; }

# after each bench: the reasoning sanity check and the server checks, on stock too as the control
checks() { # label port
  cool; aborted
  timeout 1800 python3 cascade/bench/sanity-reason.py $2 aibox3-$1-$TAG || echo "SANITY FAILED: $1"
  aborted
  timeout 3000 python3 cascade/engine/serve-test.py $2 || echo "SERVER CHECKS FAILED: $1"
}
# SERVERS picks which to run (default both); SFX is added to the cascade label, e.g. for an env A/B
for s in ${SERVERS:-stock cascade}; do
  if [ $s = stock ]; then serve stock "$STOCK" 47411; aborted; checks stock 47411
  else serve cascade${SFX:-} build/bin/llama-cascade-server 47410; aborted; checks cascade${SFX:-} 47410; fi
  stop; aborted
done
echo "max temperature per GPU, and seconds with any throttle reason other than idle:"
awk -F', ' '{n=$3; t=$4+0; if (t>mx[n]) mx[n]=t; if ($9 != "0x0000000000000000" && $9 != "0x0000000000000001") th[n]++} END{for (k in mx) printf "  %-28s max %d C, throttled %d s\n", k, mx[k], th[k]}' $L/thermal-aibox3-$TAG.csv
echo AIBOX3-H2H-DONE
