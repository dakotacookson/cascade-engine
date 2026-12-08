#!/bin/bash
# send one test to the running engine, log nvidia-smi during it, print its result lines
# usage: test.sh name=X split=16,27 ctx=16384 ref=1 pipe=1 n=32 prompt=/tmp/p-long.txt
set -u
FIFO=/tmp/cascade-engine.fifo
LOG=~/cascade-logs/engine-current.log
NAME=$(printf '%s\n' "$@" | sed -n 's/^name=//p'); NAME=${NAME:-t$(date +%H%M%S)}
grep -q "cascade: READY" $LOG || { echo "engine not ready yet (see $LOG)"; exit 1; }
pgrep -f "^build/bin/llama-cascade-run" > /dev/null || { echo "engine is not running (see $LOG)"; exit 1; }
START=$(wc -l < $LOG)
GPU=~/cascade-logs/gpu-$NAME-$(date +%H%M%S).csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,noheader,nounits -lms 100 > $GPU &
MON=$!
echo "name=$NAME $*" | sed "s/ name=$NAME//" | timeout 10 tee $FIFO > /dev/null || { kill $MON; echo "could not send the test to the engine"; exit 1; }
until tail -n +$START $LOG | grep -q "TEST-DONE $NAME "; do
  sleep 2
  pgrep -f "llama-cascade-run" > /dev/null || { kill $MON; echo "ENGINE DIED, see $LOG"; tail -5 $LOG; exit 1; }
done
kill $MON
tail -n +$START $LOG | grep -E "^cascade: |--- output|^---|E .*(fail|memory)|ASSERT" | grep -v "stage [0-9]* = " | cut -c1-200
echo "gpu samples: $GPU"
