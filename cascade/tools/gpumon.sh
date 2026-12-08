#!/bin/bash
# sample every GPU every 100 ms while a command runs: gpumon.sh OUT.csv -- command...
# columns: time, gpu index, utilization %, memory used MiB, power W, SM clock MHz
OUT=$1; shift; [ "$1" = "--" ] && shift
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,noheader,nounits -lms 100 > "$OUT" &
MON=$!
"$@"; RC=$?
kill $MON 2>/dev/null
exit $RC
