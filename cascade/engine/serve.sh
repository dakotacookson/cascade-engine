#!/bin/bash
# start the cascade engine once with the model loaded; tests are sent with test.sh
# usage: serve.sh [-ts 16,11,15]   (layer-to-card layout; changing it needs a restart)
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
M=$(for i in "${!COMMON[@]}"; do [ "${COMMON[$i]}" = "-m" ] && echo "${COMMON[$((i+1))]}"; done)
FIFO=/tmp/cascade-engine.fifo
LOG=~/cascade-logs/engine-$(date +%Y%m%d-%H%M%S).log
[ -p $FIFO ] || mkfifo $FIFO
ln -sf "$LOG" ~/cascade-logs/engine-current.log
echo "engine log: $LOG"
CASCADE_SERVE=$FIFO GGML_CUDA_GRAPH_DEBUG=${GGML_CUDA_GRAPH_DEBUG:-1} nohup build/bin/llama-cascade-run -m "$M" -ngl 99 -sm layer -t 8 -b 1024 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 \
  --lazy-mode off --load-mode none -ot per_layer_token_embd=CPU --cpu-mask 0xff -c 262144 "$@" > "$LOG" 2>&1 < /dev/null &
echo "engine pid $!"
