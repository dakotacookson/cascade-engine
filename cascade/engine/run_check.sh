#!/bin/bash
# correctness: stage chain vs the normal full model, greedy. usage: run_check.sh CTX N_GEN [extra flags]
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
M=$(for i in "${!COMMON[@]}"; do [ "${COMMON[$i]}" = "-m" ] && echo "${COMMON[$((i+1))]}"; done)
CTX=${1:-16384}; NGEN=${2:-48}; shift 2 || true
P=/tmp/cascade-prompt.txt
printf '%s\n' "Write a Python class implementing an LRU cache with get, put and a capacity limit, plus five pytest tests." > $P
build/bin/llama-cascade-run -m "$M" -ngl 99 -sm layer -t 8 -b 1024 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 \
  --lazy-mode off --load-mode none -ot per_layer_token_embd=CPU --cpu-mask 0xff -c $CTX -n $NGEN -f $P "$@"
echo "EXIT $?"
