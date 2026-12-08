#!/bin/bash
# one profiling run: every GPU kernel during plain decode (one token per step), grouped by card and op
# usage: profile.sh NAME [split] [n_tokens] [prompt_file] [ctx]   (a deep prompt profiles decode at that depth)
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
NAME=${1:-prof}; SPLIT=${2:-15,28}; N=${3:-48}; PROMPT=${4:-/tmp/p-code.txt}; CTX=${5:-16384}
M=$(for i in "${!COMMON[@]}"; do [ "${COMMON[$i]}" = "-m" ] && echo "${COMMON[$((i+1))]}"; done)
OUT=~/cascade-logs/$NAME
CASCADE_SPLIT=$SPLIT CASCADE_PLE_HOST=1 /usr/local/cuda/bin/nsys profile -t cuda --cuda-graph-trace=node --force-overwrite true -o $OUT \
  build/bin/llama-cascade-run -m "$M" -ngl 99 -sm layer -t 8 -b 1024 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 --lazy-mode off --load-mode none \
  -ot per_layer_token_embd=CPU --cpu-mask 0xff -ts 15,13,14 -c $CTX -n $N -f $PROMPT > $OUT.log 2>&1
echo "nsys exit $?"
/usr/local/cuda/bin/nsys stats -r cuda_gpu_trace --format csv -o $OUT --force-export=true $OUT.nsys-rep > /dev/null 2>&1
ls -la $OUT* | cut -c30-
