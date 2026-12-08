#!/bin/bash
# Phase 2 overlap check: does a 3-token step run faster as three 1-token ubatches flowing through the cards at the
# same time (pipeline parallel, CASCADE_PP=1) than as one 3-token ubatch? Timing only, no output check.
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
M=$(for i in "${!COMMON[@]}"; do [ "${COMMON[$i]}" = "-m" ] && echo "${COMMON[$((i+1))]}"; done)
B=(build/bin/llama-bench -m "$M" -ngl 99 -sm layer -fa 1 -ctk q8_0 -ctv q8_0 -lm none -lzm off -ot per_layer_token_embd=CPU -t 8 -r 20 -n 0 -o md)
echo "== stock (cards one after another)"
"${B[@]}" -p 1,3,6 -ub 1,3,6
echo "== CASCADE_PP=1 (pieces overlap across cards)"
CASCADE_PP=1 "${B[@]}" -p 1,3,6 -ub 1,3,6
echo OVERLAP-DONE
