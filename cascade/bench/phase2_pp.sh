#!/bin/bash
# Phase 2 step 1: llama.cpp pipeline parallelism (several ubatches in flight across the cards) with the CPU engram
# table. It helps prompt reading; one-token decode is one ubatch and does not overlap. Greedy, so text must match.
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
MTP=(--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99)
python3 -I cascade/bench/baseline.py "$BOX-g-mtp2" "$BIN" 47400 -- "${COMMON[@]}" "${MTP[@]}"
CASCADE_PP=1 python3 -I cascade/bench/baseline.py "$BOX-g-mtp2-pp" "$BIN" 47400 -- "${COMMON[@]}" "${MTP[@]}" --ubatch-size 256
python3 -I cascade/tools/compare_results.py $(ls -t ~/cascade-logs/results-$BOX-g-mtp2-2*.json | head -1) $(ls -t ~/cascade-logs/results-$BOX-g-mtp2-pp-*.json | head -1)
echo PP-DONE
