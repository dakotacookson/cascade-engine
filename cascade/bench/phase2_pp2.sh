#!/bin/bash
# Phase 2 step 1b: is the text change from pipeline parallelism or from ubatch 256? Same ubatch (1024) both ways.
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
MTP=(--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99)
CASCADE_PP=1 python3 -I cascade/bench/baseline.py "$BOX-g-mtp2-pp1024" "$BIN" 47400 -- "${COMMON[@]}" "${MTP[@]}"
python3 -I cascade/tools/compare_results.py $(ls -t ~/cascade-logs/results-$BOX-g-mtp2-2*.json | head -1) $(ls -t ~/cascade-logs/results-$BOX-g-mtp2-pp1024-*.json | head -1)
echo PP2-DONE
