#!/bin/bash
# Phase 2 planner input: cards run one after the other per token, so step time ~ sum(layers_i / bandwidth_i).
# The 3080 Ti (864 GB/s) is 2.5x a 3060 (342 GB/s): give it as many layers as fit. Stock split is 14/14/14.
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
MTP=(--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99)
for ts in 17,13,12 18,12,12 19,12,11; do
  python3 -I cascade/bench/baseline.py "$BOX-g-mtp2-ts${ts//,/-}" "$BIN" 47400 -- "${COMMON[@]}" "${MTP[@]}" --tensor-split $ts \
    || echo "[$BOX-g-mtp2-ts$ts] FAILED (likely out of memory)"
done
python3 -I cascade/tools/compare_results.py $(ls -t ~/cascade-logs/results-$BOX-g-mtp2-2*.json | head -1) $(ls -t ~/cascade-logs/results-$BOX-g-mtp2-ts*.json 2>/dev/null | head -3 | tac)
echo SPLIT-DONE
