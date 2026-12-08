#!/bin/bash
# Phase 1b, round 3 (engram resident): confidence-based depth, prompt lookup + MTP, and the same with
# CASCADE_SPEC_GATE, which skips prompt lookup while its recent acceptance is below the threshold.
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
run() { python3 -I cascade/bench/baseline.py "$BOX-$1" "$BIN" 47400 -- "${COMMON[@]}" "${@:2}"; }
SPEC=(--spec-draft-n-max 4 --spec-draft-p-min 0.50 --spec-draft-ngl 99)
run r3-mtp4-p50       --spec-type draft-mtp "${SPEC[@]}"
run r3-ngram-mtp4-p50 --spec-type ngram-mod,draft-mtp "${SPEC[@]}"
CASCADE_SPEC_GATE=0.3 run r3-ngram-mtp4-p50-gate --spec-type ngram-mod,draft-mtp "${SPEC[@]}"
echo PHASE1B3-DONE
