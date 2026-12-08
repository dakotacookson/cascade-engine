#!/bin/bash
# Phase 1b, round 2: prompt lookup ahead of MTP with the 0.50 confidence stop (best for code in round 1),
# then a traced MTP-2 run to find this box's slowest card.
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
run() { python3 -I cascade/bench/baseline.py "$BOX-$1" "$BIN" 47400 -- "${COMMON[@]}" "${@:2}"; }
run ngram-mtp4-p50 --spec-type ngram-mod,draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.50 --spec-draft-ngl 99
T=~/cascade-logs/trace-$BOX-mtp2.jsonl; rm -f "$T"
CASCADE_TRACE="$T" run mtp2-trace --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99
python3 -I cascade/tools/trace_summary.py "$T" --top 4
echo PHASE1B2-DONE
