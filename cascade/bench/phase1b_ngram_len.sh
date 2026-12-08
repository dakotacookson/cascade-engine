#!/bin/bash
# Phase 1b quick fix: shorter prompt-lookup drafts. ngram-mod drafts 48-64 tokens by default, and a missed long
# draft costs about two normal steps. Greedy bench (BENCH_TEMP=0) so every config must write the same text.
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
run() { python3 -I cascade/bench/baseline.py "$BOX-$1" "$BIN" 47400 -- "${COMMON[@]}" "${@:2}"; }
MTP=(--spec-draft-n-max 2 --spec-draft-ngl 99)
run g-mtp2               --spec-type draft-mtp "${MTP[@]}"
run g-ngram4-16-mtp2     --spec-type ngram-mod,draft-mtp --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 16 "${MTP[@]}"
run g-ngram8-32-mtp2     --spec-type ngram-mod,draft-mtp --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 32 "${MTP[@]}"
run g-ngram-default-mtp2 --spec-type ngram-mod,draft-mtp "${MTP[@]}"
python3 -I cascade/tools/compare_results.py $(ls -t ~/cascade-logs/results-$BOX-g-mtp2-*.json | head -1) \
    $(ls -t ~/cascade-logs/results-$BOX-g-ngram4-16-mtp2-*.json | head -1) \
    $(ls -t ~/cascade-logs/results-$BOX-g-ngram8-32-mtp2-*.json | head -1) \
    $(ls -t ~/cascade-logs/results-$BOX-g-ngram-default-mtp2-*.json | head -1)
echo NGRAMLEN-DONE
