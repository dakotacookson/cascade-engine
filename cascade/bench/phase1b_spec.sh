#!/bin/bash
# Phase 1b, step 1: smarter drafting with stock llama.cpp flags, no code.
#  - adaptive depth: up to 4 MTP drafts, stop when the drafter's confidence drops below p-min
#  - prompt lookup first (ngram-mod copies from the prompt/history when text repeats), MTP otherwise
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
MTP=(--spec-draft-ngl 99)
run() { python3 -I cascade/bench/baseline.py "$BOX-$1" "$BIN" 47400 -- "${COMMON[@]}" "${@:2}"; }
run mtp4-p50      --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.50 "${MTP[@]}"
run mtp4-p70      --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.70 "${MTP[@]}"
run mtp4-p85      --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.85 "${MTP[@]}"
run ngram-mtp4-p70 --spec-type ngram-mod,draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.70 "${MTP[@]}"
echo PHASE1B-DONE
