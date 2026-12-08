#!/bin/bash
# Phase 2 step 2: several requests at once (cars on the track). --parallel N replaces --parallel 1 from COMMON.
set -u
cd ~/cascade-engine
source cascade/bench/box_common.sh
MTP=(--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99)
for n in 1 2 3; do
  ARGS=("${COMMON[@]}"); for i in "${!ARGS[@]}"; do [ "${ARGS[$i]}" = "--parallel" ] && ARGS[$((i+1))]=$n; done
  python3 -I cascade/bench/parallel.py "$BOX-par$n-mtp2" "$BIN" 47400 $n -- "${ARGS[@]}" "${MTP[@]}" --ctx-size $((32768*n))
  python3 -I cascade/bench/parallel.py "$BOX-par$n-nomtp" "$BIN" 47400 $n -- "${ARGS[@]}" --ctx-size $((32768*n))
done
echo PAR-DONE
