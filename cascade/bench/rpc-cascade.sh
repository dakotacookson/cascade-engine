#!/bin/bash
# aibox1 cascade server with stage 1 (layers [18, 28)) on aibox3's llama-cascade-stage (~/run-stage.sh there).
# usage: rpc-cascade.sh [ctx] [port]; CASCADE_NET_F16=1 sends the stream rows as f16 (not bit-exact)
cd ~/cascade-engine
source cascade/bench/box_common.sh
CTX=${1:-32768}
PORT=${2:-47410}
SPEC=(--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99 --presence-penalty 0 --repeat-penalty 1.0)
# the layers of the remote stage sit on the CPU unread: plain loading keeps the engram resident, the skip leaves them untouched
# REMOTE_RE: the layers stage 1 holds on aibox3 (18-27 by default; 18-30 with CASCADE_SPLIT=18,31 and run-stage-31.sh)
export CASCADE_SPLIT=${CASCADE_SPLIT:-18,28} CASCADE_REMOTE=1=${STAGE_HOST:?set STAGE_HOST to the second machine}:47500
REMOTE_RE=${REMOTE_RE:-'1[89]|2[0-7]'}
export CASCADE_SKIP_TENSORS="^blk\.($REMOTE_RE)\."
exec build/bin/llama-cascade-server "${COMMON[@]}" "${SPEC[@]}" --tensor-split 10,18,13 --load-mode none --no-host --no-repack \
  -ot "blk\.($REMOTE_RE)\.=CPU" ${CASCADE_OT_EXTRA:+-ot "$CASCADE_OT_EXTRA"} ${CASCADE_ARGS} --ctx-size $CTX --host 127.0.0.1 --port $PORT
