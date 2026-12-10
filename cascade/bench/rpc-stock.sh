#!/bin/bash
# aibox1 stock llama-server (RPC build of the baseline commit) with layers 18-27 on aibox3's ggml-rpc-server,
# the same layer -> GPU placement as rpc-cascade.sh. usage: rpc-stock.sh [ctx] [port]
cd ~/cascade-engine
source cascade/bench/box_common.sh
CTX=${1:-32768}
PORT=${2:-47411}
SPEC=(--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99 --presence-penalty 0 --repeat-penalty 1.0)
exec ${STOCK_BIN:-llama-server} "${COMMON[@]}" "${SPEC[@]}" --rpc ${RPC_HOST:?set RPC_HOST to the second machine}:50052 \
  --device CUDA0,CUDA1,RPC0,RPC1,RPC2,CUDA2 --tensor-split 10,8,4,4,2,13 --ctx-size $CTX --host 127.0.0.1 --port $PORT
