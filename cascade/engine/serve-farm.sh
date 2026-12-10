#!/bin/bash
# start llama-cascade-server with the farm's llama-server flags for Mix-33G; extra args are appended
# usage: serve-farm.sh PORT [args...]   log: ~/cascade-logs/server-current.log
# the split 15,13,14 was the server's built-in default for these 3 cards with a q8_0 K/V cache (17,13,12 for q4_0)
cd "$(dirname "$0")/../.."
PORT="${1:-47400}"; shift
LOG=~/cascade-logs/server-$(date +%Y%m%d-%H%M%S).log
ln -sf "$LOG" ~/cascade-logs/server-current.log
GGML_CUDA_P2P=1 nohup build/bin/llama-cascade-server \
  -m /home/zazi/llama-models/Qwen4-35B-A3B-abliterated-Mix-33G.gguf \
  -ngl 99 --split-mode layer --parallel 1 --threads 8 --cpu-mask 0xff \
  --batch-size 1024 --ubatch-size 1024 -v --log-timestamps --log-prefix \
  --backend-sampling --load-mode none --lazy-mode off --reasoning-effort low \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99 \
  --temp 1 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0 \
  --ctx-size 262144 --flash-attn on --jinja --cache-type-k q8_0 --cache-type-v q8_0 \
  --override-tensor per_layer_token_embd=CPU \
  --device "CUDA0,CUDA1,CUDA2" --tensor-split 15,13,14 --host 127.0.0.1 --port "$PORT" "$@" > "$LOG" 2>&1 &
echo "server pid $! log $LOG"
