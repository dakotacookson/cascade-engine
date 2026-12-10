#!/bin/bash
# Phase 0 baseline on aibox1: the farm's own config for Mix-33G (3080 Ti + 2x 3060), local disk.
set -u
cd ~/cascade-engine
BIN=build/bin/llama-server
COMMON=(-m ${MODEL:-$HOME/models/Qwen4-35B-A3B-abliterated-Mix-33G.gguf} -ngl 99 --split-mode layer --parallel 1
        --threads 8 --cpu-mask 0xff --batch-size 1024 --ubatch-size 1024 -v --log-timestamps --log-prefix
        --backend-sampling --override-tensor per_layer_token_embd=CPU --load-mode mmap --lazy-mode on
        --reasoning-effort low --temp 1 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1
        --ctx-size 131072 --flash-attn on --jinja --cache-type-k q8_0 --cache-type-v q8_0)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}
export GGML_CUDA_P2P=1
# (no-MTP measured at 262144 ctx: see first run) python3 -I cascade/bench/baseline.py aibox1-nomtp $BIN 47400 -- "${COMMON[@]}"
python3 -I cascade/bench/baseline.py aibox1-mtp2  $BIN 47400 -- "${COMMON[@]}" --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99
python3 -I cascade/bench/baseline.py aibox1-mtp3  $BIN 47400 -- "${COMMON[@]}" --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-ngl 99
echo BASELINE-DONE
