#!/bin/bash
# Phase 0 baseline on aibox3: Mix-33G from the NAS, engram table in RAM, 3 cards layer split.
set -u
cd ~/cascade-engine
M=/mnt/cassiel_cifs/llm-models/Qwen4-35B-A3B-abliterated/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
BIN=build/bin/llama-server
COMMON=(-m "$M" -ngl 99 --split-mode layer --tensor-split 4,7,4 --fit off --parallel 1 --threads 8
        --batch-size 1024 --ubatch-size 1024 -v --log-timestamps --log-prefix --backend-sampling
        --override-tensor per_layer_token_embd=CPU --load-mode none --reasoning-effort low
        --temp 1 --top-p 0.95 --top-k 20 --min-p 0 --ctx-size 131072 --flash-attn on --jinja
        --cache-type-k q8_0 --cache-type-v q8_0)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
python3 -I cascade/bench/baseline.py aibox3-nomtp $BIN 47400 -- "${COMMON[@]}"
python3 -I cascade/bench/baseline.py aibox3-mtp2  $BIN 47400 -- "${COMMON[@]}" --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99
python3 -I cascade/bench/baseline.py aibox3-mtp3  $BIN 47400 -- "${COMMON[@]}" --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-ngl 99
echo BASELINE-DONE
