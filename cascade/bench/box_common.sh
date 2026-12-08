#!/bin/bash
# Per-box llama-server flags for Mix-33G, shared by every cascade bench script. Source it; it sets BIN and COMMON.
# aibox1: farm config (local disk, 3080 Ti + 2x 3060) but --load-mode none: with mmap the engram rows page-fault from disk (PLAN.md 1d).  aibox3: NAS model, engram in RAM, 2060S + P100 + 2060.
# --lazy-mode off keeps the 10.7 GiB engram table in RAM; the default reads its rows from disk (or the NAS) per token (PLAN.md 1e).
# KV cache q8_0 by default (the long-context kernels have q8 fast paths); CASCADE_KV=q4_0 saves memory but decodes slower.
# Both at 131072 context: at 262144 the MTP draft layer runs card 2 of aibox1 out of memory (see PLAN.md 1c).
BIN=build/bin/llama-server
SHARED=(-ngl 99 --split-mode layer --parallel 1 --threads 8 --batch-size 1024 --ubatch-size 1024
        -v --log-timestamps --log-prefix --backend-sampling --override-tensor per_layer_token_embd=CPU
        --reasoning-effort low --temp 1 --top-p 0.95 --top-k 20 --min-p 0 --ctx-size 262144
        --flash-attn on --jinja --cache-type-k ${CASCADE_KV:-q8_0} --cache-type-v ${CASCADE_KV:-q8_0} --lazy-mode off)
case "$(hostname)" in
  aibox3)
    COMMON=(-m /mnt/cassiel_cifs/llm-models/Qwen4-35B-A3B-abliterated/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
            --tensor-split 4,7,4 --fit off --load-mode none "${SHARED[@]}")
    export CUDA_DEVICE_ORDER=PCI_BUS_ID ;;
  *)
    COMMON=(-m /home/zazi/llama-models/Qwen4-35B-A3B-abliterated-Mix-33G.gguf --cpu-mask 0xff
            --load-mode none "${SHARED[@]}")
    export CUDA_VISIBLE_DEVICES=GPU-53577771-2d41-b94d-1d61-94c4be7064bb,GPU-58116a8e-c92f-827f-b0a2-d18d0eeb053f,GPU-d1a5aae5-d7c5-80df-183b-abd70f8e9a60
    export GGML_CUDA_P2P=1 ;;
esac
BOX="$(hostname)"
