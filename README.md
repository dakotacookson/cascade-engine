<div align="center">

# Cascade Engine

### A near-full 256K context at 84 tokens/s, on three 12 GB gaming GPUs.

**1.7x faster decode. 2.6x faster prompt reading. 18x faster across two machines.**

A llama.cpp fork that serves Qwen4-35B-A3B at a long context on consumer hardware,
and drops straight into any `llama-server` setup.

</div>

---

## At a glance

```
~249K-token prompt, one box (aibox1), through the server

Decode (tokens/s)
  stock llama.cpp   #######################                    49.2
  Cascade           ########################################   84.4

Prompt reading (tokens/s)
  stock llama.cpp   ###############                            865
  Cascade           ########################################   2,238

30K-token prompt, two boxes (aibox1 + aibox3), 32K window

Prompt reading (tokens/s)
  stock RPC         ##                                         41    (12 min 12 s)
  Cascade           ########################################   754   (40 s)

Decode (tokens/s)
  stock RPC         ########                                   11.7
  Cascade           ########################################   60.5
```

- **Drop-in.** Same flags, same OpenAI-compatible API, same `/health` as `llama-server`. Change one path in your
  launcher and keep everything else.
- **One binary, three jobs.** Server by default, remote stage server with `--cascade-stage`, test harness with
  `--cascade-run`.
- **q8_0 or q4_0, both fast.** Pick the KV cache type with the usual flags; both run the sparse fast paths.
- **Every number is measured.** Through the HTTP server, on the hardware below, the way real clients use it.

---

## The rig

Mostly older gaming hardware in a home lab.

| Box | GPUs | VRAM | Role |
|---|---|---|---|
| **aibox1** | RTX 3080 Ti 12 GB, 2x RTX 3060 12 GB | 36 GB | main server, runs the whole model alone at 256K |
| **aibox3** | RTX 2060 SUPER 8 GB, Tesla P100 16 GB, RTX 2060 12 GB | 36 GB | second box for two-box mode |

aibox1 has a Ryzen 5 3600 and 24 GB of RAM.

| | |
|---|---|
| **Model** | Qwen4-35B-A3B, abliterated, Mix-33G GGUF: mixture of experts with 3B active, sparse attention with a learned indexer, built-in MTP draft head |
| **Serving stack** | Llama RPC Farm: llama-swap behind an API gateway. Cascade replaces the farm's `llama-server` for this model |
| **Speed tests** | temperature 1, top-p 0.95, top-k 20, MTP with 2 drafts |
| **Exactness tests** | temperature 0 |

---

## Results

### One box, 256K window

| ~249K-token prompt | stock llama.cpp | Cascade, KV q8_0 | Cascade, KV q4_0 |
|---|---|---|---|
| Prompt reading | 865 t/s (half of it cached) | 2,238 t/s | **2,388 t/s** |
| Decode | 49.2 t/s | 84.2 to 84.4 t/s | **84.5 t/s** |
| Next turn on the same chat | 52.3 t/s | **88.9 t/s** | 83.1 t/s |
| Time to start that next reply | | **0.3 s** | 0.3 s |
| Peak VRAM per card | | 10.6 / 9.7 / 11.2 GB | 11.2 / 9.0 / 9.5 GB |

Live through the farm's gateway (key auth, llama-swap, generated start script) the same prompt runs at **83.1 t/s
decode and 2,195 t/s prompt reading**, and 84.8 t/s on the next turn.

> **About the baseline.** "Stock" is the farm's own llama.cpp build, which already carries the upstream long-context
> pull request #33682. Cascade is measured against the fastest thing that was running before it, not plain upstream.

### Two boxes over the LAN, 32K window

| | stock llama.cpp RPC | **Cascade stages** | gain |
|---|---|---|---|
| 30K prompt: prompt reading | 41 t/s (12 min 12 s) | **754 t/s (40 s)** | **18x** |
| 30K prompt: decode | 11.7 t/s | **60.5 t/s** | **5.2x** |
| Next turn on the 30K chat | 48.5 t/s | **63.0 t/s** | 1.3x |
| Short prompt, prose | 19.8 t/s | **61.4 t/s** | **3.1x** |
| Short prompt, code | 69.9 t/s | **72.4 t/s** | 1.04x |
| Short prompt: prompt reading | 10 t/s | **135 t/s** | 13x |

Stock RPC splits the model op by op and pays a network round trip for many of those ops. Cascade gives each machine
whole layers and its own KV cache, so the only traffic is one 32 KB hidden state per token per boundary: **2.1 ms per
step, flat at any context length.**

### Where a two-box step goes, and the P100 problem

One generated token, 15 layers on aibox3, short context:

| Part of the step | Hardware | Layers | Time |
|---|---|---|---|
| Stage 0 | aibox1: 3080 Ti + 3060 | 0-17 | 7.0 ms |
| Network, there and back | LAN (TCP) | | 2.1 ms |
| **Stage 1** | **aibox3: 2060 SUPER + P100 + 2060** | **18-32** | **19.8 ms** |
| Stage 2, output, MTP | aibox1: 3060 | 33-39 | 6.7 ms |
| Draft and sampling | aibox1 | | 3.8 ms |

Per layer, aibox3 takes **about 1.3 ms against 0.4 ms on aibox1: 3.4x slower.** The bottleneck is aibox3's cards,
not the network. The Tesla P100 (Pascal, sm_60) has no fast int8 dot-product instruction, which the quantized
kernels rely on, and the 2060s are a generation behind the 3060s.

Today **two boxes are for capacity, not speed**: aibox1 alone at 84 t/s beats any two-box layout, and two boxes are
how the model reaches 512K. Long-context two-box numbers were measured before the q4_0 fix and are being redone, so
they are left out.

### q8_0 or q4_0?

| | q8_0 | q4_0 |
|---|---|---|
| Decode at ~249K | 84.2 to 84.4 t/s | 84.5 t/s |
| Prompt reading at ~249K | 2,238 t/s | 2,388 t/s |
| KV cache at 256K | about 3.75 GB | about 2.0 GB |
| Use it for | the default; reference quality, fits at 256K with over 1 GB free per card | 512K and two-box, where memory decides what fits |

q4_0's extra prompt speed comes from the memory it frees: Cascade puts two more layers on the fastest card when the
cache is q4_0.

---

## How it gets there

| | |
|---|---|
| **Stage cascade** | Each GPU, or each machine, owns a contiguous run of layers and its own KV cache. Tokens move between stages as one small hidden-state vector, and prompt chunks stream through the stages as a pipeline, so every card works at once. |
| **Sparse attention that stays sparse** | The indexer picks the 2,048 most relevant past tokens per new token, and attention reads only those rows, with a q8_0 or a q4_0 cache. Upstream had only the q8_0 path; with q4_0 it fell back to reading all 249K rows (34 t/s). Cascade adds the q4_0 row converter. |
| **Faster indexer at decode** | A one-thread-per-key indexer kernel with the same summation order as the original, so results stay bitwise identical. |
| **Chunked mask compaction** | The sparse mask is compacted in parallel chunks instead of one long pass. |
| **MTP drafting** | The model's own multi-token-prediction head drafts 2 tokens per step; at long context about 56% are accepted. |
| **Layout by cache type** | A q4_0 cache frees about 0.5 GB per card, so two more layers move to the 3080 Ti automatically. |
| **A cache that survives the chat** | Checkpoints at the start of the last assistant turn and before the last prompt token, so regenerate and the next turn reuse the whole context. |
| **Two-box mode** | The same binary runs as a remote stage server. Rollbacks do not wait for a reply, checkpoints stay on the remote side, both boxes load at once, and the stage server checks every request (sizes, token ids, positions, context) before it touches memory. |

### A free 17% for farm users

The farm used to start every model with `GGML_SCHED_DEBUG=3` and `GGML_RPC_DEBUG=3` for its flow visualizer. That
logging cost 84.2 -> 69.5 t/s at a 249K context and wrote about 350 MB of log every ten minutes. The farm now has an
admin **Performance mode** switch that turns the logging off everywhere and hides the visualizer and logs tabs.

---

## Quick start

### Build

```bash
git clone git@github.com:dakotacookson/cascade-engine.git
cd cascade-engine
git checkout staging

# CMAKE_CUDA_ARCHITECTURES: 86 for RTX 30-series; list every architecture your cards need
# the $ORIGIN library path lets you copy the binary and its libraries to a release folder
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN'
cmake --build build --target llama-cascade-server -j
```

### Run on one box

Use your usual `llama-server` flags. This is the set the numbers above were measured with:

```bash
build/bin/llama-cascade-server \
  -m Qwen4-35B-A3B-abliterated-Mix-33G.gguf \
  -ngl 99 --split-mode layer --parallel 1 --batch-size 1024 --ubatch-size 1024 \
  --flash-attn on --jinja --reasoning-effort low --ctx-size 262144 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 99 \
  --override-tensor per_layer_token_embd=CPU --load-mode none --lazy-mode off \
  --device CUDA0,CUDA1,CUDA2 --host 127.0.0.1 --port 8080
```

On three GPUs the layer split is chosen for you (15,13,14 with q8_0, 17,13,12 with q4_0); `-ts` or `CASCADE_TS`
overrides it.

### Drop it into llama-swap or the Llama RPC Farm

Copy the binary and its libraries to a folder of their own, so rebuilding never changes what is serving:

```bash
R=~/cascade-release/my-build
mkdir -p $R
cp build/bin/llama-cascade-server $R/
for l in $(ldd build/bin/llama-cascade-server | awk '$3 ~ /build\/bin/ {print $1}'); do cp -L build/bin/$l $R/; done
```

Then point the model's binary at it. In the farm that is one line in the model config:

```yaml
llama_bin: /home/you/cascade-release/my-build/llama-cascade-server
```

Turn on **Settings -> Performance mode** in the farm for the full speed.

### Two boxes

On the second box, run the same binary as a stage server for a range of layers:

```bash
CASCADE_STAGE_LAYERS=18,28 CASCADE_STAGE_LISTEN=0.0.0.0:47500 \
CASCADE_SKIP_TENSORS='^blk\.([0-9]|1[0-7]|2[89]|3[0-9]|40)\.|^output\.' \
llama-cascade-server --cascade-stage -m model.gguf -ngl 99 --ctx-size 32768 --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0 --no-host --no-repack \
  -ot 'blk\.([0-9]|1[0-7]|2[89]|3[0-9]|40)\.=CPU' -ot 'output\.=CPU'
```

On the main box, tell the server which stage is remote:

```bash
CASCADE_SPLIT=18,28 CASCADE_REMOTE=1=<second-box-ip>:47500 CASCADE_SKIP_TENSORS='^blk\.(1[89]|2[0-7])\.' \
llama-cascade-server <your usual flags> --no-host --no-repack -ot 'blk\.(1[89]|2[0-7])\.=CPU'
```

Both boxes can load at the same time; the main server waits for the stage server (`CASCADE_REMOTE_WAIT`, default
900 s). Working launchers: [`cascade/bench/rpc-cascade.sh`](cascade/bench/rpc-cascade.sh) for the main box and
[`cascade/README.md`](cascade/README.md) for the rest.

---

## Built on llama.cpp

Cascade is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) and keeps its license. The engine's own code
lives in [`cascade/`](cascade/README.md), apart from upstream, so rebases stay easy. The upstream README is in
[`docs/llama.cpp-README.md`](docs/llama.cpp-README.md).
