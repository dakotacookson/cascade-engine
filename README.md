<div align="center">

# Cascade Engine

**A near-full 256K context at 84 tokens/s, on three 12 GB gaming GPUs.**

Created by **Dakota Cookson**

[![Fork of llama.cpp](https://img.shields.io/badge/fork%20of-llama.cpp-1f6feb?style=for-the-badge&logo=github)](https://github.com/ggml-org/llama.cpp)
[![License: MIT](https://img.shields.io/badge/license-MIT-555555?style=for-the-badge)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-RTX%2030%20%7C%2020%20%7C%20P100-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#the-rig)

[![Decode](https://img.shields.io/badge/decode%20%40%20249K%20context-84%20t%2Fs-2ea043?style=flat-square)](#one-box-256k-window)
[![Prompt reading](https://img.shields.io/badge/prompt%20reading-2%2C388%20t%2Fs-2ea043?style=flat-square)](#one-box-256k-window)
[![vs stock](https://img.shields.io/badge/vs%20stock-1.7x%20decode%20%7C%202.6x%20prompt-8957e5?style=flat-square)](#one-box-256k-window)
[![Two boxes](https://img.shields.io/badge/two%20boxes%20vs%20stock%20RPC-18x%20prompt%20%7C%205x%20decode-8957e5?style=flat-square)](#two-boxes-32k-window)

<sub>Cascade Engine, by Dakota Cookson, is a fork of <a href="https://github.com/ggml-org/llama.cpp"><b>llama.cpp</b></a> by Georgi Gerganov and the ggml-org contributors.<br>Everything here stands on their work; see <a href="#built-on-llamacpp">Built on llama.cpp</a>.</sub>

<br>

[**Results**](#results) &nbsp;|&nbsp; [**How it works**](#how-it-works) &nbsp;|&nbsp; [**Quick start**](#quick-start) &nbsp;|&nbsp; [**The rig**](#the-rig) &nbsp;|&nbsp; [**Credits**](#built-on-llamacpp)

</div>

<br>

> [!TIP]
> **Drop-in replacement for `llama-server`.** Same flags, same OpenAI-compatible API, same `/health`. Point your
> launcher at a different binary and keep everything else. In the Llama RPC Farm that is one line of config.

<br>

<table>
<tr>
<td width="33%" valign="top">

### 84 t/s at 249K

Decode speed with the context almost full, through the HTTP server, on 3080 Ti + 2x 3060.
**1.7x** the stock build.

</td>
<td width="33%" valign="top">

### 2,388 t/s prompt

A 249K-token prompt read in under two minutes. The next chat turn reuses all of it and starts in **0.3 s**.

</td>
<td width="33%" valign="top">

### 18x across boxes

Two machines over the LAN: a 30K prompt in **40 s instead of 12 minutes**, decode **5x** faster than stock RPC.

</td>
</tr>
<tr>
<td valign="top">

### One binary

Server, remote stage server (`--cascade-stage`) and test harness (`--cascade-run`) in a single executable.

</td>
<td valign="top">

### q8_0 or q4_0

Both KV cache types run the sparse fast paths. q4_0 halves the cache and frees room for faster layouts.

</td>
<td valign="top">

### Measured, not modeled

Every number comes from real runs on the hardware below, through the server, the way clients use it.

</td>
</tr>
</table>

---

## Results

### One box, 256K window

```mermaid
xychart-beta
    title "Decode with a ~249K-token prompt (tokens/s, higher is better)"
    x-axis ["stock llama.cpp", "Cascade q8_0", "Cascade q4_0"]
    y-axis "tokens/s" 0 --> 100
    bar [49.2, 84.4, 84.5]
```

```mermaid
xychart-beta
    title "Prompt reading, ~249K-token prompt (tokens/s, higher is better)"
    x-axis ["stock llama.cpp", "Cascade q8_0", "Cascade q4_0"]
    y-axis "tokens/s" 0 --> 2500
    bar [865, 2238, 2388]
```

| ~249K-token prompt | stock llama.cpp | **Cascade, KV q8_0** | **Cascade, KV q4_0** |
|:---|---:|---:|---:|
| Prompt reading | 865 t/s <sup>1</sup> | 2,238 t/s | **2,388 t/s** |
| Decode | 49.2 t/s | 84.2 to 84.4 t/s | **84.5 t/s** |
| Next turn on the same chat | 52.3 t/s | **88.9 t/s** | 83.1 t/s |
| Time to start that next reply | | **0.3 s** | **0.3 s** |
| Peak VRAM per card | | 10.6 / 9.7 / 11.2 GB | 11.2 / 9.0 / 9.5 GB |

<sup>1</sup> Half of stock's prompt was already cached from the previous request; Cascade read all 249K from scratch.

Live through the farm's API gateway (key auth, llama-swap, the farm's generated start script) the same prompt runs at
**83.1 t/s decode and 2,195 t/s prompt reading**, and **84.8 t/s** on the next turn.

> [!NOTE]
> **About the baseline.** "Stock" is the farm's own llama.cpp build, which already includes the upstream
> long-context pull request #33682. Cascade is measured against the fastest thing that was running before it, not
> plain upstream.

### Two boxes, 32K window

Same model, same two machines over the LAN. Stock splits the model with `ggml-rpc`; Cascade runs layers 18-27 as a
remote stage on the second box.

```mermaid
xychart-beta
    title "Two boxes: reading a 30K-token prompt (tokens/s)"
    x-axis ["stock llama.cpp RPC", "Cascade stages"]
    y-axis "tokens/s" 0 --> 800
    bar [41, 754]
```

| | stock llama.cpp RPC | **Cascade stages** | gain |
|:---|---:|---:|:---:|
| 30K prompt: prompt reading | 41 t/s (12 min 12 s) | **754 t/s (40 s)** | **18x** |
| 30K prompt: decode | 11.7 t/s | **60.5 t/s** | **5.2x** |
| Short prompt: prompt reading | 10 t/s | **135 t/s** | **13x** |
| Short prompt, prose | 19.8 t/s | **61.4 t/s** | **3.1x** |
| Next turn on the 30K chat | 48.5 t/s | **63.0 t/s** | 1.3x |
| Short prompt, code | 69.9 t/s | **72.4 t/s** | 1.04x |

**Why the gap is so large:** stock RPC splits the model op by op and pays a network round trip for many of those
ops. Cascade gives each machine whole layers and its own KV cache, so the only traffic is one 32 KB hidden state per
token per boundary: **2.1 ms per step, flat at any context length.**

<details>
<summary><b>Where a two-box step goes, and the P100 problem</b></summary>

<br>

One generated token, 15 layers on the second box, short context:

| Part of the step | Hardware | Layers | Time |
|:---|:---|:---:|---:|
| Stage 0 | aibox1: 3080 Ti + 3060 | 0-17 | 7.0 ms |
| Network, there and back | LAN (TCP) | | 2.1 ms |
| **Stage 1** | **aibox3: 2060 SUPER + P100 + 2060** | **18-32** | **19.8 ms** |
| Stage 2, output head, MTP | aibox1: 3060 | 33-39 | 6.7 ms |
| Draft and sampling | aibox1 | | 3.8 ms |

Per layer, aibox3 takes **about 1.3 ms against 0.4 ms on aibox1: 3.4x slower.** The bottleneck is the second box's
cards, not the network. The Tesla P100 (Pascal, sm_60) has no fast int8 dot-product instruction, which the quantized
kernels rely on, and the 2060s are a generation behind the 3060s.

So today **two boxes are for capacity, not speed**: aibox1 alone at 84 t/s beats any two-box layout, and two boxes
are how the model reaches 512K. Long-context two-box runs were measured before the q4_0 fix and are being redone, so
they are left out.

</details>

<details>
<summary><b>q8_0 or q4_0?</b></summary>

<br>

| | q8_0 | q4_0 |
|:---|---:|---:|
| Decode at ~249K | 84.2 to 84.4 t/s | 84.5 t/s |
| Prompt reading at ~249K | 2,238 t/s | 2,388 t/s |
| KV cache at 256K | about 3.75 GB | about 2.0 GB |
| Use it for | the default: reference quality, fits at 256K with over 1 GB free per card | 512K and two-box, where memory decides what fits |

q4_0's extra prompt speed comes from the memory it frees: with a q4_0 cache Cascade puts two more layers on the
fastest card automatically.

</details>

<details>
<summary><b>A free 17% for Llama RPC Farm users</b></summary>

<br>

The farm used to start every model with `GGML_SCHED_DEBUG=3` and `GGML_RPC_DEBUG=3` for its flow visualizer. That
logging cost **84.2 -> 69.5 t/s** at a 249K context and wrote about 350 MB of log every ten minutes. The farm now has
an admin **Performance mode** switch that turns it off everywhere and hides the visualizer and logs tabs.

</details>

---

## How it works

```mermaid
flowchart LR
    C(["Client<br/>OpenAI API"]) --> S

    subgraph A1["aibox1"]
        S["llama-cascade-server<br/>HTTP, chat template,<br/>prompt cache"]
        G0["3080 Ti<br/>stage 0<br/>layers 0-14"]
        G1["3060<br/>stage 1<br/>layers 15-27"]
        G2["3060<br/>stage 2<br/>layers 28-39<br/>output head + MTP"]
        S --> G0 -- "hidden state<br/>32 KB / token" --> G1 -- "32 KB" --> G2
        G2 -- "token + 2 MTP drafts" --> S
    end

    G1 -. "two-box mode:<br/>a stage runs remotely" .-> R

    subgraph A3["aibox3 (optional)"]
        R["llama-cascade-server<br/>--cascade-stage<br/>own layers + KV cache"]
    end
```

| | |
|:---|:---|
| **Stage cascade** | Each GPU, or each machine, owns a contiguous run of layers and its own KV cache. Tokens move between stages as one small hidden-state vector, and prompt chunks stream through the stages as a pipeline, so every card works at once. |
| **Sparse attention that stays sparse** | The model's indexer picks the 2,048 most relevant past tokens for each new token, and attention reads only those rows, with a q8_0 or a q4_0 cache. Before Cascade, only q8_0 had this path; with q4_0 it fell back to reading all 249K rows (34 t/s). Cascade adds the q4_0 row converter. |
| **Faster indexer at decode** | A one-thread-per-key indexer kernel with the same summation order as the original, so results stay bitwise identical. |
| **Chunked mask compaction** | The sparse mask is compacted in parallel chunks instead of one long pass. |
| **MTP drafting** | The model's own multi-token-prediction head drafts 2 tokens per step; at long context about 56% are accepted. |
| **Layout by cache type** | A q4_0 cache frees about 0.5 GB per card, so two more layers move to the 3080 Ti automatically. |
| **A cache that survives the chat** | Checkpoints at the start of the last assistant turn and before the last prompt token, so regenerate and the next turn reuse the whole context. |
| **Two-box mode** | The same binary runs as a remote stage server. Rollbacks do not wait for a reply, checkpoints stay on the remote side, both boxes load at once, and the stage server checks every request (sizes, token ids, positions, context) before it touches memory. |

---

## Quick start

### 1. Build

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

### 2. Run on one box

Use your usual `llama-server` flags. These are the ones the numbers above were measured with:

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

On three GPUs the layer split is chosen for you (15,13,14 with q8_0; 17,13,12 with q4_0). `-ts` or `CASCADE_TS`
overrides it.

### 3. Drop it into llama-swap or the Llama RPC Farm

Copy the binary and its libraries to a folder of their own, so a rebuild never changes what is serving:

```bash
R=~/cascade-release/my-build
mkdir -p $R
cp build/bin/llama-cascade-server $R/
for l in $(ldd build/bin/llama-cascade-server | awk '$3 ~ /build\/bin/ {print $1}'); do cp -L build/bin/$l $R/; done
```

Point the model at it. In the farm that is one line in the model config:

```yaml
llama_bin: /home/you/cascade-release/my-build/llama-cascade-server
```

Then turn on **Settings -> Performance mode** in the farm for full speed.

<details>
<summary><b>4. Two boxes (optional)</b></summary>

<br>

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
900 s). Working launchers live in [`cascade/bench/`](cascade/bench/), and every environment setting is listed in
[`cascade/README.md`](cascade/README.md).

</details>

---

## The rig

Mostly older gaming hardware in a home lab.

| Box | GPUs | VRAM | Role |
|:---|:---|:---:|:---|
| **aibox1** | RTX 3080 Ti 12 GB, 2x RTX 3060 12 GB | 36 GB | main server: the whole model, alone, at 256K |
| **aibox3** | RTX 2060 SUPER 8 GB, Tesla P100 16 GB, RTX 2060 12 GB | 36 GB | second box for two-box mode |

| | |
|:---|:---|
| **CPU and RAM (aibox1)** | Ryzen 5 3600, 24 GB |
| **Model** | Qwen4-35B-A3B, abliterated, Mix-33G GGUF: mixture of experts with 3B active, sparse attention with a learned indexer, built-in MTP draft head |
| **Serving stack** | Llama RPC Farm: llama-swap behind an API gateway. Cascade replaces the farm's `llama-server` for this model |
| **Speed tests** | temperature 1, top-p 0.95, top-k 20, MTP with 2 drafts |
| **Exactness tests** | temperature 0 |

---

## Roadmap

- [x] One-box 256K at 84 t/s, live in the farm
- [x] Two-box stages, 18x faster prompt reading than stock RPC
- [x] q4_0 KV cache on the sparse fast paths
- [x] One binary: server, stage server, harness
- [ ] Keep attention layers off the P100 (the current two-box bottleneck)
- [ ] 512K on one box with q4_0
- [ ] Racetrack decode across boxes
- [ ] A config file for per-GPU layout instead of environment variables

---

## Built on llama.cpp

Cascade Engine is created by **Dakota Cookson** as a fork of **[llama.cpp](https://github.com/ggml-org/llama.cpp)**, and
it would not exist without llama.cpp.
The model loader, the GGUF format, the ggml tensor library, the CUDA kernels, the sampling stack, the chat templates
and the HTTP server code Cascade builds on are all the work of Georgi Gerganov and the hundreds of
[ggml-org contributors](https://github.com/ggml-org/llama.cpp/graphs/contributors). The sparse long-context path
for Qwen4 that Cascade extends comes from upstream pull request #33682.

- Cascade keeps llama.cpp's **MIT license**; see [`LICENSE`](LICENSE).
- Cascade's own code lives in [`cascade/`](cascade/README.md), apart from upstream, so it can keep rebasing on new
  llama.cpp releases. Kernel changes are kept small and inside the existing ggml-cuda files.
- The original llama.cpp README is kept at [`docs/llama.cpp-README.md`](docs/llama.cpp-README.md).

<div align="center">
<br>
<sub>Thank you to everyone who builds llama.cpp.</sub>
</div>
