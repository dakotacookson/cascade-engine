<div align="center">

<img src="media/cascade.png" alt="Cascade Engine logo" width="220">

# Cascade Engine

**A near-full 256K context at 92 tokens/s, on three 12 GB gaming GPUs. Up to 3x stock llama.cpp across machines.**

Created by **Dakota Cookson**

[![Fork of llama.cpp](https://img.shields.io/badge/fork%20of-llama.cpp-1f6feb?style=for-the-badge&logo=github)](https://github.com/ggml-org/llama.cpp)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-555555?style=for-the-badge)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-RTX%2040%20%7C%2030%20%7C%2020%20%7C%20P100-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#the-rig)

<sub>Cascade Engine, by Dakota Cookson, is a fork of <a href="https://github.com/ggml-org/llama.cpp"><b>llama.cpp</b></a> by Georgi Gerganov and the ggml-org contributors.<br>Everything here stands on their work; see <a href="#built-on-llamacpp">Built on llama.cpp</a>.</sub>

<br>

[**Results**](#results) &nbsp;|&nbsp; [**How it works**](#how-it-works) &nbsp;|&nbsp; [**Quick start**](#quick-start) &nbsp;|&nbsp; [**All numbers**](docs/RESULTS.md) &nbsp;|&nbsp; [**Settings**](docs/SETTINGS.md) &nbsp;|&nbsp; [**Credits**](#built-on-llamacpp)

</div>

<br>

> [!TIP]
> **Drop-in replacement for `llama-server`'s chat API.** Same flags, same OpenAI-compatible
> `/v1/chat/completions` (streaming, tools, structured output, every sampling option), same `/health`, `/models` and
> `/props`, and `--parallel N` for several requests at once. Point your launcher at a different binary and keep
> everything else. In the Llama RPC Farm that is one line of config. Images and audio work with `--mmproj`. Not
> served: embeddings and reranking; use stock `llama-server` for those.

<br>

---

## Results

Same model, same prompt, same cards: stock llama.cpp against Cascade.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/chart-one-box-dark.svg">
  <img alt="Decode speed on one machine, Cascade vs stock llama.cpp: Qwen4 35B at ~250K context 92.4 vs 49.2 tokens/s, Qwen4 at 32K 96.5 vs 74.7, Qwen3.8 27B 34.9 vs 37.5, Qwen3.5 4B 150.2 vs 75.9, LFM3 2B 318.8 vs 171.3" src="media/chart-one-box-light.svg" width="860">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/chart-two-box-dark.svg">
  <img alt="Decode speed on two machines over 1 GbE, Cascade vs stock llama.cpp RPC: Qwen4 at 512K 57.9 (stock no reply at 256K), Qwen4 at 128K 75.2 vs 26.2, Qwen4 at 32K 78.7 vs 37.7, Qwen3.8 27B 29.5 vs 21.7, Qwen3.5 4B 132.8 vs 47.4, LFM3 2B 242.3 vs 79.0" src="media/chart-two-box-light.svg" width="860">
</picture>

- **Prompt reading** gains more than decode: 2.6x stock on one machine at ~250K tokens, and 2.5x to 33x stock RPC
  across two machines (the gap grows with the prompt).
- **The next chat turn starts in 0.3 s**, even on a 250K-token chat: the prompt cache survives regenerate and new turns.
- **The one loss:** the dense Qwen3.8 27B decodes 7% slower than stock at 32K (draft acceptance; on the roadmap).
- Every number, the per-model tables, tensor parallel, PCIe and the Tesla P100 work: **[docs/RESULTS.md](docs/RESULTS.md)**.

### Example: 256K context, KV cache q8_0, three 12 GB cards

The setup behind the 92 t/s headline, as it runs in the farm every day. Measured with a ~249K-token prompt already in
the window, so the cache is nearly full: these are not empty-context numbers.

**Model:** Qwen4-35B-A3B abliterated, Mix-33G GGUF (31.6 GB; 83% of the weights in 4-bit types: IQ4_NL, Q4_K,
IQ4_XS; the rest Q5_K to Q8_0). 40 layers plus the MTP draft block. **KV cache:** q8_0 for K and V, flash attention on.

**One box (aibox1), `--tensor-split 15,13,14`:**

| Card | PCIe link | Layers | Peak VRAM |
|:---|:---|:---|---:|
| RTX 3080 Ti 12 GB | Gen4 x16 | 0-14 | 10.6 GB |
| RTX 3060 12 GB | Gen3 x1 or x2 | 15-27 | 9.7 GB |
| RTX 3060 12 GB | Gen3 x2 or x1 | 28-39, output head, MTP | 11.2 GB |

The two 3060s are listed in CUDA device order; the log does not say which one sits on the x1 link.

| ~249K-token prompt | stock llama.cpp | **Cascade** | |
|:---|---:|---:|:---:|
| Decode | 49.2 t/s | **91.8 t/s** | 1.87x |
| Prompt reading | 865 t/s <sup>1</sup> | **2,246 t/s** | 2.6x |
| Next turn on the same chat | 52.3 t/s | **88.9 t/s** | 1.7x |
| Time to start that next reply | | **0.3 s** | |

<sup>1</sup> Half of stock's prompt was already cached; Cascade read all 249K tokens from scratch.

**Two boxes (aibox1 + aibox3) over 1 GbE, 256K window:** stock `ggml-rpc` did not finish a request in 10 minutes;
Cascade decodes at **70.8 t/s** and reads prompts at **1,262 t/s**. The tuner picked this layout:

| Box | Card | Layers |
|:---|:---|:---|
| aibox1 | RTX 3080 Ti | 0-15 |
| aibox3 | CUDA0, a remote stage over 1 GbE | 16-23 |
| aibox1 | RTX 3060 | 24-38 |
| aibox1 | the other RTX 3060 | 39, output head |

Both boxes are Proxmox VMs with GPU passthrough: no card-to-card (P2P) copies, and plain gigabit Ethernet between
them. The flags are in [Run on one box](#2-run-on-one-box).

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

Release archives for Linux and Windows (CUDA 12.8, or CPU only) are built by
[`cascade-release.yml`](.github/workflows/cascade-release.yml) for every `v*` tag. Each holds `llama-cascade-server`,
the stage server, the stock llama.cpp tools and the tuner (`cascade-plan.py`); the CUDA archives cover every card from
the P100 to the RTX 50 series, and the CPU code picks the best variant for the processor at start.

To build it yourself:

```bash
git clone https://github.com/dakotacookson/cascade-engine.git
cd cascade-engine
git checkout staging

# CMAKE_CUDA_ARCHITECTURES: list every card generation you run, one binary covers them all:
# 60 P100, 61 GTX 10-series, 75 RTX 20-series, 86 RTX 30-series, 89 RTX 40-series, 120 RTX 50-series
# (89 and 120 need CUDA 12.8 or newer; RTX 50 cards need driver 570 or newer). Leave out what you do not run:
# each one adds build time.
# the $ORIGIN library path lets you copy the binary and its libraries to a release folder
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="60;61;75;86;89;120" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN'
cmake --build build --target llama-cascade-server -j
```

On Windows, from a Visual Studio 2022 developer prompt with the CUDA toolkit installed, the same `cmake` lines work
with `-G Ninja`. The Cascade programs build whenever the server does (`-DLLAMA_BUILD_CASCADE=OFF` leaves them out).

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
  --device CUDA0,CUDA1,CUDA2 --tensor-split 15,13,14 --host 127.0.0.1 --port 8080
```

`--tensor-split 15,13,14` is aibox1's layout; use your own. Without a layout flag, llama.cpp splits the layers by
free memory, which is rarely the fastest split. For a
measured layout, run the tuner ([2b](#2b-let-the-tuner-pick-the-layout)): its launch script passes
`--cascade-gpu-layers` with the layout it picked. `-ts` and `--cascade-ts` work too. Every cascade setting is a flag
like the ones above: see [Settings](#settings).

### 2b. Let the tuner pick the layout

Run the probe on each machine with the flags you serve with; it adds nothing of its own and writes one report:

```bash
llama-cascade-server --cascade-probe <your usual flags> --cascade-probe-out main.json      # the main machine
llama-cascade-server --cascade-probe <its flags> --cascade-probe-out box2.json             # each other machine
```

Then plan. The first report is the main machine; each other one is `REPORT=HOST:PORT`, the address its stage server
will listen on. Label the first one too (`main.json=HOST:PORT`) and the tuner also tries each machine as the main
one and keeps the fastest (`--main auto`, the default):

```bash
python3 cascade/tools/cascade-plan.py main.json box2.json=192.168.1.20:47500 --scripts plan/
```

It prints the layout, the flags, its next best layouts and the draft vocabulary, and writes `plan/main.sh` and one
stage script per machine (`.cmd` for a Windows machine) with your flags and the planned layout. Start the stage
scripts, then `main.sh`. If the best layout uses only some machines, it says so and writes only their scripts.

**Reading the plan's flags.** A real plan from the farm: Qwen3.8-Flash-Next (48 layers, 0-47) at 128K over
aibox1 (main), Winbox and aibox3. The tuner wrote these next to the usual flags:

```bash
--cascade-split 15,26,41
--cascade-remote 1=10.0.0.112:51124,2=10.0.0.36:51201
--cascade-gpu-layers CUDA1=0-6,CUDA0=7-14,CUDA2=41-47
--cascade-skip-tensors '^blk\.(15|16|...|40)\.'
--override-tensor 'per_layer_token_embd=CPU,^blk\.(15|16|...|40)\.=CPU'
```

| Layers | Stage | Runs on |
|:---|:---:|:---|
| 0-6, 7-14 | 0 | aibox1, CUDA1 then CUDA0 |
| 15-25 | 1 | Winbox (10.0.0.112) |
| 26-40 | 2 | aibox3 (10.0.0.36) |
| 41-47, output head | 3 | aibox1, CUDA2 |

- `--cascade-split` lists where one stage hands over to the next: stage *i* runs layers B(*i*-1) up to B(*i*), and the
  last stage runs to the end. Here 0-14, 15-25, 26-40 and 41-47.
- `--cascade-remote` names the stages another machine runs, by stage number, with the address of its stage server.
  Stages it does not list (0 and 3 here) run in this process. The main machine always holds the first layers and
  the last ones with the output head, so a token starts and ends here.
- `--cascade-gpu-layers` puts this machine's own layers on its cards, in any card order. Each card holds the weights
  and the cache of its layers.
- `--cascade-skip-tensors` names the layers this machine never runs, so it does not read them: without it the main
  machine would load the whole model, from a network share too. The `=CPU` override rule for the same layers keeps
  llama.cpp from reserving card memory for them; skipped, they take no memory at all.
- `per_layer_token_embd=CPU` is the model's own rule, kept: a large lookup table read a few rows per token, so RAM.

Each stage machine runs its stage script (`plan/stage-HOST-PORT.sh` or `.cmd`) with the same model and the layers of
its stage. The planner leaves out a machine whose network round trip costs more than its layers save; here Aibox2
(GTX 1080), probed and offered, was left out.

The server has no built-in layout: the tuner is how you get one. Its scripts always place the layers explicitly with
`--cascade-gpu-layers`, also for one machine and for one card.

It tries every order of the cards (identical cards, same model and same measured costs and memory, count once) and
every split between machines. Past `--max-orders` orders (2,000; many cards on several machines) it runs a local
search from the fastest-first order instead and says so: the layout is good but may not be the best.

**Network.** Each machine that takes layers costs one round trip per decode step, plus the hidden-state rows sent
there and back: `draft + 1` rows of `n_hc` floats (32 KB for Qwen4-35B). The tuner assumes `--net-ms 2.1`, measured
on 1 GbE with Qwen4 and 3-token steps. `--measure-net` measures it instead: it times plain TCP connects to each
`HOST:PORT` (a connect and close, no message, so a running stage server is not disturbed; best done before the stage
starts or while it is idle) and adds the rows' transfer time at `--net-gbps` (default: the speed of this machine's
network card, read on Linux; without either only the round trip counts). It prints what it measured. To set
`--net-ms` yourself: round trip + 2 x rows x row size / link speed (TCP gets about 80% of the link).

| Link | Qwen4-35B, 3 rows of 32 KB | 2-4B model, 1 row of 8-10 KB |
|:---|---:|---:|
| 10 GbE | ~0.4 ms (estimate) | ~0.2 ms (estimate) |
| 1 GbE | **2.1 ms** (measured) | **0.55 ms** (measured) |
| Wi-Fi (~300 Mb/s, 2-5 ms round trip) | ~8-12 ms (estimate) | ~3-6 ms (estimate) |

A remote machine is only chosen when the layers it takes save more than its network cost per step (or with `--use-all`).

The probe takes from under a minute (2B models) to about 7 minutes (Qwen4-35B, 40 layers). If a step crashes, the
probe runs again without it and the report lists it under `skipped`; the tuner plans around missing data and says
where it estimated.

### 2c. Or let an AI agent tune it

An agent with shell access (Claude Code, Codex, or any agent that can run commands) can measure, try layouts and
flags the tuner does not cover, and compare against stock for you. It starts from the tuner's layout, changes one thing
at a time and reports each result against stock. [cascade/AGENT-TUNING.md](cascade/AGENT-TUNING.md) has the
workflow, a brief to paste, the planner's options and the problems we hit with their fixes. Changing the code itself?
Read [AGENTS.md](AGENTS.md).

### 3. Drop it into llama-swap or the Llama RPC Farm

Copy the binary and its libraries to a folder of their own, so a rebuild never changes what is serving:

```bash
R=~/cascade-release/my-build
mkdir -p $R
cp build/bin/llama-cascade-server $R/
for l in $(ldd build/bin/llama-cascade-server | awk '$3 ~ /build\/bin/ {print $1}'); do cp -L build/bin/$l $R/; done
```

**llama-swap on its own:** point the model's `cmd` at the binary, or at the launch scripts `cascade-plan.py --scripts`
writes (section 2b).

**The Llama RPC Farm** does the probe, the plan and the launch for you:

1. In the model's form, set **Binary** to the Cascade server, and under **Binary override per box** give each other
   machine its own path (a Windows box needs its `.exe` path).
2. Pick the machines and cards, and set **Context** (Common flags): Cascade plans for the context you choose.
3. Press **Tune**. Every machine is probed at once (minutes the first time, reused after), the planner picks the
   layout, and the result goes into the form: machines, cards, split, flags and the plan. Nothing is saved yet.
4. Review it and press **Save**. Loading the model starts the stage servers on the other machines through their
   agents, then the main server; stopping or evicting it stops them all.

The farm only reads the probe reports and `cascade-plan.py --json`: Cascade does not need the farm. Embeddings and
reranking are not served, so the farm refuses them on a Cascade model; image and audio input (`--mmproj`) loads on
the main machine. Turn on
**Settings -> Performance mode** in the farm for full speed.

<details>
<summary><b>4. Two boxes (optional)</b></summary>

<br>

On the second box, run the same binary as a stage server for a range of layers. `--cascade-gpu-layers` says which
card runs which of them (here layers 18-32 over three cards):

```bash
llama-cascade-server --cascade-stage -m model.gguf -ngl 99 --ctx-size 262144 --flash-attn on \
  --cascade-stage-layers 18,33 --cascade-stage-listen 0.0.0.0:47500 \
  --cascade-skip-tensors '^blk\.([0-9]|1[0-7]|3[3-9]|40)\.|^output\.' \
  --cascade-gpu-layers CUDA0=18-22,CUDA1=23-26,CUDA2=27-32 \
  --cache-type-k f16 --cache-type-v f16 --no-host --no-repack \
  -ot '^blk\.([0-9]|1[0-7]|3[3-9]|40)\.=CPU' -ot '^output\.=CPU'
```

On the main box, tell the server which stage is remote:

```bash
llama-cascade-server <your usual flags> --no-host --no-repack \
  --cascade-split 18,33 --cascade-remote 1=<second-box-ip>:47500 \
  --cascade-skip-tensors '^blk\.(1[89]|2[0-9]|3[012])\.' -ot 'blk\.(1[89]|2[0-9]|3[012])\.=CPU'
```

Both boxes can load at the same time; the main server waits for the stage server (`--cascade-remote-wait`, default
900 s). Working launchers live in [`cascade/bench/`](cascade/bench/).

Give each card its layers with `--cascade-gpu-layers` rather than `-ot` plus `--tensor-split` by hand: it puts each
layer's weights and its cache on the same card. When the two disagree, every layer hops between cards and decode
can be 2-4x slower (on our second box, 30 -> 68 t/s at 30K came from fixing exactly that).

</details>

## Settings

Every cascade setting is a command-line flag, so it goes straight into a farm or llama-swap model config next to the
usual `llama-server` flags; `llama-cascade-server --help` lists them. The full tables (layout, stage server,
speculative decoding, sampling, probe, older cards, profiling) and the tuner's options are in
**[docs/SETTINGS.md](docs/SETTINGS.md)**.

---

## Compatibility

**Hardware.** Tested on NVIDIA cards with CUDA: RTX 40, 30 and 20 series, GTX 10 and the Tesla P100, on Linux and
Windows 11. Release archives are built for Linux and Windows, CUDA 12.8 or CPU only. Other llama.cpp backends
(ROCm, Vulkan, Metal) build from source and run Cascade's stages, but its fast paths (GPU top-k, the sparse attention
kernels, card-to-card handoff) are CUDA code and have not been tested elsewhere; the handoff falls back to the host
on a backend without device events.

**Models.** Qwen4, Qwen3, Qwen3.5 and Qwen3.5-MoE have stage code of their own. Any other model is split from its
whole graph at the layer boundaries; the probe checks which boundaries give the same output as the whole model, and
a model that cannot be split at the card boundaries runs as one stage with a warning. Measured so far: Qwen4-35B,
Qwen3.8-27B, Qwen3.5-4B, LFM3-2B and Gemma 2 2B. MTP drafting needs a model with an MTP head.

**Requests.** Plain requests (temperature, top-k up to 64, top-p, min-p, seed) take the fast path: the last card
returns its 64 best candidates and sampling follows llama.cpp's default order. A request that needs more (a grammar
or JSON schema, tool-call grammars, penalties, `logit_bias`, DRY, XTC, mirostat, top-k off or above 64) gets full
logits and llama.cpp's own sampler for that request: the same output as stock. It keeps its MTP drafts (each row is
sampled with that sampler and a draft is kept only when it matches, as llama-server checks drafts), so a chat with
tools decodes close to a plain one; with `--parallel` above 1 and for logprobs requests these still run without
drafts. `--parallel N` serves N requests at once: one decode step covers every active request, and long prompts are
read in chunks between steps so they do not stall the others.

**Known gaps.** The dense Qwen3.8-27B decodes 7% slower than stock at 32K (draft acceptance; next on the list).
Embeddings and reranking are not served. Image and audio input (`--mmproj`) needs `--parallel 1`.

---

## The rig

Mostly older gaming hardware in a home lab.

| Box | GPUs | VRAM | Role |
|:---|:---|:---:|:---|
| **aibox1** | RTX 3080 Ti 12 GB, 2x RTX 3060 12 GB | 36 GB | main server: the whole model, alone, at 256K |
| **aibox3** | RTX 2060 SUPER 8 GB, Tesla P100 16 GB, RTX 2060 12 GB | 36 GB | second box for two-box mode |
| **Winbox** | RTX 4080 16 GB, RTX 3050 6 GB | 22 GB | Windows 11 test box (also a desktop) |

| | |
|:---|:---|
| **CPU and RAM (aibox1)** | Ryzen 5 3600, 24 GB |
| **Model** | Qwen4-35B-A3B, abliterated, Mix-33G GGUF: mixture of experts with 3B active, sparse attention with a learned indexer, built-in MTP draft head |
| **Serving stack** | Llama RPC Farm: llama-swap behind an API gateway. Cascade replaces the farm's `llama-server` for this model |
| **Speed tests** | temperature 1, top-p 0.95, top-k 20, MTP with 2 drafts on models that have an MTP head |
| **Exactness tests** | temperature 0 |

---

## Roadmap

- [x] One-box 256K at 84 t/s, live in the farm
- [x] Two-box stages, 18x faster prompt reading than stock RPC
- [x] q4_0 KV cache on the sparse fast paths
- [x] One binary: server, stage server, harness
- [x] GPU top-k: 91.8 t/s at 249K on one box
- [x] Two-box layout fix: 30 -> 68 t/s at 30K
- [x] P100 FP16 kernels (qr0n), gated to the P100
- [x] Every setting as a command-line flag, `--cascade-gpu-layers` for per-card layout
- [x] Probe and tuner: any model, any cards, measured layouts and draft vocabulary
- [x] Five-model test matrix, one box and two
- [x] Windows stage server (Winbox)
- [x] GPU handoff between local stages, draft top-k on the GPU: 92.1 t/s at 253K
- [ ] Draft acceptance on the dense 27B (7% behind stock at 32K)
- [x] Tuner: measured network round trip (`--measure-net`), search over card types
- [x] Structured output, every sampling option, `--parallel N` slots
- [ ] Tuner: pick the main machine
- [x] Stock tensor parallel measured: 31-36% slower than layer split on this rig (no P2P, x1/x2 links)
- [ ] MoE expert kernels and prompt reading on the P100
- [ ] 512K on one box with q4_0
- [ ] Racetrack decode across boxes

---

## Built on llama.cpp

Cascade Engine is created by **Dakota Cookson** as a fork of **[llama.cpp](https://github.com/ggml-org/llama.cpp)**, and
it would not exist without llama.cpp.
The model loader, the GGUF format, the ggml tensor library, the CUDA kernels, the sampling stack, the chat templates
and the HTTP server code Cascade builds on are all the work of Georgi Gerganov and the hundreds of
[ggml-org contributors](https://github.com/ggml-org/llama.cpp/graphs/contributors). The sparse long-context path
for Qwen4 that Cascade extends comes from upstream pull request #33682.

- Cascade is licensed under the **GNU Affero General Public License v3.0**; see [`LICENSE`](LICENSE). If you run a
  modified Cascade as a network service, you must offer its source to the people using that service.
- The llama.cpp and ggml code it builds on stays under llama.cpp's **MIT license**, kept in
  [`LICENSE-MIT`](LICENSE-MIT); that code is also available under MIT from upstream. Releases up to and including
  `v2.0.0-cascade` were published under MIT and stay under MIT.
- Cascade's own code lives in [`cascade/`](cascade/README.md), apart from upstream, so it can keep rebasing on new
  llama.cpp releases. Kernel changes are kept small and inside the existing ggml-cuda files.
- The original llama.cpp README is kept at [`docs/llama.cpp-README.md`](docs/llama.cpp-README.md).

### Other people's work in Cascade

| Work | Author | License | In Cascade |
|:---|:---|:---|:---|
| [GP100 FP16 matrix-vector kernels](https://github.com/qr0n/p100-llama-cpp) | qr0n | MIT | **Code**: `ggml/src/ggml-cuda/mmvq-gp100.cu`, `mmvq-gp100.cuh` and the hooks that call them, adapted to Cascade's tree and gated to the P100. The copyright notice is kept in both files. |
| [Qwen3.6 P100 patches](https://github.com/Mrinohk/qwen36-p100-patches) | Mrinohk | MIT | Studied (staged Q8_0 / Q6_K loads, persistent MoE kernels); no code taken yet |
| [llama.cpp P100 patches](https://github.com/shinbunbun/llama-cpp-p100-patches) | shinbunbun | MIT | **Code**, adapted to Cascade's tree: the one-warp and index-fill top-k (`top-k.cu`, patches 55-56), the scale + SiLU fusion and the Qwen4 inject-scale fold (`scale.cu`, `fusion.cu`, `qwen4exp.cpp`, patch 59), the fused MoE tail and the Qwen4 shared-expert order (`moe-weighted-reduction.cu`, `fusion.cu`, `qwen4exp.cpp`, patch 60). Credited in the code. |
| [Pre-Volta long-context flash attention](https://github.com/Kmic-68/llama.cpp) | Kmic-68 | MIT | **Code**: `ggml/src/ggml-cuda/fattn-gemm.cu`, `fattn-gemm.cuh` (cuBLAS-GEMM attention for long prompt batches on the P100), without the pre-built SASS; gated to sm_60, declines sparse and indexed-bias attention. The copyright notice is kept in the file. |
| [P100 Q8 optimization](https://github.com/KaneQuah/p100-optimization-q8) | KaneQuah | MIT | **Code**, adapted to Cascade's tree: q8_0 K/V flash attention for Pascal (`fattn-q8p.cuh`), IQ grids in shared memory for sm_60 matvec (`vecdotq.cuh`, `mmvq.cu`), the Qwen4 per-layer-embedding conv as shifted taps (`qwen4exp.cpp`). Credited in the code. |

Anything taken from these later will be listed here with its notice kept in the files it lands in.

<div align="center">
<br>
<sub>Thank you to everyone who builds llama.cpp.</sub>
</div>
