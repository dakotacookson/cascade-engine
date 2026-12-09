# Cascade Engine

**Full-context speed for a 35B model on gaming GPUs.** Cascade is a llama.cpp fork built for one job: serve
Qwen4-35B-A3B with a nearly full 256K context, fast, on three 12 GB consumer cards, and spread past that across a
second box when one machine is not enough.

It is a drop-in replacement for `llama-server`: same flags, same OpenAI-compatible API, same `/health`. Point your
launcher at a different binary and keep everything else.

| ~249K-token prompt, one box | stock llama.cpp | **Cascade** | |
|---|---|---|---|
| Decode | 49.2 t/s | **84.4 t/s** | **1.7x** |
| Prompt reading | 865 t/s | **2,238 t/s** | **2.6x** |
| Next chat turn (249K reused) | 52.3 t/s | **88.9 t/s** | reply starts in 0.3 s |

Measured through the HTTP server the way real clients use it, not a synthetic kernel loop.

---

## The setup

Everything here runs on a home lab of mostly older gaming hardware.

| Box | GPUs | Role |
|---|---|---|
| **aibox1** | RTX 3080 Ti 12 GB, 2x RTX 3060 12 GB (36 GB VRAM); Ryzen 5 3600, 24 GB RAM | main server, runs the whole model alone at 256K |
| **aibox3** | RTX 2060 SUPER 8 GB, Tesla P100 16 GB, RTX 2060 12 GB (36 GB VRAM) | second box for two-box mode |

- **Model:** Qwen4-35B-A3B (abliterated, Mix-33G GGUF): mixture of experts, 3B active, sparse attention with a
  learned indexer, built-in MTP draft head.
- **Serving stack:** the Llama RPC Farm (llama-swap behind an API gateway). Cascade replaces the farm's
  `llama-server` binary for this model; nothing else changes.
- **Sampling for speed tests:** temperature 1, top-p 0.95, top-k 20, MTP with 2 drafts. Exactness checks run at
  temperature 0.

## The numbers

### One box (aibox1), 256K window, through the server

| Test | stock llama.cpp | Cascade, KV q8_0 | Cascade, KV q4_0 |
|---|---|---|---|
| ~249K prompt: prompt reading | 865 t/s (half of it was cached) | 2,238 t/s | **2,388 t/s** |
| ~249K prompt: decode | 49.2 t/s | 84.2 / 84.4 t/s | **84.5 t/s** |
| Next turn on the same 249K chat | 52.3 t/s | **88.9 t/s** | 83.1 t/s |
| Peak VRAM per card | | 10.6 / 9.7 / 11.2 GB | 11.2 / 9.0 / 9.5 GB |

The stock baseline is not plain upstream: it is the farm's own build with the upstream long-context pull request
(#33682) already applied. Cascade is measured against the fastest thing that was running before it.

Live through the farm's gateway (key auth, llama-swap, generated start script) the same prompt runs at
**83.1 t/s decode and 2,195 t/s prompt reading**, and 84.8 t/s on the next turn.

### Two boxes (aibox1 + aibox3 over the LAN), 32K window: Cascade vs stock RPC

Same model, same two machines, same 32K window. Stock llama.cpp splits the model with `ggml-rpc`; Cascade runs layers
18-27 as a remote stage on aibox3 (`--cascade-stage`) and the rest on aibox1.

| Test | stock llama.cpp RPC | **Cascade stages** | gain |
|---|---|---|---|
| 30K prompt: prompt reading | 41 t/s (12 min 12 s) | **754 t/s (40 s)** | **18x** |
| 30K prompt: decode | 11.7 t/s | **60.5 t/s** | **5.2x** |
| Next turn on the 30K chat | 48.5 t/s | **63.0 t/s** | 1.3x |
| Short prompt, code | 69.9 t/s | **72.4 t/s** | 1.04x |
| Short prompt, prose | 19.8 t/s | **61.4 t/s** | **3.1x** |
| Short prompt: prompt reading | 10 t/s | **135 t/s** | 13x |

**Why stock RPC is slow:** it ships work between machines op by op, with a network round trip for many of them, and it
reads the prompt in small serial pieces. **Why Cascade is not:** each machine owns whole layers and its own KV cache,
the only traffic is one 32 KB hidden state per token per boundary (about 2.1 ms per step, flat at any context), and
prompt chunks stream through both boxes as a pipeline.

### The P100 problem: where a two-box decode step goes

Measured per generated token with 15 layers (18-32) on aibox3, short context:

| Part of the step | Hardware | Layers | Time |
|---|---|---|---|
| Stage 0 | aibox1: 3080 Ti + 3060 | 0-17 | 7.0 ms |
| Network, there and back | LAN (TCP) | | 2.1 ms |
| **Stage 1** | **aibox3: 2060 SUPER + P100 + 2060** | **18-32** | **19.8 ms** |
| Stage 2 + output + MTP | aibox1: 3060 | 33-39 | 6.7 ms |
| Draft and sampling | aibox1 | | 3.8 ms |

Per layer, aibox3 takes about **1.3 ms against about 0.4 ms on aibox1: 3.4x slower**. The network is not the
bottleneck; aibox3's cards are. The Tesla P100 (Pascal, sm_60) has no fast int8 dot-product instruction, which the
quantized matrix kernels rely on, and the 2060s are a generation behind the 3060s. On its own, aibox3 also decodes a
30K prompt at 55 t/s where aibox1 alone (stock) does 72.5 t/s.

So today **two boxes are for capacity, not speed**: aibox1 alone at 256K (84 t/s) beats any two-box layout, and two
boxes are how the model reaches 512K. The fix in progress is to keep attention layers off the P100, give aibox3 fewer
layers, and use the memory q4_0 frees on aibox1 to take them back. (The two-box runs past 30K were measured before
the q4_0 fix and are being redone, so they are left out here.)

## How it gets there

- **Stage cascade.** Each GPU, or each machine, owns a contiguous run of layers and its own KV cache. Tokens move
  between stages as one small hidden-state vector. Prompt chunks stream through the stages in a pipeline, so every
  card works at once during prompt reading.
- **Sparse attention that stays sparse.** The model's indexer picks the 2,048 most relevant past tokens for each
  new token, and attention reads only those rows, at q8_0 and q4_0 alike. Upstream only had the q8_0 path; with q4_0
  it silently fell back to reading all 249K rows (34 t/s). Cascade adds the q4_0 row converter (79.8 t/s and up).
- **Faster indexer at decode.** A one-thread-per-key indexer kernel with the same summation order as the original,
  so results are bitwise identical.
- **Chunked mask compaction.** The sparse mask is compacted in parallel chunks instead of one long pass.
- **MTP drafting.** The model's own multi-token-prediction head drafts 2 tokens per step; at long context about 56%
  of drafts are accepted.
- **Layout by cache type.** A q4_0 cache frees about 0.5 GB per card, so Cascade moves two more layers onto the
  fastest card (the 3080 Ti) automatically.
- **Prompt cache that survives the chat.** Checkpoints at the start of the last assistant turn and before the last
  prompt token: regenerate and the next turn reuse the whole 249K context.
- **Two-box mode.** `--cascade-stage` turns the same binary into a remote stage server. Rollbacks are
  fire-and-forget, checkpoints stay on the remote side, and both boxes load at the same time. The stage server
  bounds every request (sizes, token ids, positions, context) before it touches memory.

## One binary

```
llama-cascade-server [llama-server flags]                  # the server (default)
llama-cascade-server --cascade-stage [flags]               # remote stage server for two-box mode
llama-cascade-server --cascade-run [flags]                 # test harness: speed and exactness checks
```

Both KV cache types run the fast paths; pick one with `--cache-type-k/-v`:

- **q8_0** (default): the reference quality, and at 256K it fits on aibox1 with more than 1 GB free per card.
- **q4_0**: about half the cache memory (~2 GB instead of ~3.75 GB at 256K), the same decode speed and faster prompt
  reading. Use it where memory decides what fits: 512K, or two boxes.

## A free 17% for farm users

The farm used to start every model with `GGML_SCHED_DEBUG=3` and `GGML_RPC_DEBUG=3` for its flow visualizer. That
logging costs real speed: 84.2 -> 69.5 t/s at a 249K context, and about 350 MB of log in ten minutes. The farm now has
an admin **Performance mode** switch that turns it off everywhere and hides the visualizer and logs tabs.

## What is next

- Move the attention layers off aibox3's P100 (no fast int8 dot product on that card), the current two-box
  bottleneck at long context.
- 512K: with q4_0, aibox1 alone may fit it.
- Racetrack decode across boxes, and a config file for per-GPU layout instead of environment variables.

---

## This folder

The cascade engine's own code, kept apart from upstream llama.cpp so rebases stay easy.

- `engine/`: the engine (`cascade-core.h`), the server (`cascade-serve.cpp`), the stage server (`cascade-stage.cpp`,
  `cascade-net.h`), the harness (`cascade-run.cpp`) and launch scripts (`serve-farm.sh`).
- `bench/`: server benchmarks (`bench-server.py`), long reasoning checks, one- and two-box launchers
  (`rpc-cascade.sh`, `rpc-stock.sh`). Logs go to `$CASCADE_LOG_DIR` (default `~/cascade-logs`).
- `probe/`: per-card bandwidth (`bw_probe.cu`) and network round-trip probes (`net_probe.py`).
- `tools/`: result comparison, GPU monitoring, profiling summaries, box sync.
- `PLAN.md`, `REPORT.md`: the plan, measurements and phases.

Branches: work lands on `staging`; `main` only moves when a phase passes its exit check. Upstream llama.cpp is the
`upstream` remote.
