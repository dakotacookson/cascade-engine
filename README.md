<div align="center">

<img src="media/cascade.png" alt="Cascade Engine logo" width="220">

# Cascade Engine

**A near-full 256K context at 92 tokens/s, on three 12 GB gaming GPUs.**

Created by **Dakota Cookson**

[![Fork of llama.cpp](https://img.shields.io/badge/fork%20of-llama.cpp-1f6feb?style=for-the-badge&logo=github)](https://github.com/ggml-org/llama.cpp)
[![License: MIT](https://img.shields.io/badge/license-MIT-555555?style=for-the-badge)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-RTX%2040%20%7C%2030%20%7C%2020%20%7C%20P100-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#the-rig)

[![Decode](https://img.shields.io/badge/decode%20%40%20253K%20context-92.1%20t%2Fs-2ea043?style=flat-square)](#one-box-256k-window)
[![Prompt reading](https://img.shields.io/badge/prompt%20reading-2%2C388%20t%2Fs-2ea043?style=flat-square)](#one-box-256k-window)
[![vs stock](https://img.shields.io/badge/vs%20stock-1.9x%20decode%20%7C%202.6x%20prompt-8957e5?style=flat-square)](#one-box-256k-window)
[![Two boxes](https://img.shields.io/badge/two%20boxes%20vs%20stock%20RPC-18x%20prompt%20%7C%205x%20decode-8957e5?style=flat-square)](#two-boxes-32k-window)

<sub>Cascade Engine, by Dakota Cookson, is a fork of <a href="https://github.com/ggml-org/llama.cpp"><b>llama.cpp</b></a> by Georgi Gerganov and the ggml-org contributors.<br>Everything here stands on their work; see <a href="#built-on-llamacpp">Built on llama.cpp</a>.</sub>

<br>

[**Results**](#results) &nbsp;|&nbsp; [**How it works**](#how-it-works) &nbsp;|&nbsp; [**Quick start**](#quick-start) &nbsp;|&nbsp; [**The rig**](#the-rig) &nbsp;|&nbsp; [**Credits**](#built-on-llamacpp)

</div>

<br>

> [!TIP]
> **Drop-in replacement for `llama-server`'s chat API.** Same flags, same OpenAI-compatible
> `/v1/chat/completions` (streaming, tools, structured output, every sampling option), same `/health`, `/models` and
> `/props`, and `--parallel N` for several requests at once. Point your launcher at a different binary and keep
> everything else. In the Llama RPC Farm that is one line of config. Not served: embeddings, reranking and
> images or audio; use stock `llama-server` for those.

<br>

<table>
<tr>
<td width="33%" valign="top">

### 92.1 t/s at 253K

Decode speed with the context almost full, through the HTTP server, on 3080 Ti + 2x 3060.
**1.9x** the stock build.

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
    x-axis ["stock llama.cpp", "Cascade q8_0", "Cascade q4_0", "Cascade q8_0 + GPU top-k"]
    y-axis "tokens/s" 0 --> 100
    bar [49.2, 84.4, 84.5, 91.8]
```

```mermaid
xychart-beta
    title "Prompt reading, ~249K-token prompt (tokens/s, higher is better)"
    x-axis ["stock llama.cpp", "Cascade q8_0", "Cascade q4_0", "Cascade q8_0 + GPU top-k"]
    y-axis "tokens/s" 0 --> 2500
    bar [865, 2238, 2388, 2246]
```

| ~249K-token prompt | stock llama.cpp | **Cascade, KV q8_0** | **Cascade, KV q4_0** | **Cascade, KV q8_0 + GPU top-k** |
|:---|---:|---:|---:|---:|
| Prompt reading | 865 t/s <sup>1</sup> | 2,238 t/s | **2,388 t/s** | 2,246 t/s |
| Decode | 49.2 t/s | 84.2 to 84.4 t/s | 84.5 t/s | **91.8 t/s** |
| Next turn on the same chat | 52.3 t/s | 88.9 t/s | 83.1 t/s | **88.9 t/s** |
| Time to start that next reply | | **0.3 s** | **0.3 s** | |
| Peak VRAM per card | | 10.6 / 9.7 / 11.2 GB | 11.2 / 9.0 / 9.5 GB | |

<sup>1</sup> Half of stock's prompt was already cached from the previous request; Cascade read all 249K from scratch.

**GPU top-k** (now the default) has the last card pick the 64 best candidates per token itself, so only those cross
PCIe instead of the full 248K-entry logit row. Same replies, token for token; decode at 249K goes from about 84 to
**91.8 t/s** (1.9x stock).

Live through the farm's API gateway (key auth, llama-swap, the farm's generated start script) the same prompt runs at
**83.1 t/s decode and 2,195 t/s prompt reading**, and **84.8 t/s** on the next turn.

**Stages hand off on the GPU** (current build): each local stage writes its output rows straight into a buffer on the
next stage's card, and device events keep the order, so the host waits once per step instead of once per stage. The
draft head also picks its candidates on the GPU now. With a ~253K-token prompt and the tuner's layout: **92.1 t/s
decode, 2,379 t/s prompt reading**, 22.8 ms per step against 23.3 ms before (about 2%). At this context the cards'
own work dominates each step, so removing host gaps buys little; it matters more where steps are short.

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

#### Two boxes, 256K window (current build)

Since the table above, the second box's layout was fixed (each card now holds the KV cache of the layers it runs,
instead of a split that sent every layer's attention across cards) and the P100 kernels below were added. Same two
machines, layers 18-32 on the second box, 256K window:

| | before (old layout) | **now** |
|:---|---:|---:|
| 30K prompt: prompt reading | 634 t/s | **1,001 t/s** |
| 30K prompt: decode | 30.5 t/s | **68.2 t/s** (2.2x) |
| Short prompt, code | 52 to 54 t/s | **76.8 t/s** |
| Short prompt, prose | 52 t/s | **66.7 t/s** |
| ~249K prompt: prompt reading | not run <sup>2</sup> | **537 t/s** (7.7 min) |
| ~249K prompt: decode | not run <sup>2</sup> | **51.1 t/s** |
| Next turn on the 249K chat | not run <sup>2</sup> | **52.4 t/s** |
| 512K window, ~498K prompt: decode | | **41.7 t/s** |
| 512K window, ~498K prompt: prompt reading | | **347 t/s** (24 min) |
| Next turn on the 498K chat | | **42.7 t/s** |
| Second box's compute per step at 30K | 51.2 ms | **13.7 ms** |

<sup>2</sup> At 51 ms a step on the second box already at 30K, the old layout would have taken hours at 249K.
Stock RPC was not run at 256K.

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

Per layer, aibox3 took **about 1.3 ms against 0.4 ms on aibox1: 3.4x slower.** Most of that turned out to be the
layout: the weights of each layer sat on one card and its KV cache on another, so the graph split at every layer.
With each card holding its own layers' cache (`--cascade-gpu-layers`) the second box's 15 layers take **12.9 ms
instead of 19.8 ms** at short context and 13.7 instead of 51 ms at 30K.

Two boxes are still **for capacity, not speed**: every layer moved to slower cards adds its time to each step, so
aibox1 alone (92.1 t/s at 253K) beats any two-box layout (51.1 t/s). Two boxes are how the model reaches 512K.

</details>

### Any model: the probe and the tuner

Cascade no longer needs a hand-made layout. `--cascade-probe` measures the model on each machine (every layer
boundary, each card's time per layer, the output head), and `cascade/tools/cascade-plan.py` turns those reports into
a layout and ready-to-run launch scripts. It works from the model's own layers, so it is not tied to Qwen4: it has
been run on Qwen4-35B-A3B, Qwen3.5-4B, LFM3-2B and Gemma 2 2B. Same 30K-token prompt, 128 tokens out:

| Qwen4-35B-A3B, 30K prompt | Decode | Prompt reading |
|:---|---:|---:|
| aibox1, hand-made layout | 94.5 t/s | 2,655 t/s |
| **aibox1, tuner's layout** | **98.1 t/s** | 2,551 t/s |
| Two boxes, hand-made layout (layers 18-32 on aibox3) | 68.3 t/s | 997 t/s |
| **Two boxes, tuner's layout** (layers 31-35 on aibox3) | **78.9 t/s** | **1,895 t/s** |

Given both machines, the tuner picks aibox1 alone for Qwen4 (two boxes are for capacity, see above); the two-box
rows use `--use-all`, which makes it give every machine layers.

| LFM3-2B, 30K prompt | stock llama.cpp | **Cascade, tuner's layout** | gain |
|:---|---:|---:|:---:|
| aibox1: decode | 179.1 t/s | **332.0 t/s** | **1.85x** |
| aibox1: prompt reading | 8,059 t/s | **14,922 t/s** | **1.85x** |
| Winbox (Windows 11): decode | 143.2 t/s <sup>4</sup> | **259.0 t/s** | **1.81x** |
| Winbox (Windows 11): prompt reading | 10,633 t/s <sup>4</sup> | **13,337 t/s** | 1.25x |

<sup>4</sup> On Winbox the baseline is the plain `llama-server` from the same build, not a separate upstream build.

For a small model the tuner puts every layer on the fastest card: stock spreads it over all cards and pays a handoff
at each boundary. Stock runs the same flags in every row.

One box, two and three, same model and prompt; every multi-box Cascade row is the tuner's layout (`--use-all`).
Two boxes: layers 0 and 22-23 on aibox1, 1-21 on aibox3's 2060 SUPER. Three boxes: layers 0-18 and 23 on aibox1,
19-20 on aibox3's P100, 21-22 on Winbox's 3050 and 4080.

| LFM3-2B, 30K prompt | Decode | Prompt reading |
|:---|---:|---:|
| **Cascade, aibox1 alone** | **332.0 t/s** | **14,922 t/s** |
| stock llama.cpp, aibox1 alone | 179.1 t/s | 8,059 t/s |
| **Cascade, two boxes** (aibox1 + aibox3) | **133.2 t/s** | **5,624 t/s** |
| stock llama.cpp RPC, two boxes | 85.4 t/s | 751 t/s |
| **Cascade, three boxes** (+ Winbox, Windows) | **91.4 t/s** | **4,547 t/s** |
| stock llama.cpp RPC, three boxes | 68.9 t/s | 526 t/s |

Stock RPC on Winbox runs `ggml-rpc-server` built from this repository with `-DGGML_RPC=ON`: it is the same upstream
commit as the stock build on the Linux boxes, so the RPC protocol (v11) matches.

A three-box step takes 11.0 ms: 2.4 ms on aibox1, 1.3 ms on aibox3 (0.5 ms of it network), 6.2 ms on Winbox
(0.6 ms network) and 1.0 ms back on aibox1 for the last layer. Winbox's two layers are the slow part: the tuner split
them over both of its cards, and Windows adds launch overhead per kernel. For a 2B model every extra machine costs more
than it gives; the tuner says so, and picks aibox1 alone unless told to use every machine.

### Five models, one box and two

Every model at the context sizes it supports, stock against Cascade, with the tuner's layout for every Cascade row.
One box is aibox1 alone; two boxes are aibox1 and aibox3 over the LAN, stock running `ggml-rpc`. Each request was
capped at 10 minutes after loading; a run past that is "too long". Decode / prompt reading in tokens/s, 128 tokens
out, speed-test sampling.

**One box (aibox1)**

| Model | Prompt | stock llama.cpp | **Cascade** | Decode gain |
|:---|:---|---:|---:|:---:|
| Gemma 2 2B | 2K | 35.0 / 2,687 | **54.5 / 7,107** | 1.6x |
| LFM3 2B | 2K | 226.8 / 6,513 | **414.3 / 14,859** | 1.8x |
| LFM3 2B | 32K | 171.3 / 7,672 | **318.8 / 14,112** | 1.9x |
| LFM3 2B | 128K | 102.6 / 3,261 | **193.5 / 9,052** | 1.9x |
| Qwen3.5 4B | 2K | 97.4 / 2,863 | **192.0 / 6,105** | 2.0x |
| Qwen3.5 4B | 32K | 75.9 / 5,838 | **150.2 / 6,564** | 2.0x |
| Qwen3.5 4B | 128K | 45.4 / 3,282 | **92.4 / 4,212** | 2.0x |
| Qwen3.8 27B (dense) | 2K | 40.9 / 457 | **48.4 / 573** | 1.2x |
| Qwen3.8 27B (dense) | 32K | 37.5 / 622 | 34.9 / **1,096** | 0.93x |
| Qwen3.8 27B (dense) | 128K | 22.4 / 451 | 22.4 / **800** | 1.0x |
| Qwen4 35B-A3B | 2K | 86.8 / 780 | **94.6 / 1,646** | 1.1x |
| Qwen4 35B-A3B | 32K | 74.7 / 1,358 | **96.5 / 2,800** | 1.3x |
| Qwen4 35B-A3B | 128K | 70.1 / 1,228 | **83.9 / 2,730** | 1.2x |

**Two boxes (aibox1 + aibox3)**

| Model | Prompt | stock RPC | **Cascade** | Decode gain | Prompt gain |
|:---|:---|---:|---:|:---:|:---:|
| Gemma 2 2B | 2K | 29.9 / 493 | **49.5 / 2,684** | 1.7x | 5.4x |
| LFM3 2B | 2K | 116.2 / 1,318 | **302.9 / 4,727** | 2.6x | 3.6x |
| LFM3 2B | 32K | 79.0 / 661 | **242.3 / 9,514** | 3.1x | 14x |
| LFM3 2B | 128K | 42.1 / 245 | **152.1 / 8,095** | 3.6x | 33x |
| Qwen3.5 4B | 2K | 66.5 / 699 | **161.5 / 3,331** | 2.4x | 4.8x |
| Qwen3.5 4B | 32K | 47.4 / 599 | **132.8 / 6,379** | 2.8x | 11x |
| Qwen3.5 4B | 128K | 25.4 / 227 | **85.4 / 4,270** | 3.4x | 19x |
| Qwen3.8 27B (dense) | 2K | 25.5 / 179 | **38.3 / 453** | 1.5x | 2.5x |
| Qwen3.8 27B (dense) | 32K | 21.7 / 223 | **29.5 / 944** | 1.4x | 4.2x |
| Qwen3.8 27B (dense) | 128K | 13.6 / 123 | **20.8 / 674** | 1.5x | 5.5x |
| Qwen3.8 27B (dense) | 256K | too long | **12.2 / 441** | | |
| Qwen4 35B-A3B | 2K | 42.3 / 133 | **82.3 / 698** | 1.9x | 5.2x |
| Qwen4 35B-A3B | 32K | 37.7 / 381 | **78.7 / 1,899** | 2.1x | 5.0x |
| Qwen4 35B-A3B | 128K | 26.2 / 276 | **75.2 / 1,843** | 2.9x | 6.7x |
| Qwen4 35B-A3B | 256K | too long | **70.8 / 1,262** | | |
| Qwen4 35B-A3B | 512K | not run | **57.9 / 845** | | |

The three-box set was stopped after the two-box one; the three-box LFM3 rows above (in *Any model*) are from earlier.

**What the matrix shows:**

- **Small models, one box: about 2x.** The tuner keeps a 2-4B model on the fastest card, while stock spreads it over
  all three and pays a handoff at each boundary.
- **Two boxes: 1.4x to 3.6x decode, up to 33x prompt reading,** and the gap grows with context. Stock RPC pays network
  round trips per op; Cascade sends one hidden-state row per boundary.
- **Qwen4 gains less on one box (1.1x to 1.3x)** because stock already runs it well; its long-context path comes from
  the same upstream work Cascade builds on.
- **The dense 27B is the weak spot.** At 32K it decodes 7% slower than stock: its draft head accepts fewer tokens
  with the reduced draft vocabulary. The draft vocabulary is now measured per model (see *Settings*), and the 27B gap
  is the next thing to fix.
- **Long context only Cascade reaches on two boxes:** Qwen4 at 512K decodes at 57.9 t/s; stock at 256K did not finish
  a request in 10 minutes.

### Tensor parallel, and why the cards do not talk directly

Stock llama.cpp's `-sm tensor` splits each layer across all cards, so every card works on every token, but the cards
must sum partial results twice per layer. On the rig that sum goes through host memory: on both Linux boxes
`cudaDeviceCanAccessPeer` reports no direct path between cards (closed NVIDIA driver, GeForce cards, Proxmox VMs with
a 256 MiB BAR1), and on aibox1 the two 3060s sit on Gen3 x1 and x2 links. Measured under load:

| Box | Card | VRAM bandwidth | PCIe link | Host to card |
|:---|:---|---:|:---|---:|
| aibox1 | RTX 3080 Ti | 813 GB/s | Gen4 x16 | 25 GB/s |
| aibox1 | RTX 3060 | 321 GB/s | Gen3 x1 | 0.7 GB/s |
| aibox1 | RTX 3060 | 326 GB/s | Gen3 x2 | 1.5 GB/s |
| aibox3 | RTX 2060 SUPER | 386 GB/s | Gen3 x16 | 13.4 GB/s |
| aibox3 | Tesla P100 | 512 GB/s | Gen3 x2 | 1.5 GB/s |
| aibox3 | RTX 2060 | 273 GB/s | Gen3 x1 | 0.7 GB/s |
| Winbox | RTX 4080 | 604 GB/s <sup>5</sup> | Gen4 x16 | 25.6 GB/s |
| Winbox | RTX 3050 | 153 GB/s | narrow | 2.9 GB/s |

<sup>5</sup> Measured while the desktop was in use.

A layer split moves one small row per stage boundary, so narrow links barely matter to it; tensor parallel moves data
at every layer, so on links like these it loses. Measured on aibox1, Qwen4, MTP 2 drafts, KV q8_0:

| Qwen4, aibox1, decode / prompt reading (t/s) | 2K prompt | 32K prompt |
|:---|---:|---:|
| stock llama.cpp, tensor parallel (`-sm tensor`) | 55.8 / 380 | 51.8 / 713 |
| stock llama.cpp, layer split | 86.8 / 780 | 74.7 / 1,358 |
| **Cascade** | **94.6 / 1,646** | **96.5 / 2,800** |

Tensor parallel decodes 31-36% slower than stock's own layer split here, and Cascade is 1.7-1.9x faster than it.
Without direct card-to-card copies and with x1/x2 links, the sums at every layer cost more than the parallel work
saves. Memory clocks sit one step below maximum under CUDA load (P2 state); locking them would add
about 2% and needs root.

### Older cards: the Tesla P100

The second box has a Tesla P100 (Pascal, sm_60, 2016). It has no int8 dot-product instruction, which llama.cpp's
quantized matrix-vector kernels rely on, but it does have full-rate FP16. Cascade includes **qr0n's GP100 FP16
matrix-vector kernels** ([qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp), MIT), which run only on a
P100: every other card's code is unchanged (checked: token-identical replies on the RTX 30 box before and after).

| P100 alone, 4096 x 14336 matrix, 3 tokens per step | llama.cpp kernel | **GP100 kernel** | |
|:---|---:|---:|:---:|
| Q8_0 | 239 us | **157 us** | 1.5x |
| Q4_K | 230 us | **105 us** | 2.2x |
| Q6_K | 254 us | **176 us** | 1.4x |
| IQ4_XS | 183 us | **168 us** | 1.1x |
| Correctness against the CPU (Q8_0, Q4_K, IQ4_XS, Q6_K) | | **121 / 121 pass** | |

In the full model the gain is smaller: **the P100's share of each step went from 15.4 to 15.0 ms (2.7%)**, because
this model's dense matrices are small (hidden size 2048) and its MoE experts, a quarter of the P100's time, are not
covered yet. CUDA graphs on Pascal (`--cuda-graphs-pascal on`) are safe here (identical replies) and add about 1%.
The fix that mattered on that box was the layout above.

<details>
<summary><b>P100 measurements, second box alone (2060 SUPER + P100 + 2060), 256K window, KV f16</b></summary>

<br>

| | P100 kernels off | **P100 kernels on** |
|:---|---:|---:|
| P100 share of a step, short context | 15.41 ms | **15.06 ms** |
| P100 share of a step, at 249K | 31.75 ms | **31.22 ms** |
| 30K prompt: prompt reading | 859 t/s | 858 t/s |
| ~249K prompt: prompt reading | 302 t/s | 301 t/s |
| ~249K prompt: decode | 41.9 t/s | 41.4 t/s <sup>3</sup> |

<sup>3</sup> Decode tokens per second also depend on how many drafted tokens are accepted, which differs between runs
with different kernels; the per-step times above are the direct comparison.

Next for older cards: the MoE expert kernels, and prompt reading on the P100 (302 t/s at 249K).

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
  --device CUDA0,CUDA1,CUDA2 --host 127.0.0.1 --port 8080
```

Without a layout flag, llama.cpp splits the layers by free memory, which is rarely the fastest split. For a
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
will listen on:

```bash
python3 cascade/tools/cascade-plan.py main.json box2.json=10.0.0.36:47500 --scripts plan/
```

It prints the layout, the flags, its next best layouts and the draft vocabulary, and writes `plan/main.sh` and one
stage script per machine (`.cmd` for a Windows machine) with your flags and the planned layout. Start the stage
scripts, then `main.sh`. If the best layout uses only some machines, it says so and writes only their scripts.

The server has no built-in layout: the tuner is how you get one. Its scripts always place the layers explicitly with
`--cascade-gpu-layers`, also for one machine and for one card.

It tries every order of the cards (identical cards, same model and same measured costs and memory, count once) and
every split between machines. Past `--max-orders` orders (20,000; many cards on several machines) it runs a local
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

An agent with shell access can measure, try layouts and flags the tuner does not cover, and compare against stock for
you: [cascade/AGENT-TUNING.md](cascade/AGENT-TUNING.md) has the workflow and a brief to start from. Changing the code
itself? Read [AGENTS.md](AGENTS.md).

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

On the second box, run the same binary as a stage server for a range of layers. `--cascade-gpu-layers` says which
card runs which of them (here layers 18-32 over three cards):

```bash
llama-cascade-server --cascade-stage -m model.gguf -ngl 99 --ctx-size 262144 --flash-attn on \
  --cascade-stage-layers 18,33 --cascade-stage-listen 0.0.0.0:47500 \
  --cascade-skip-tensors '^blk\.([0-9]|1[0-7]|3[3-9]|40)\.|^output\.' \
  --cascade-gpu-layers CUDA0=18-22,CUDA1=23-26,CUDA2=27-32 \
  --cache-type-k f16 --cache-type-v f16 --no-host --no-repack \
  -ot 'blk\.([0-9]|1[0-7]|3[3-9]|40)\.=CPU' -ot 'output\.=CPU'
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

Every cascade setting is a command-line flag, so it goes straight into a farm or llama-swap model config next to
the usual `llama-server` flags. `llama-cascade-server --help` lists them. Each flag sets an environment variable of
the same meaning (`--cascade-gpu-topk` -> `CASCADE_GPU_TOPK`); the variables still work, and a flag wins over one.
On/off flags take `on` or `off`.

| Flag | Default | What it does |
|:---|:---|:---|
| **Layout** | | |
| `--cascade-gpu-layers DEV=A-B,...` | | layers per card (`CUDA0`, `ROCm1`, `Vulkan0`, ... as `--list-devices` shows them), any card order; writes the matching `--device`, `-ot` and `--tensor-split` |
| `--cascade-ts A,B,C` | | tensor split when `-ts` is not given (the tuner's `--cascade-gpu-layers` is the measured way) |
| `--cascade-split B1,B2,...` | | stage boundaries in layers |
| `--cascade-remote I=HOST:PORT,...` | | stages run by another machine |
| `--cascade-remote-wait SEC` | 900 | how long to wait for a remote stage at start |
| `--cascade-skip-tensors REGEX` | | weights this process never reads (layers another machine runs) |
| `--cascade-net-f16 on\|off` | off | send stream rows as f16 (smaller, not bit-exact) |
| `--cascade-net-window N` | 2 | network requests in flight per stage |
| `--cascade-pipe-lead N` | 4 | prompt chunks a stage may run ahead of the next |
| `--cascade-pp on\|off` | | allow pipeline parallelism with tensor overrides |
| `--cascade-ple-host on\|off` | on | keep the per-layer token table in host memory |
| `--cascade-input-net on\|off` | on | host memory for graph inputs a stage leaves unused, so filling them cannot crash (the probe always on) |
| **Stage server** (`--cascade-stage`) | | |
| `--cascade-stage-layers BEGIN,END` | | layers this machine runs |
| `--cascade-stage-listen HOST:PORT` | 0.0.0.0:47500 | where it listens |
| `--cascade-stage-rs N` | 2 | recurrent state slots |
| `--cascade-stage-max-states N` | 64 | saved states kept |
| `--cascade-stage-firewall on\|off` | on | Windows: add a firewall rule for this program and port (asks for admin rights if needed) |
| **Speculative decoding** | | |
| `--cascade-mtp N` | from `--spec-draft-n-max` | MTP draft tokens per step, 0 off |
| `--cascade-load-mtp on\|off` | on | load the MTP head even when drafting is off |
| `--cascade-mtp-ubatch N` | 64 | ubatch of the draft context |
| `--cascade-draft-vocab N` | 65536 for Qwen4, full otherwise | vocabulary rows the draft head scores; the tuner measures the best value per model |
| `--cascade-spec-min-p P` | 0 | stop a draft below this probability |
| `--cascade-spec-sample on\|off` | on | sampled (not greedy) verification |
| `--cascade-spec-cost on\|off` | off | size drafts by measured step cost |
| `--cascade-mtp-rank on\|off` | off | log the rank of each drafted token |
| **Sampling and cache** | | |
| `--cascade-gpu-topk N` | 64 | candidates picked on the GPU; 0 copies all logits |
| `--cascade-ckpt-every N` | 16384 | prompt tokens between state checkpoints |
| `--cascade-ckpt-max N` | 16 | checkpoints kept |
| `--cascade-kpool-gpu`, `--cascade-kpool-view` | on | index pool on the GPU |
| `--cascade-warmup on\|off` | on | warm-up pass at start |
| `--cascade-early on\|off` | off | early-exit guess from each stage |
| `CASCADE_HC_DEV=0` (variable only) | on | hand decode rows between local stages through the host instead of on the GPU; the step log then shows each stage's own compute time |
| **Probe** (`--cascade-probe`) | | |
| `--cascade-probe-out FILE` | stdout | where the report goes (a crash list goes to `FILE.skip`) |
| `--cascade-probe-text FILE` | built-in sample | text the draft head is measured on (use your own workload for the best choice) |
| **Older cards** | | |
| `--p100-kernels on\|off` | on | FP16 matvec kernels on the Tesla P100 (only that card) |
| `--p100-norm-fusion on\|off` | on | P100 norm + matvec fusion |
| `--p100-act-cache on\|off` | on | P100 activation reuse between matvecs |
| `--cuda-graphs-pascal on\|off` | off | CUDA graphs on Pascal cards (P100, GTX 10) |
| **Other CUDA** | | |
| `--cuda-p2p on\|off` | | direct copies between cards |
| `--cuda-li-dec on\|off` | on | indexer decode kernel |
| `--cuda-compact-chunked on\|off` | on | chunked attention over the selected keys |
| `--cuda-cascade-fusion on\|off` | off | extra op fusion (sigmoid-mul-add, scale-silu) |
| `--cuda-get-rows-full-block on\|off` | off | 256-thread `get_rows` blocks |
| **Profiling and the harness** | | |
| `--cascade-prof A:B` | | CUDA profiler from step A to step B |
| `--cascade-host-prof on\|off` | off | host-side timing log |
| `CASCADE_TRACE=FILE` (variable only) | | per-split timings as JSON lines; serializes the cards, so slower |
| `--cascade-nseq N`, `--cascade-serve MODE` | | `llama-cascade-run` only |

The P100 flags only change what runs on a P100; every other card runs exactly what it ran before. The `--cuda-*`
and `--p100-*` flags do nothing on other backends.

**Modes.** The first argument picks what `llama-cascade-server` runs; the rest are the usual flags:

| Mode | What it runs |
|:---|:---|
| (none) | the OpenAI-compatible server |
| `--cascade-stage` | a stage server for another machine's engine (same as `llama-cascade-stage`) |
| `--cascade-probe` | the probe: measures this machine and writes a report for the tuner |
| `--cascade-run` | the test harness (same as `llama-cascade-run`) |

**Tuner** (`cascade-plan.py MAIN.json [REPORT=HOST:PORT ...]`):

| Option | Default | What it does |
|:---|:---|:---|
| `--at N` | the probe's `--ctx-size` | cache fill to plan for |
| `--draft N` | 2 (0 when the model has no MTP head) | draft tokens per step |
| `--reserve-gb G` | 0.5 | memory left free on every card |
| `--net-ms MS` | 2.1 | network cost per remote stage per step: round trip plus rows sent (see [2b](#2b-let-the-tuner-pick-the-layout)) |
| `--measure-net` | | measure each remote `HOST:PORT` with TCP connects and use that, plus the rows' transfer time, instead of `--net-ms` |
| `--net-gbps G` | this machine's network card (Linux) | with `--measure-net`: link speed for the rows' transfer time |
| `--max-orders N` | 20000 | card orders tried one by one; above this a local search runs instead |
| `--ctx-size N` | the probe's | context the server will run with; the cache is scaled to it |
| `--cards M=DEV[+DEV],...` | every card | only these cards (`M`: 0 for the main machine, 1.. for the others in order) |
| `--accept P` | 0.75 | draft acceptance assumed when choosing the draft vocabulary, only for probe reports that did not measure it |
| `--use-all` | | only layouts that give layers to every listed machine |
| `--scripts DIR` | | write `main.sh` (or `.cmd`) and one stage script per machine |
| `--bin PATH` | the probed binary | engine binary the scripts run |
| `--json` | | also print the plan as JSON |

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
logits and llama.cpp's own sampler for that request, without MTP drafts: the same output as stock, at stock-like
speed. `--parallel N` serves N requests at once: one decode step covers every active request, and long prompts are
read in chunks between steps so they do not stall the others.

**Known gaps.** The dense Qwen3.8-27B decodes 7% slower than stock at 32K (draft acceptance; next on the list).
Embeddings, reranking and image or audio input are not served.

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

- Cascade keeps llama.cpp's **MIT license**; see [`LICENSE`](LICENSE).
- Cascade's own code lives in [`cascade/`](cascade/README.md), apart from upstream, so it can keep rebasing on new
  llama.cpp releases. Kernel changes are kept small and inside the existing ggml-cuda files.
- The original llama.cpp README is kept at [`docs/llama.cpp-README.md`](docs/llama.cpp-README.md).

### Other people's work in Cascade

| Work | Author | License | In Cascade |
|:---|:---|:---|:---|
| [GP100 FP16 matrix-vector kernels](https://github.com/qr0n/p100-llama-cpp) | qr0n | MIT | **Code**: `ggml/src/ggml-cuda/mmvq-gp100.cu`, `mmvq-gp100.cuh` and the hooks that call them, adapted to Cascade's tree and gated to the P100. The copyright notice is kept in both files. |
| [Qwen3.6 P100 patches](https://github.com/Mrinohk/qwen36-p100-patches) | Mrinohk | MIT | Studied (staged Q8_0 / Q6_K loads, persistent MoE kernels); no code taken yet |
| [llama.cpp P100 patches](https://github.com/shinbunbun/llama-cpp-p100-patches) | shinbunbun | MIT | Studied; no code taken yet |
| [Pre-Volta long-context flash attention](https://github.com/Kmic-68/llama.cpp) | Kmic-68 | MIT | Studied; no code taken yet |
| [P100 Q8 optimization](https://github.com/KaneQuah/p100-optimization-q8) | KaneQuah | MIT | Studied; no code taken yet |

Anything taken from these later will be listed here with its notice kept in the files it lands in.

<div align="center">
<br>
<sub>Thank you to everyone who builds llama.cpp.</sub>
</div>
